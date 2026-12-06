"""Person-level cascade: run a cheap model on every person, and a better model only on the
people a router picks. Offline study from the caches written by collect_zoom.py (same people,
same order), on COCO val2017 with the protocol of docs/PROTOCOL.md: the learned router is
cross-fitted on the dev/test image halves (trained on one half, scored on the other), with
GT boxes; with --apply-* it is applied unchanged to detector-box caches.

Routing rules (fraction f of the people sent to the better model):
    random       expected AP = straight line between the two models
    confidence   lowest mean keypoint score of the cheap model
    spread       largest mean SimCC spread (relative to person size) of the cheap model
    learned      gradient-boosted regressor of the per-person OKS gain (better - cheap),
                 from the cheap model's outputs only
    oracle       true per-person OKS gain (ceiling)

    python tools/analysis/cascade.py --cheap results/cache/zoom_val2017.npz --better results/cache/zoom_m_gt.npz --name s_to_m
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_policies import Cache, coco_ap, keypoint_oks, split_mask  # noqa: E402

GFLOPS = {'t': 0.359, 's': 0.682, 'm': 1.929}


def person_features(c: Cache):
    d = c.d
    sc = d['kscore']
    h = d['scale'][:, 1:2]
    rel = np.log(d['spread'] / h + 1e-6)
    kp = d['kp']
    ext = (kp.max(1) - kp.min(1)) / d['scale']          # skeleton extent / box size
    f = [np.sort(sc, 1), np.sort(rel, 1), sc, rel,
         np.log(h), d['scale'][:, :1] / h, d['bbox_score'][:, None], ext,
         (sc < 0.3).sum(1, keepdims=True)]
    return np.concatenate(f, 1)


def person_gain(cheap: Cache, better: Cache):
    """Mean per-joint OKS gain over the labelled joints (nan if none labelled)."""
    g = keypoint_oks(better.d['kp'], cheap.gt, cheap.area) - cheap.ks0
    lab = np.isfinite(g)
    return np.where(lab.any(1), np.nansum(g, 1) / np.maximum(lab.sum(1), 1), np.nan)


def fit(X, y):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=40, l2_regularization=1.0,
                                         random_state=0).fit(X, y)


def router_scores(train_c, train_b, apply_c=None):
    """Out-of-fold learned scores: fit on one image half of the GT cache, score the other
    half of apply_c (= train_c by default)."""
    apply_c = apply_c or train_c
    X, y = person_features(train_c), person_gain(train_c, train_b)
    Xa = person_features(apply_c)
    out = np.zeros(apply_c.N)
    for part, other in (('dev', 'test'), ('test', 'dev')):
        tr = split_mask(train_c.d['img_id'], part) & np.isfinite(y)
        te = split_mask(apply_c.d['img_id'], other)
        out[te] = fit(X[tr], y[tr]).predict(Xa[te])
    return out


def mix(cheap, better, route):
    kp = np.where(route[:, None, None], better.d['kp'], cheap.d['kp'])
    sc = np.where(route[:, None], better.d['kscore'], cheap.d['kscore'])
    return kp, sc


def route_top(score, f, mask=None):
    """Route the fraction f of people with the highest score (within each half, so that the
    budget is met on every image half)."""
    r = np.zeros(len(score), bool)
    n = int(round(f * len(score)))
    if n:
        r[np.argsort(-score)[:n]] = True
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cheap', default='results/cache/zoom_val2017.npz')
    ap.add_argument('--better', default='results/cache/zoom_m_gt.npz')
    ap.add_argument('--apply-cheap', default=None, help='e.g. detector-box cache of the cheap model')
    ap.add_argument('--apply-better', default=None)
    ap.add_argument('--train-cheap', default=None,
                    help='fit the learned router on this cache (e.g. a train2017 subset) '
                         'instead of cross-fitting on val halves')
    ap.add_argument('--train-better', default=None)
    ap.add_argument('--models', default='s,m', help='GFLOPs keys, cheap,better')
    ap.add_argument('--fracs', type=float, nargs='+', default=[0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    ap.add_argument('--draws', type=int, default=0, help='half-sampling draws for the CI')
    ap.add_argument('--name', required=True)
    args = ap.parse_args()
    c, b = Cache(args.cheap), Cache(args.better)
    assert (c.d['id'] == b.d['id']).all(), 'caches are not aligned'
    learned = router_scores(c, b)
    if args.train_cheap:
        tc, tb = Cache(args.train_cheap), Cache(args.train_better)
        assert (tc.d['id'] == tb.d['id']).all()
        y = person_gain(tc, tb)
        ok = np.isfinite(y)
        router = fit(person_features(tc)[ok], y[ok])
        print(f'router trained on {ok.sum()} people from {args.train_cheap}')
    if args.apply_cheap:
        ca, ba = Cache(args.apply_cheap), Cache(args.apply_better)
        assert (ca.d['id'] == ba.d['id']).all() and np.allclose(ca.d['center'], ba.d['center'])
        learned = router_scores(c, b, ca)
        c, b = ca, ba
    if args.train_cheap:
        learned = router.predict(person_features(c))
    rng = np.random.default_rng(0)
    rel = np.log(c.d['spread'] / c.d['scale'][:, 1:2] + 1e-6)
    scores = {'random': rng.random(c.N), 'confidence': -c.d['kscore'].mean(1),
              'spread': rel.mean(1), 'learned': learned}
    has_gt = c.gt[..., 2].sum() > 0 and not args.apply_cheap
    if has_gt:
        scores['oracle'] = np.nan_to_num(person_gain(c, b), nan=-1.0)
    allm = np.ones(c.N, bool)
    ap_c = coco_ap(c, c.d['kp'], c.d['kscore'], allm)[0]
    ap_b = coco_ap(c, b.d['kp'], b.d['kscore'], allm)[0]
    gc, gb = (GFLOPS[k] for k in args.models.split(','))
    print(f'cheap AP {ap_c:.4f} ({gc} GF)   better AP {ap_b:.4f} ({gb} GF)')
    rows = []
    for f in args.fracs:
        row = dict(frac=f, gflops=gc + f * gb, ap_line=ap_c + f * (ap_b - ap_c))
        for name, s in scores.items():
            row[name] = coco_ap(c, *mix(c, b, route_top(s, f)), allm)[0]
        rows.append(row)
        print(f'f={f:.1f} {row["gflops"]:.2f} GF  line {row["ap_line"]:.4f}  ' +
              '  '.join(f'{n} {row[n]:.4f}' for n in scores), flush=True)
    out = dict(cheap=args.cheap, better=args.better, apply=args.apply_cheap, ap_cheap=ap_c,
               ap_better=ap_b, gflops=[gc, gb], rows=rows)
    if args.draws:   # half-sampling CI of (learned - straight line) at each fraction
        imgs = np.unique(c.d['img_id'])
        ci = {f: [] for f in args.fracs if 0 < f < 1}
        for t in range(args.draws):
            m = np.isin(c.d['img_id'], rng.choice(imgs, len(imgs) // 2, replace=False))
            a_c = coco_ap(c, c.d['kp'], c.d['kscore'], m)[0]
            a_b = coco_ap(c, b.d['kp'], b.d['kscore'], m)[0]
            for f in ci:
                a_l = coco_ap(c, *mix(c, b, route_top(learned, f)), m)[0]
                ci[f].append(a_l - (a_c + f * (a_b - a_c)))
        out['learned_minus_line'] = {}
        for f, v in ci.items():
            full = next(r['learned'] - r['ap_line'] for r in rows if r['frac'] == f)
            sd = float(np.std(v, ddof=1))
            out['learned_minus_line'][str(f)] = dict(diff=full, ci=[full - 1.96 * sd, full + 1.96 * sd])
            print(f'f={f:.1f} learned - line {full:+.4f} [{full - 1.96 * sd:+.4f}, {full + 1.96 * sd:+.4f}]')
    Path('results/cascade').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(f'results/cascade/{args.name}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
