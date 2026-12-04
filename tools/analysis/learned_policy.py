"""Learned selection and gating for the zoomed second look, with 2-fold cross-fitting.

Two small models (gradient-boosted trees, a few thousand parameters):
  selector  features known BEFORE the extra pass (RTMPose spread, score, joint id, person
            size, left/right partner distance)   ->  predicted gain of a second look.
            Picks the K joints per person with the largest predicted gain.
  gate      features known AFTER the extra pass (+ zoomed spread, score, displacement)
            ->  predicted gain; the zoomed answer is kept only if the gain is > 0.

The val2017 images are split into two halves by image id. Models trained on one half are
applied to the other, so every reported prediction comes from a model that never saw that
person (cross-fitting). AP on the full val2017 is computed from the two out-of-fold halves.

Usage:
    python tools/analysis/learned_policy.py --cache results/cache/zoom_val2017.npz --zoom 0.6
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_policies import (Cache, apply, bootstrap_gain, coco_ap, keypoint_oks,  # noqa: E402
                           ks_stats, select, split_mask)

PARTNER = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])


def features(c: Cache, z, post: bool):
    d = c.d
    N, J = d['kscore'].shape
    size = c.size[:, None]
    f = [np.log(d['spread'] / size + 1e-6), d['kscore'],
         np.broadcast_to(np.log(size), (N, J)),
         np.linalg.norm(d['kp'] - d['kp'][:, PARTNER], axis=-1) / size,
         d['kscore'][:, PARTNER],
         np.broadcast_to(np.arange(J), (N, J)).astype(float)]
    if post:
        zsp, zsc, zkp = c.z(z, 'spread'), c.z(z, 'kscore'), c.z(z, 'kp')
        f += [np.log(zsp / size + 1e-6), zsc, np.log(zsp / d['spread'] + 1e-6),
              np.log(np.linalg.norm(zkp - d['kp'], axis=-1) / size + 1e-4), zsc - d['kscore']]
        if f'z{z:g}_logb0' in d.files:  # a trained refiner also predicts the coarse error
            px2img = d['scale'][:, :1] / 192.0
            logb0 = d[f'z{z:g}_logb0'] + np.log(px2img)
            f += [logb0 - np.log(size), np.log(zsp + 1e-6) - logb0]
    return np.stack(f, -1)  # [N, J, F]


def fit(X, y):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                      min_samples_leaf=50, l2_regularization=1.0,
                                      categorical_features=[5], random_state=0)
    return m.fit(X, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='results/cache/zoom_val2017.npz',
                    help='cache with ground truth (GT boxes): trains the selector and gate')
    ap.add_argument('--apply-cache', default=None,
                    help='evaluate on this cache instead (e.g. detector boxes); models trained '
                         'on the other image half of --cache are applied to each half')
    ap.add_argument('--zoom', type=float, default=0.6)
    ap.add_argument('--budgets', type=int, nargs='+', default=[1, 2, 3, 5, 8, 17])
    ap.add_argument('--out', default='results/zoom_policies')
    ap.add_argument('--name', default=None, help='output file name (json)')
    args = ap.parse_args()
    c = Cache(args.cache)
    z = args.zoom
    os.makedirs(args.out, exist_ok=True)
    ks_z = keypoint_oks(c.z(z, 'kp'), c.gt, c.area)
    gain = ks_z - c.ks0                       # NaN where unlabelled
    lab = np.isfinite(gain)
    Xpre, Xpost = features(c, z, False), features(c, z, True)
    halves = [split_mask(c.d['img_id'], 'dev'), split_mask(c.d['img_id'], 'test')]

    e = Cache(args.apply_cache) if args.apply_cache else c   # evaluation cache
    has_gt = e is c
    Epre, Epost = (Xpre, Xpost) if has_gt else (features(e, z, False), features(e, z, True))
    ehalves = [split_mask(e.d['img_id'], 'dev'), split_mask(e.d['img_id'], 'test')]
    pred_sel = np.zeros(e.d['kscore'].shape)
    pred_gate = np.zeros(e.d['kscore'].shape)
    for (tr, _), (_, te) in zip(((halves[0], halves[1]), (halves[1], halves[0])),
                                ((ehalves[0], ehalves[1]), (ehalves[1], ehalves[0]))):
        m_tr = lab & tr[:, None]
        sel_model = fit(Xpre[m_tr], np.maximum(gain[m_tr], 0.0))
        gate_model = fit(Xpost[m_tr], gain[m_tr])
        F1, F2 = Epre.shape[-1], Epost.shape[-1]
        pred_sel[te] = sel_model.predict(Epre[te].reshape(-1, F1)).reshape(-1, 17)
        pred_gate[te] = gate_model.predict(Epost[te].reshape(-1, F2)).reshape(-1, 17)

    gate_ok = pred_gate > 0
    allm = np.ones(e.N, bool)
    base_ap = coco_ap(e, e.d['kp'], e.d['kscore'], allm)[0]
    print(f'people {e.N}; zoom {z}; base AP ({"GT" if has_gt else "detector"} boxes, flip) '
          f'{base_ap:.4f}')

    def run_policy(sel, gate):
        kp, sc = e.d['kp'].copy(), e.d['kscore'].copy()
        use = sel & gate
        kp[use] = e.z(z, 'kp')[use]
        sc[use] = e.z(z, 'kscore')[use]
        return kp, sc, use

    rows = []
    print(f'{"select":>10s} {"gate":>8s} {"K":>2s} {"AP":>7s} {"dAP":>7s} {"dKS":>8s} '
          f'{"95% CI":>19s} {"KS occl":>8s} {"kept":>5s}')
    for k in args.budgets:
        for sname in ('random', 'confidence', 'spread', 'learned', 'oracle'):
            if sname == 'oracle' and not has_gt:
                continue
            if sname == 'learned':
                idx = np.argsort(-pred_sel, 1)[:, :k]
                sel = np.zeros_like(gate_ok)
                np.put_along_axis(sel, idx, True, 1)
            else:
                sel = select(e, sname, k, z, np.random.default_rng(0))
            gates = [('learned', gate_ok), ('spread', e.z(z, 'spread') < e.d['spread'])]
            if f'z{z:g}_logb0' in e.d.files:  # the refiner's own gate: log_b < log_b0
                px2img = e.d['scale'][:, :1] / 192.0
                own = np.log(e.z(z, 'spread') + 1e-9) < e.d[f'z{z:g}_logb0'] + np.log(px2img)
                gates.append(('own', own))
            for gname, gate in gates:
                if sname == 'oracle' and gname != 'learned':
                    continue
                if k >= 17 and sname != 'spread':
                    continue  # K=17 selects everything; one row is enough
                kp, sc, use = run_policy(sel, gate)
                a = coco_ap(e, kp, sc, allm)[0]
                row = dict(select=sname, gate=gname, k=k, ap=a, ap_base=base_ap,
                           kept=float(use.sum(1).mean()))
                if has_gt:
                    st = ks_stats(e, kp, sel, allm)
                    g, ci = bootstrap_gain(e, kp, allm)
                    row.update(ks_gain=g, ci=list(ci), **st)
                    extra = f'{g:+8.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] {st["ks_occl"]:8.4f}'
                else:
                    extra = f'{"-":>8s} {"-":>19s} {"-":>8s}'
                rows.append(row)
                print(f'{sname:>10s} {gname:>8s} {k:2d} {a:7.4f} {a - base_ap:+7.4f} {extra} '
                      f'{use.sum(1).mean():5.2f}')
    name = args.name or f'learned_z{z:g}' + ('' if has_gt else '_applied')
    json.dump(dict(zoom=z, cache=args.cache, apply_cache=args.apply_cache, base_ap=base_ap,
                   rows=rows), open(f'{args.out}/{name}.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
