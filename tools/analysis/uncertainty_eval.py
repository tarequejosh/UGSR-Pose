"""Component B: which per-joint uncertainty signal best predicts localisation error?

Signals (all per joint, available after one RTMPose pass unless stated):
    confidence   -RTMPose score (max SimCC logit)
    spread       SimCC spread (std of the softmax distributions), image px
    spread_rel   spread / person size (scale-free)
    learned      gradient-boosted error predictor on cheap features (spread, score, joint id,
                 person size, left/right partner), cross-fitted over val2017 image halves
    refiner_b0   the patch refiner's predicted Laplace scale of the coarse position (needs a
                 refiner cache; costs the refiner pass, so it is not a pre-selection signal)
Metrics: failure AUROC (failure = OKS < 0.5), Spearman correlation with the error
(normalised by person size), AURC (area under the risk-coverage curve of the mean error,
lower is better), and ECE of P(correct) after cross-fitted Platt scaling.

    python tools/analysis/uncertainty_eval.py [--refiner-cache results/cache/zoom_patch_gt.npz]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_policies import Cache, split_mask  # noqa: E402
from learned_policy import features, fit  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ugsr_pose.evaluation.functional import apply_platt, auroc, ece, fit_platt  # noqa: E402


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def aurc(unc, err):
    order = np.argsort(unc)  # most certain first
    cum = np.cumsum(err[order]) / np.arange(1, len(err) + 1)
    return float(cum.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='results/cache/zoom_val2017.npz')
    ap.add_argument('--refiner-cache', default=None)
    args = ap.parse_args()
    c = Cache(args.cache)
    lab = c.gt[..., 2] > 0
    size = np.sqrt(np.maximum(c.area, 1.0))[:, None]
    err = np.linalg.norm(c.d['kp'] - c.gt[..., :2], axis=-1) / size
    fail = c.ks0 < 0.5
    halves = [split_mask(c.d['img_id'], 'dev'), split_mask(c.d['img_id'], 'test')]

    X = features(c, 0.6, False) if c.zooms else None
    learned = np.zeros(err.shape)
    for tr, te in ((halves[0], halves[1]), (halves[1], halves[0])):
        m = lab & tr[:, None]
        mdl = fit(X[m], np.log(err[m] + 1e-3))
        learned[te] = mdl.predict(X[te].reshape(-1, X.shape[-1])).reshape(-1, 17)

    sig = {'confidence': -c.d['kscore'], 'spread': c.d['spread'],
           'spread_rel': c.d['spread'] / c.size[:, None], 'learned': learned}
    if args.refiner_cache:
        r = Cache(args.refiner_cache)
        assert np.array_equal(r.d['id'], c.d['id']), 'caches must list the same people'
        sig['refiner_b0'] = r.d['z0_logb0']
    rows = {}
    print(f'labelled joints: {lab.sum()}, failures (OKS<0.5): {fail[lab].mean() * 100:.1f}%')
    print(f'{"signal":12s} {"AUROC":>7s} {"Spearman":>9s} {"AURC":>7s} {"ECE":>7s}')
    for name, s in sig.items():
        x, e, f = s[lab], err[lab], fail[lab]
        # ECE: Platt fitted on one half, measured on the other (both directions, averaged)
        eces = []
        for tr, te in ((halves[0], halves[1]), (halves[1], halves[0])):
            mt, me = (lab & tr[:, None])[lab], (lab & te[:, None])[lab]
            xs = np.log(x + 1e-6) if name.startswith('spread') else x  # monotone input
            w = fit_platt(xs[mt], ~f[mt])
            eces.append(ece(apply_platt(xs[me], w), ~f[me]))
        rows[name] = dict(auroc=auroc(x, f), spearman=spearman(x, e), aurc=aurc(x, e),
                          ece=float(np.mean(eces)))
        r_ = rows[name]
        print(f'{name:12s} {r_["auroc"]:7.4f} {r_["spearman"]:9.4f} {r_["aurc"]:7.4f} '
              f'{r_["ece"]:7.4f}')
    oracle = aurc(err[lab], err[lab])
    rand = float(err[lab].mean())
    print(f'AURC oracle {oracle:.4f}, random {rand:.4f}')
    rows['_aurc_oracle'], rows['_aurc_random'] = oracle, rand
    json.dump(rows, open('results/uncertainty_eval.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
