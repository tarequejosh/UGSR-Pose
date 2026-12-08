"""Fit the per-joint reliability shown by the live demo: P(joint is accurate | score, spread),
a logistic regression on RTMPose-s's no-flip outputs (deployed path), COCO val2017 GT boxes.
'Accurate' = per-joint OKS > 0.5, over labelled joints. Fitted on the dev image half, checked
on the test half (AUROC, ECE). Writes app/models/reliability.json.

    python tools/deploy/fit_reliability.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'analysis'))
from eval_policies import Cache, split_mask  # noqa: E402


def feats(score, spread, scale_h):
    return np.stack([score, np.log(spread / scale_h + 1e-6)], -1)


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    c = Cache('results/cache/zoom_patch_gt_noflip.npz')
    X = feats(c.d['kscore'], c.d['spread'], c.d['scale'][:, 1:2])
    lab = np.isfinite(c.ks0)
    y = c.ks0 > 0.5
    dev = split_mask(c.d['img_id'], 'dev')[:, None] & lab
    test = split_mask(c.d['img_id'], 'test')[:, None] & lab
    m = LogisticRegression(C=1.0).fit(X[dev], y[dev])
    p = m.predict_proba(X[test])[:, 1]
    bins = np.clip((p * 10).astype(int), 0, 9)
    ece = sum(abs(p[bins == b].mean() - y[test][bins == b].mean()) * (bins == b).mean()
              for b in range(10) if (bins == b).any())
    out = dict(coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]),
               features=['score', 'log(spread_px / person_box_height_px)'],
               target='per-joint OKS > 0.5 (COCO val2017, labelled joints, no flip)',
               test_auroc=float(roc_auc_score(y[test], p)), test_ece=float(ece),
               base_rate=float(y[test].mean()))
    print(json.dumps(out, indent=1))
    Path('app/models').mkdir(parents=True, exist_ok=True)
    json.dump(out, open('app/models/reliability.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
