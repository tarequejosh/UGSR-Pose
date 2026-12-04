"""Training-seed variation of the patch refiner (seeds 21, 22, 23): AP on val2017 (GT boxes)
for refine-all (own gate), spread K=3 (own gate) and learned K=3 (cross-fitted selector and
gate), from the caches written by collect_refiner.py.

    python tools/analysis/seed_summary.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_policies import Cache, coco_ap, keypoint_oks, select, split_mask  # noqa: E402
from learned_policy import features, fit  # noqa: E402

CACHES = {21: 'results/cache/zoom_patch_gt.npz', 22: 'results/cache/zoom_patch_gt_seed22.npz',
          23: 'results/cache/zoom_patch_gt_seed23.npz'}


def evaluate(c: Cache, k=3):
    allm = np.ones(c.N, bool)
    px2img = c.d['scale'][:, :1] / 192.0
    own = np.log(c.z(0, 'spread') + 1e-9) < c.d['z0_logb0'] + np.log(px2img)
    gain = keypoint_oks(c.z(0, 'kp'), c.gt, c.area) - c.ks0
    lab = np.isfinite(gain)
    Xpre, Xpost = features(c, 0, False), features(c, 0, True)
    h = [split_mask(c.d['img_id'], 'dev'), split_mask(c.d['img_id'], 'test')]
    ps, pg = np.zeros(gain.shape), np.zeros(gain.shape)
    for tr, te in ((h[0], h[1]), (h[1], h[0])):
        m = lab & tr[:, None]
        ps[te] = fit(Xpre[m], np.maximum(gain[m], 0)).predict(
            Xpre[te].reshape(-1, Xpre.shape[-1])).reshape(-1, 17)
        pg[te] = fit(Xpost[m], gain[m]).predict(
            Xpost[te].reshape(-1, Xpost.shape[-1])).reshape(-1, 17)
    learned = np.zeros(own.shape, bool)
    np.put_along_axis(learned, np.argsort(-ps, 1)[:, :k], True, 1)

    def ap(use):
        kp = np.where(use[..., None], c.z(0, 'kp'), c.d['kp'])
        return coco_ap(c, kp, c.d['kscore'], allm)[0]

    return dict(base=ap(np.zeros_like(own)), all_own=ap(own),
                spread_own=ap(select(c, 'spread', k, 0, np.random.default_rng(0)) & own),
                learned_learned=ap(learned & (pg > 0)), learned_own=ap(learned & own))


def main():
    out = {}
    for seed, path in CACHES.items():
        if not os.path.exists(path):
            print('missing', path)
            continue
        out[seed] = evaluate(Cache(path))
        print(seed, {k: round(v, 4) for k, v in out[seed].items()})
    if len(out) > 1:
        keys = next(iter(out.values())).keys()
        summ = {k: (float(np.mean([o[k] for o in out.values()])),
                    float(np.std([o[k] for o in out.values()], ddof=1))) for k in keys}
        for k, (m, s) in summ.items():
            print(f'{k:16s} mean {m:.4f}  sd {s:.4f}')
        out['mean_sd'] = summ
    json.dump(out, open('results/seed_summary.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
