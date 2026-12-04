"""Uncertainty of AP differences (method - RTMPose-s) by random half-sampling of images.

COCOeval cannot score an image twice, so the usual bootstrap is not available. Instead,
100 random halves of the images are scored; for delete-d jackknife with d = n/2 the
variance of the full-sample difference is approximately the variance across halves, so
full difference +- 1.96 SD(halves) is reported as an approximate 95% interval.
Method: the deployable one (patch refiner, train2017-trained selector, own gate).

    python tools/analysis/ap_uncertainty.py --cache results/cache/zoom_patch_gt.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_policies import Cache, coco_ap, select  # noqa: E402
from train_selector import cache_inputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='results/cache/zoom_patch_gt.npz')
    ap.add_argument('--selector', default='work_dirs/selector/selector_patch.pth')
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--draws', type=int, default=100)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    import torch

    from ugsr_pose.models.selector import RefinabilitySelector
    c = Cache(args.cache)
    net = RefinabilitySelector()
    net.load_state_dict(torch.load(args.selector, map_location='cpu'))
    with torch.no_grad():
        key = net(*(torch.tensor(a, dtype=torch.float32) for a in cache_inputs(c))).numpy()
    px2img = c.d['scale'][:, :1] / 192.0
    own = np.log(c.z(0, 'spread') + 1e-9) < c.d['z0_logb0'] + np.log(px2img)
    learned = np.zeros(own.shape, bool)
    np.put_along_axis(learned, np.argsort(-key, 1)[:, :args.k], True, 1)
    policies = {'learned': learned & own,
                'spread': select(c, 'spread', args.k, 0, np.random.default_rng(0)) & own,
                'all17': own}
    kps = {n: np.where(u[..., None], c.z(0, 'kp'), c.d['kp']) for n, u in policies.items()}
    sc = c.d['kscore']
    imgs = np.unique(c.d['img_id'])
    allm = np.ones(c.N, bool)
    base_full = coco_ap(c, c.d['kp'], sc, allm)[0]
    full = {n: coco_ap(c, kp, sc, allm)[0] - base_full for n, kp in kps.items()}
    rng = np.random.default_rng(0)
    diffs = {n: [] for n in kps}
    for t in range(args.draws):
        half = rng.choice(imgs, len(imgs) // 2, replace=False)
        m = np.isin(c.d['img_id'], half)
        b = coco_ap(c, c.d['kp'], sc, m)[0]
        for n, kp in kps.items():
            diffs[n].append(coco_ap(c, kp, sc, m)[0] - b)
        if t % 20 == 0:
            print(f'draw {t}', flush=True)
    out = {'base_ap': base_full, 'k': args.k, 'cache': args.cache}
    for n in kps:
        sd = float(np.std(diffs[n], ddof=1))
        frac = float(np.mean(np.array(diffs[n]) > 0))
        out[n] = dict(d_ap=full[n], sd=sd, ci=[full[n] - 1.96 * sd, full[n] + 1.96 * sd],
                      halves_positive=frac)
        print(f'{n:8s} dAP {full[n]:+.4f}  approx 95% CI [{full[n] - 1.96 * sd:+.4f}, '
              f'{full[n] + 1.96 * sd:+.4f}]  positive in {frac * 100:.0f}% of halves')
    name = args.out or f'results/ap_uncertainty_{Path(args.cache).stem}.json'
    json.dump(out, open(name, 'w'), indent=1)


if __name__ == '__main__':
    main()
