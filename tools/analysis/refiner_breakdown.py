"""Where does a refiner help? Breakdown of a refiner cache (collect_refiner.py) by RTMPose's
error (as % of sqrt(area)), by visibility and by joint, plus the visibility mix of the
joints each selection rule picks (K = 3).

    python tools/analysis/refiner_breakdown.py --cache results/cache/zoom_patch_gt.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_policies import Cache, keypoint_oks, select, split_mask  # noqa: E402
from learned_policy import features, fit  # noqa: E402

NAMES = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_sho', 'r_sho', 'l_elb', 'r_elb',
         'l_wri', 'r_wri', 'l_hip', 'r_hip', 'l_kne', 'r_kne', 'l_ank', 'r_ank']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='results/cache/zoom_patch_gt.npz')
    ap.add_argument('--out', default='results/refiner_breakdown.json')
    args = ap.parse_args()
    c = Cache(args.cache)
    gt, v = c.gt, c.gt[..., 2]
    lab = v > 0
    norm = np.sqrt(np.maximum(c.area, 1))[:, None]
    e0 = np.linalg.norm(c.d['kp'] - gt[..., :2], axis=-1) / norm * 100
    kr = c.z(0, 'kp')
    er = np.linalg.norm(kr - gt[..., :2], axis=-1) / norm * 100
    px2img = c.d['scale'][:, :1] / 192.0
    own = np.log(c.z(0, 'spread') + 1e-9) < c.d['z0_logb0'] + np.log(px2img)
    ksr = keypoint_oks(kr, gt, c.area)
    ksg = keypoint_oks(np.where(own[..., None], kr, c.d['kp']), gt, c.area)
    out = dict(bins=[], visibility={}, joints={}, selection_mix={})
    print(f'{"bin":>10} {"n":>6} {"coarse":>7} {"refined":>7} {"better%":>8} {"dKS":>8} '
          f'{"keep%":>6} {"dKS gated":>9}')
    for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20), (20, 40), (40, np.inf)]:
        m = lab & (e0 >= lo) & (e0 < hi)
        row = dict(lo=lo, hi=float(hi), n=int(m.sum()), coarse=float(e0[m].mean()),
                   refined=float(er[m].mean()), better=float(np.mean(er[m] < e0[m])),
                   dks=float(np.nanmean((ksr - c.ks0)[m])), keep=float(own[m].mean()),
                   dks_gated=float(np.nanmean((ksg - c.ks0)[m])))
        out['bins'].append(row)
        print(f'[{lo:3},{hi:>4}) {row["n"]:6d} {row["coarse"]:7.2f} {row["refined"]:7.2f} '
              f'{row["better"] * 100:8.1f} {row["dks"]:+8.4f} {row["keep"] * 100:6.1f} '
              f'{row["dks_gated"]:+9.4f}')
    for name, val in (('occluded', 1), ('visible', 2)):
        m = lab & (v == val)
        out['visibility'][name] = dict(n=int(m.sum()), dks=float(np.nanmean((ksr - c.ks0)[m])),
                                       dks_gated=float(np.nanmean((ksg - c.ks0)[m])),
                                       keep=float(own[m].mean()))
        print(name, out['visibility'][name])
    g = np.nanmean(np.where(lab, ksg - c.ks0, np.nan), 0)
    out['joints'] = {n: float(x) for n, x in zip(NAMES, g)}
    print('per joint dKS (gated):', ', '.join(f'{n} {x:+.4f}' for n, x in zip(NAMES, g)))

    gain = ksr - c.ks0
    X = features(c, 0, False)
    h = [split_mask(c.d['img_id'], 'dev'), split_mask(c.d['img_id'], 'test')]
    ps = np.zeros(gain.shape)
    for tr, te in ((h[0], h[1]), (h[1], h[0])):
        m = lab & tr[:, None]
        ps[te] = fit(X[m], np.maximum(gain[m], 0)).predict(
            X[te].reshape(-1, X.shape[-1])).reshape(-1, 17)
    learned = np.zeros_like(lab)
    np.put_along_axis(learned, np.argsort(-ps, 1)[:, :3], True, 1)
    rng = np.random.default_rng(0)
    for name in ('random', 'confidence', 'spread', 'learned'):
        s = learned if name == 'learned' else select(c, name, 3, 0, rng)
        vv = v[s]
        out['selection_mix'][name] = {f'v{k}': float(np.mean(vv == k)) for k in (0, 1, 2)}
        print(f'K=3 {name:10s}', out['selection_mix'][name])
    json.dump(out, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
