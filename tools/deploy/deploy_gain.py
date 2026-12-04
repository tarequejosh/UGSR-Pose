"""Per-joint KS gain (95% image-bootstrap CI) of the deployable pipeline at each K over K = 0,
from the predictions eval_pipeline.py saves (results/cache/deploy_<backend>_<select>_k<K>.npz).
Ground truth and person areas come from a val2017 cache with GT boxes.

    python tools/deploy/deploy_gain.py --ks 3 5 17
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'analysis'))
from eval_policies import Cache, bootstrap_gain, keypoint_oks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt-cache', default='results/cache/zoom_patch_gt.npz')
    ap.add_argument('--prefix', default='results/cache/deploy_torch_learned')
    ap.add_argument('--ks', type=int, nargs='+', default=[3, 5, 17])
    args = ap.parse_args()
    c = Cache(args.gt_cache)
    pos = {int(i): n for n, i in enumerate(c.d['id'])}

    def load(k):
        d = np.load(f'{args.prefix}_k{k}.npz')
        kp = np.full_like(c.d['kp'], np.nan)
        hit = np.zeros(c.N, bool)
        for i, p in zip(d['id'], d['kp']):
            if int(i) in pos:
                kp[pos[int(i)]] = p
                hit[pos[int(i)]] = True
        return kp, hit

    kp0, hit = load(0)
    c.ks0 = keypoint_oks(kp0, c.gt, c.area)  # the deployable K=0 is the reference
    out = {'matched_people': int(hit.sum()), 'cache_people': int(c.N)}
    for k in args.ks:
        kp, h = load(k)
        g, ci = bootstrap_gain(c, kp, hit & h)
        out[f'k{k}'] = dict(d_ks=g, ci=[float(ci[0]), float(ci[1])])
        print(f'K={k:2d}: dKS {g:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  ({int((hit & h).sum())} people)')
    json.dump(out, open(f'results/deploy_gain_{Path(args.prefix).name}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
