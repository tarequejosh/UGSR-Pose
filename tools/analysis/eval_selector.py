"""Evaluate the in-graph selector (trained on train2017) on the val2017 refiner cache, with
the refiner's own gate, against spread / confidence / random selection at the same K.

    python tools/analysis/eval_selector.py --selector work_dirs/selector/selector_patch.pth
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_policies import Cache, bootstrap_gain, coco_ap, select  # noqa: E402
from train_selector import cache_inputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='results/cache/zoom_patch_gt.npz')
    ap.add_argument('--selector', default='work_dirs/selector/selector_patch.pth')
    ap.add_argument('--budgets', type=int, nargs='+', default=[1, 2, 3, 5])
    ap.add_argument('--out', default='results/selector_eval.json')
    args = ap.parse_args()
    import torch

    from ugsr_pose.models.selector import RefinabilitySelector
    c = Cache(args.cache)
    sel_net = RefinabilitySelector()
    sel_net.load_state_dict(torch.load(args.selector, map_location='cpu'))
    sel_net.eval()
    with torch.no_grad():
        score = sel_net(*(torch.tensor(a, dtype=torch.float32) for a in cache_inputs(c)))
    score = score.numpy()
    px2img = c.d['scale'][:, :1] / 192.0
    own = np.log(c.z(0, 'spread') + 1e-9) < c.d['z0_logb0'] + np.log(px2img)
    allm = np.ones(c.N, bool)
    has_gt = c.gt[..., 2].any()
    base = coco_ap(c, c.d['kp'], c.d['kscore'], allm)[0]
    print(f'base AP {base:.4f}')
    rows = []
    for k in args.budgets:
        for name in ('random', 'confidence', 'spread', 'selector'):
            if name == 'selector':
                s = np.zeros(own.shape, bool)
                np.put_along_axis(s, np.argsort(-score, 1)[:, :k], True, 1)
            else:
                s = select(c, name, k, 0, np.random.default_rng(0))
            use = s & own
            kp = np.where(use[..., None], c.z(0, 'kp'), c.d['kp'])
            a = coco_ap(c, kp, c.d['kscore'], allm)[0]
            row = dict(k=k, select=name, ap=a, d_ap=a - base, kept=float(use.sum(1).mean()))
            msg = ''
            if has_gt:
                g, ci = bootstrap_gain(c, kp, allm)
                row.update(ks_gain=g, ci=list(ci))
                msg = f'dKS {g:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]'
            rows.append(row)
            print(f'K={k} {name:10s} AP {a:.4f} ({a - base:+.4f}) {msg} kept {use.sum(1).mean():.2f}')
    json.dump(dict(base=base, cache=args.cache, rows=rows), open(args.out, 'w'), indent=1,
              default=float)


if __name__ == '__main__':
    main()
