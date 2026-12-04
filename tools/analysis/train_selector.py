"""Train the in-graph refinability selector on refiner outputs from TRAIN2017 people
(collect_refiner.py --ann-file ...train2017.json --max-batches 200), so that val2017 stays
untouched. Target: the per-joint OKS gain the refiner achieves with its own gate
(log_b < log_b0), clipped at 0; only labelled joints.

    python tools/analysis/train_selector.py --cache results/cache/zoom_patch_train_sub.npz \
        --out work_dirs/selector/selector_patch.pth
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'mmpose'), str(ROOT), str(Path(__file__).resolve().parent)]
from eval_policies import Cache  # noqa: E402

from ugsr_pose.evaluation.functional import keypoint_oks  # noqa: E402


def cache_inputs(c: Cache, W=192.0, H=256.0):
    """Per-person tensors in the selector's units, rebuilt from an image-space cache."""
    scl, ctr = c.d['scale'], c.d['center']
    coarse = (c.d['kp'] - ctr[:, None] + 0.5 * scl[:, None]) / scl[:, None] * np.array([W, H])
    spread = c.d['spread'] / (scl[:, :1] / W)
    return coarse, c.d['kscore'], spread, scl


def own_gain(c: Cache):
    px2img = c.d['scale'][:, :1] / 192.0
    own = np.log(c.z(0, 'spread') + 1e-9) < c.d['z0_logb0'] + np.log(px2img)
    ksr = keypoint_oks(c.z(0, 'kp'), c.gt, c.area)
    return np.where(own, ksr - c.ks0, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='results/cache/zoom_patch_train_sub.npz')
    ap.add_argument('--out', default='work_dirs/selector/selector_patch.pth')
    ap.add_argument('--steps', type=int, default=3000)
    args = ap.parse_args()
    import torch

    from ugsr_pose.models.selector import RefinabilitySelector
    torch.manual_seed(0)
    c = Cache(args.cache)
    coarse, score, spread, scl = (torch.tensor(a, dtype=torch.float32)
                                  for a in cache_inputs(c))
    gain = own_gain(c)
    lab = torch.tensor(np.isfinite(gain))
    y = torch.tensor(np.nan_to_num(np.maximum(gain, 0.0)), dtype=torch.float32)
    sel = RefinabilitySelector()
    with torch.no_grad():
        f = sel.features(coarse, score, spread, scl)[..., :5][lab]
        sel.mu.copy_(f.mean(0))
        sel.sd.copy_(f.std(0) + 1e-6)
    opt = torch.optim.AdamW(sel.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    n = coarse.shape[0]
    for step in range(args.steps):
        idx = torch.randint(0, n, (1024,))
        pred = sel(coarse[idx], score[idx], spread[idx], scl[idx])
        m = lab[idx]
        loss = ((pred - y[idx] * 100) ** 2)[m].mean()   # gain in units of 0.01 OKS
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f'step {step} loss {loss.item():.4f}', flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(sel.state_dict(), args.out)
    print('saved', args.out, 'people', n, 'labelled joints', int(lab.sum()))


if __name__ == '__main__':
    main()
