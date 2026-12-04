"""What does the refiner do to the selected val joints, in pixels?

Usage: python diag_refine.py <config> <checkpoint> [k] [select] [max_batches]
Errors are in image pixels, normalised by sqrt(gt area) x 100 so people of different sizes
compare (roughly '% of person size').
"""
import sys
import numpy as np

from pathlib import Path  # noqa: E402
ROOT = str(Path(__file__).resolve().parents[2])
sys.path[:0] = [str(Path(ROOT) / 'mmpose'), ROOT]
import os
os.chdir(ROOT)
import ugsr_pose  # noqa
import torch
from mmengine.config import Config
from mmengine.runner import Runner
from mmpose.apis import init_model


def main():
    cfg_path, ckpt = sys.argv[1], sys.argv[2]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    sel = sys.argv[4] if len(sys.argv) > 4 else 'spread'
    max_batches = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9

    cfg = Config.fromfile(cfg_path)
    cfg.model.test_cfg.refine_k = k
    cfg.model.test_cfg.select = sel
    if len(sys.argv) > 6:
        cfg.model.test_cfg.gate = bool(int(sys.argv[6]))
    model = init_model(cfg, ckpt, device='cuda:0')
    model.eval()
    loader = Runner.build_dataloader(cfg.test_dataloader)

    rows = []  # coarse_err, final_err, delta_norm, v, area
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            for ds in model.test_step(batch):
                raw = ds.get('raw_ann_info', None)
                if isinstance(raw, list):
                    raw = raw[0] if raw else None
                if raw is None:
                    continue
                p = ds.pred_instances
                final = np.asarray(p.keypoints)[0, :, :2]
                delta = np.asarray(p.refine_delta)[0]
                scale = np.asarray(ds.input_scale) / np.asarray(ds.input_size)
                coarse = final - delta * scale[None]
                mask = np.asarray(p.refined_mask)[0].astype(bool)
                app = np.asarray(p.get('refine_applied', p.refined_mask))[0].astype(bool)
                gt = np.asarray(raw['keypoints'], dtype=np.float64).reshape(-1, 3)
                area = float(raw.get('area', raw['bbox'][2] * raw['bbox'][3]))
                norm = np.sqrt(max(area, 1.0)) / 100.0
                for j in np.where(mask & (gt[:, 2] > 0))[0]:
                    rows.append((np.linalg.norm(coarse[j] - gt[j, :2]) / norm,
                                 np.linalg.norm(final[j] - gt[j, :2]) / norm,
                                 np.linalg.norm(delta[j] * scale) / norm, gt[j, 2], app[j]))

    r = np.array(rows)
    ce, fe, dn, v, ap = r.T
    print(f'selected labelled joints: {len(r)}   (k={k}, select={sel})')
    print(f'mean err coarse {ce.mean():.2f}  refined {fe.mean():.2f}   '
          f'median coarse {np.median(ce):.2f}  refined {np.median(fe):.2f}   '
          f'improved {np.mean(fe < ce) * 100:.1f}%   mean |delta| {dn.mean():.2f}')
    print('by coarse error (units: % of sqrt(area)):')
    print('  bin            n   coarse  refined  improved%  |delta|  kept%')
    for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20), (20, 1e9)]:
        m = (ce >= lo) & (ce < hi)
        if m.any():
            print(f'  [{lo:>4},{hi if hi < 1e9 else "inf":>4})  {m.sum():6d}  {ce[m].mean():6.2f}  '
                  f'{fe[m].mean():7.2f}  {np.mean(fe[m] < ce[m]) * 100:8.1f}  {dn[m].mean():6.2f}  {ap[m].mean() * 100:5.1f}')
    for name, m in [('occluded v=1', v == 1), ('visible  v=2', v == 2)]:
        if m.any():
            print(f'  {name}: n={m.sum()}  coarse {ce[m].mean():.2f}  refined {fe[m].mean():.2f}  '
                  f'improved {np.mean(fe[m] < ce[m]) * 100:.1f}%')


if __name__ == '__main__':
    main()
