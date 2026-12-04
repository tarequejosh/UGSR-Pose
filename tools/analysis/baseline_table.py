"""AP / per-joint OKS of the plain models (no refinement) from the caches, with FLOPs:
the accuracy-compute curve that any refinement method has to beat.

    python tools/analysis/baseline_table.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_policies import Cache, coco_ap  # noqa: E402

ROWS = [('RTMPose-t', 'GT', 'results/cache/zoom_t_gt.npz'),
        ('RTMPose-s', 'GT', 'results/cache/zoom_val2017.npz'),
        ('RTMPose-m', 'GT', 'results/cache/zoom_m_gt.npz'),
        ('RTMPose-t', 'det', 'results/cache/zoom_t_det.npz'),
        ('RTMPose-s', 'det', 'results/cache/zoom_s_det.npz'),
        ('RTMPose-m', 'det', 'results/cache/zoom_m_det.npz')]


def main():
    flops = json.load(open('results/complexity.json'))
    out = []
    for name, boxes, path in ROWS:
        if not os.path.exists(path):
            continue
        c = Cache(path)
        ap, full = coco_ap(c, c.d['kp'], c.d['kscore'], np.ones(c.N, bool))
        row = dict(model=name, boxes=boxes, gflops=flops[name]['gflops'],
                   params_m=flops[name]['params_m'], AP=ap, AP50=full['AP .5'],
                   AP75=full['AP .75'], APm=full['AP (M)'], APl=full['AP (L)'])
        if boxes == 'GT':
            v = c.gt[..., 2]
            row['KS_all'] = float(np.nanmean(c.ks0))
            row['KS_occl'] = float(np.nanmean(np.where(v == 1, c.ks0, np.nan)))
        out.append(row)
        print(f'{name} {boxes:3s} {row["gflops"]:.3f} GF  AP {ap:.4f}  AP50 {row["AP50"]:.4f} '
              f'AP75 {row["AP75"]:.4f}  APm {row["APm"]:.4f}  APl {row["APl"]:.4f}  '
              + (f'KS {row["KS_all"]:.4f} occl {row["KS_occl"]:.4f}' if boxes == 'GT' else ''))
    json.dump(out, open('results/baselines.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
