"""Step 4: the main experiment of the research plan.

Under the same budget K (joints refined per person), compare which joints to refine:

    spread      the K most uncertain joints (our method)
    confidence  the K joints with the lowest RTMPose score
    random      K random joints
    all         every joint (K = 17, the most expensive option)
    none        plain RTMPose-s (K = 0)

    python tools/budget_sweep.py --checkpoint work_dirs/.../best_coco_AP_epoch_20.pth
    python tools/budget_sweep.py --checkpoint ... --budgets 1 2 3 5 --max-people 2000

Writes results/budget_sweep.csv, results/budget_sweep.md and results/ap_vs_budget.png.
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

from _bootstrap import setup, user_path

DEFAULT_CONFIG = 'configs/ugsr_rtmpose_s_coco_256x192.py'
KEYS = ['coco/AP', 'coco/AP .5', 'coco/AP .75', 'ugsr/ks_occluded_final',
        'ugsr/ks_visible_final', 'ugsr/ks_all_final', 'ugsr/selected_fail_rate',
        'ugsr/selected_ks_gain', 'ugsr/fail_auroc_spread', 'ugsr/fail_auroc_confidence',
        'ugsr/ece_spread']


def parse_args():
    ap = argparse.ArgumentParser(description='Budget sweep for UGSR-Pose')
    ap.add_argument('--config', default=DEFAULT_CONFIG)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--budgets', type=int, nargs='+', default=[1, 2, 3, 5])
    ap.add_argument('--selects', nargs='+', default=['spread', 'confidence', 'random'])
    ap.add_argument('--max-people', type=int, default=0,
                    help='evaluate only the first N people (0 = all of val2017)')
    ap.add_argument('--no-flip', action='store_true')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out-dir', default='results')
    return ap.parse_args()


def main():
    args = parse_args()
    config, ckpt, out_dir = user_path(args.config), user_path(args.checkpoint), args.out_dir
    setup()
    import torch
    from mmengine.config import Config
    from mmengine.evaluator import Evaluator
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from mmpose.apis import init_model

    init_default_scope('mmpose')
    cfg = Config.fromfile(config)
    cfg.model.test_cfg.flip_test = not args.no_flip
    model = init_model(cfg, ckpt, device=args.device)
    model.eval()

    loader_cfg = copy.deepcopy(cfg.test_dataloader)
    if args.max_people > 0:
        loader_cfg.dataset.indices = args.max_people
    loader = Runner.build_dataloader(loader_cfg)
    n = len(loader.dataset)
    print(f'Evaluating {n} people from {loader_cfg.dataset.ann_file}')

    settings = [('none', 0)]
    settings += [(s, k) for k in args.budgets for s in args.selects]
    settings += [('all', 17)]

    rows = []
    for select, k in settings:
        model.test_cfg['refine_k'] = k
        model.test_cfg['select'] = select
        torch.manual_seed(0)  # same "random" joints for every run
        metric_cfgs = copy.deepcopy(cfg.test_evaluator)
        if args.max_people > 0:
            # With a subset, score AP against the evaluated people only (not all of val2017).
            for m in metric_cfgs:
                if m['type'] == 'CocoMetric':
                    m['ann_file'] = None
        evaluator = Evaluator(metric_cfgs)
        evaluator.dataset_meta = loader.dataset.metainfo
        t0 = time.time()
        with torch.no_grad():
            for batch in loader:
                outputs = model.test_step(batch)
                evaluator.process(data_samples=outputs, data_batch=batch)
        metrics = evaluator.evaluate(n)
        row = dict(select=select, k=k, seconds=round(time.time() - t0, 1))
        row.update({key: metrics.get(key, float('nan')) for key in KEYS})
        rows.append(row)
        print(f'[{select:10s} K={k:2d}] AP={row["coco/AP"]:.4f}  '
              f'occluded-joint OKS={row["ugsr/ks_occluded_final"]:.4f}')

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'budget_sweep.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(out / 'budget_sweep.json', 'w') as f:
        json.dump(dict(checkpoint=ckpt, people=n, rows=rows), f, indent=2)

    header = ['select', 'K', 'AP', 'AP50', 'AP75', 'OKS occluded', 'OKS visible',
              'selected were wrong', 'OKS gain on selected']
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for r in rows:
        lines.append('| ' + ' | '.join([
            r['select'], str(r['k']), f"{r['coco/AP']:.3f}", f"{r['coco/AP .5']:.3f}",
            f"{r['coco/AP .75']:.3f}", f"{r['ugsr/ks_occluded_final']:.3f}",
            f"{r['ugsr/ks_visible_final']:.3f}", f"{r['ugsr/selected_fail_rate']:.2f}",
            f"{r['ugsr/selected_ks_gain']:+.4f}"]) + ' |')
    base = rows[0]
    lines += ['', f"Failure detection AUROC (K=0): spread {base['ugsr/fail_auroc_spread']:.3f}, "
                  f"RTMPose confidence {base['ugsr/fail_auroc_confidence']:.3f}. "
                  f"ECE of the calibrated spread: {base['ugsr/ece_spread']:.3f}."]
    (out / 'budget_sweep.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for select in args.selects:
            pts = sorted((r['k'], r['coco/AP']) for r in rows if r['select'] == select)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker='o', label=select)
        ax.axhline(base['coco/AP'], color='gray', ls='--', label='RTMPose-s (K=0)')
        full = [r for r in rows if r['select'] == 'all'][0]
        ax.axhline(full['coco/AP'], color='black', ls=':', label='refine all 17')
        ax.set_xlabel('joints refined per person (K)')
        ax.set_ylabel('COCO AP (GT boxes)')
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / 'ap_vs_budget.png', dpi=150)
        print(f'Saved {out / "ap_vs_budget.png"}')
    except ImportError:
        pass


if __name__ == '__main__':
    main()
