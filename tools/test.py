"""Evaluate one setting on COCO val2017 (ground-truth boxes): AP + keypoint metrics.

    python tools/test.py --checkpoint checkpoints/rtmpose-s_coco_256x192.pth --k 0
    python tools/test.py --checkpoint work_dirs/.../best_coco_AP_epoch_20.pth --k 3

For the full comparison over budgets and selection rules use tools/budget_sweep.py.
"""
import argparse

from _bootstrap import setup, user_path

DEFAULT_CONFIG = 'configs/ugsr_rtmpose_s_coco_256x192.py'


def main():
    ap = argparse.ArgumentParser(description='Evaluate UGSR-Pose')
    ap.add_argument('--config', default=DEFAULT_CONFIG)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--k', type=int, default=3, help='joints refined per person')
    ap.add_argument('--select', default='spread',
                    choices=['spread', 'confidence', 'random', 'all', 'none'])
    ap.add_argument('--no-flip', action='store_true', help='disable flip test')
    ap.add_argument('--work-dir', default='work_dirs/test')
    args = ap.parse_args()
    config, ckpt = user_path(args.config), user_path(args.checkpoint)
    setup()
    from mmengine.config import Config
    from mmengine.runner import Runner

    cfg = Config.fromfile(config)
    cfg.work_dir = args.work_dir
    cfg.load_from = ckpt
    cfg.model.test_cfg.refine_k = args.k
    cfg.model.test_cfg.select = args.select
    cfg.model.test_cfg.flip_test = not args.no_flip
    metrics = Runner.from_cfg(cfg).test()
    print('\n'.join(f'{k:35s} {v:.4f}' for k, v in metrics.items()
                    if isinstance(v, (int, float))))


if __name__ == '__main__':
    main()
