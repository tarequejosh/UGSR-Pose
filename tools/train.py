"""Step 3: train the refiner (RTMPose-s stays frozen).

    python tools/train.py                       # default config, AMP on
    python tools/train.py --epochs 5            # quick run
    python tools/train.py --resume              # continue the last run

Logs and checkpoints go to work_dirs/<config name>/ (best_coco_AP_*.pth is the one to keep).
"""
import argparse
import os.path as osp

from _bootstrap import setup, user_path

DEFAULT_CONFIG = 'configs/ugsr_rtmpose_s_coco_256x192.py'


def parse_args():
    ap = argparse.ArgumentParser(description='Train UGSR-Pose')
    ap.add_argument('config', nargs='?', default=DEFAULT_CONFIG)
    ap.add_argument('--work-dir', help='where to save logs and checkpoints')
    ap.add_argument('--epochs', type=int, help='override max_epochs')
    ap.add_argument('--batch-size', type=int, help='override the training batch size')
    ap.add_argument('--workers', type=int, help='override dataloader workers')
    ap.add_argument('--no-amp', action='store_true', help='train in fp32')
    ap.add_argument('--resume', action='store_true', help='resume the latest checkpoint')
    ap.add_argument('--seed', type=int, help='override randomness.seed (repeat runs)')
    return ap.parse_args()


def main():
    args = parse_args()
    config = user_path(args.config)
    setup()
    from mmengine.config import Config
    from mmengine.runner import Runner, find_latest_checkpoint

    cfg = Config.fromfile(config)
    cfg.work_dir = args.work_dir or osp.join('work_dirs', osp.splitext(osp.basename(config))[0])
    if args.seed is not None:
        cfg.randomness = dict(seed=args.seed)
    if args.epochs:
        cfg.train_cfg.max_epochs = args.epochs
        cfg.param_scheduler[1].end = args.epochs
        cfg.param_scheduler[1].T_max = args.epochs
        cfg.train_cfg.val_interval = min(cfg.train_cfg.val_interval, args.epochs)
    if args.batch_size:
        cfg.train_dataloader.batch_size = args.batch_size
    if args.workers is not None:
        cfg.train_dataloader.num_workers = args.workers
        cfg.train_dataloader.persistent_workers = args.workers > 0
    if not args.no_amp:
        cfg.optim_wrapper.type = 'AmpOptimWrapper'
        cfg.optim_wrapper.loss_scale = 'dynamic'
    if args.resume and find_latest_checkpoint(cfg.work_dir) is not None:
        cfg.resume = True
        cfg.load_from = None

    if cfg.load_from and not osp.exists(cfg.load_from):
        raise SystemExit(f'{cfg.load_from} not found. Run: python tools/download_data.py')
    Runner.from_cfg(cfg).train()


if __name__ == '__main__':
    main()
