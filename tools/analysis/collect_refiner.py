"""Cache a trained refiner's answer for EVERY joint of every val person (plus RTMPose's
coarse answer), in the same format as collect_zoom.py, so that selection rules, budgets
and gates can be evaluated offline with eval_policies.py / learned_policy.py.

The refiner's entry is stored under the pseudo-zoom key 0 ('z0_*'):
    z0_kp      refined keypoints (image px)
    z0_spread  exp(log_b) of the refined position (Laplace scale, image px)
    z0_kscore  RTMPose's score (the refiner has no score of its own)
    z0_logb0   predicted log Laplace scale of the coarse position (input px)

    python tools/analysis/collect_refiner.py --config configs/ugsr_rtmpose_s_coco_256x192_patch.py \
        --checkpoint work_dirs/ugsr_rtmpose_s_coco_256x192_patch/epoch_8.pth --tag patch_gt
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _bootstrap import setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--bbox-file', default=None)
    ap.add_argument('--ann-file', default=None, help='e.g. annotations/person_keypoints_train2017.json')
    ap.add_argument('--img-prefix', default=None, help='e.g. train2017/')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--max-batches', type=int, default=0)
    ap.add_argument('--no-flip', action='store_true', help='deployed path: no flip test')
    args = ap.parse_args()
    setup()
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from mmpose.apis import init_model

    init_default_scope('mmpose')
    cfg = Config.fromfile(args.config)
    if args.bbox_file:
        cfg.test_dataloader.dataset.bbox_file = args.bbox_file
    if args.ann_file:
        cfg.test_dataloader.dataset.ann_file = args.ann_file
    if args.img_prefix:
        cfg.test_dataloader.dataset.data_prefix = dict(img=args.img_prefix)
    if args.max_batches:  # a reproducible random subset instead of the first images
        cfg.test_dataloader.sampler = dict(type='DefaultSampler', shuffle=True, seed=0,
                                           round_up=False)
    cfg.model.test_cfg.update(refine_k=17, select='all', gate=False, flip_test=not args.no_flip)
    model = init_model(cfg, args.checkpoint, device='cuda:0').eval()
    W, H = (int(v) for v in model.head.input_size)
    loader = Runner.build_dataloader(cfg.test_dataloader)
    keys = ('id', 'img_id', 'category_id', 'bbox_score', 'area_box', 'center', 'scale', 'kp',
            'kscore', 'spread', 'gt', 'gt_area', 'z0_kp', 'z0_kscore', 'z0_spread', 'z0_logb0')
    keep = {k: [] for k in keys}
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if args.max_batches and bi >= args.max_batches:
                break
            for s in model.test_step(batch):
                m, p = s.metainfo, s.pred_instances
                ctr = np.asarray(m['input_center'], np.float64)
                scl = np.asarray(m['input_scale'], np.float64)
                px2img = scl[0] / W
                kp_ref = np.asarray(p.keypoints[0], np.float64)
                delta = np.asarray(p.refine_delta[0], np.float64) * scl / np.array([W, H])
                keep['kp'].append(kp_ref - delta)
                keep['z0_kp'].append(kp_ref)
                keep['kscore'].append(np.asarray(p.keypoint_scores[0], np.float64))
                keep['z0_kscore'].append(np.asarray(p.keypoint_scores[0], np.float64))
                keep['spread'].append(np.asarray(p.keypoint_uncertainty[0]) * px2img)
                keep['z0_spread'].append(np.exp(np.asarray(p.refined_log_b[0])) * px2img)
                keep['z0_logb0'].append(np.asarray(p.refined_log_b0[0], np.float64))
                keep['center'].append(ctr)
                keep['scale'].append(scl)
                keep['id'].append(m['id'])
                keep['img_id'].append(m['img_id'])
                keep['category_id'].append(m.get('category_id', 1))
                bs = s.gt_instances.get('bbox_scores', None)
                keep['bbox_score'].append(float(bs[0]) if bs is not None and len(bs) else 1.0)
                keep['area_box'].append(float(np.prod(s.gt_instances.bbox_scales[0])))
                raw = m.get('raw_ann_info', None)
                if isinstance(raw, list):
                    raw = raw[0] if raw else None
                if raw is not None and 'keypoints' in raw:
                    keep['gt'].append(np.asarray(raw['keypoints'], np.float64).reshape(-1, 3))
                    keep['gt_area'].append(float(raw.get('area', 0.0)))
                else:
                    keep['gt'].append(np.zeros((kp_ref.shape[0], 3)))
                    keep['gt_area'].append(0.0)
            if bi % 20 == 0:
                print(f'batch {bi}/{len(loader)}', flush=True)
    out = {k: np.asarray(v) for k, v in keep.items()}
    out['zooms'] = np.asarray([0.0])
    os.makedirs('results/cache', exist_ok=True)
    path = f'results/cache/zoom_{args.tag}.npz'
    np.savez_compressed(path, **out)
    print('saved', path, {k: v.shape for k, v in out.items()})


if __name__ == '__main__':
    main()
