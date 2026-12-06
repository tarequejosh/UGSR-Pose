"""Collect RTMPose-s predictions for every val person, plus a "zoomed second look" at
every joint, and cache them so that selection policies can be evaluated offline.

Zoomed second look at joint j of a person: crop the ORIGINAL image around RTMPose's
coarse prediction of j with a box `z` times the person box (same 3:4 aspect ratio),
resize it to the model input (192x256, i.e. 1/z more pixels per body part), run the same
RTMPose-s (with flip test), and read off joint j. z = 1.0 re-centres the crop without
zooming; it is the control for "a second, shifted look" (test-time augmentation).

Cost of one zoomed look = one RTMPose-s forward pass (x2 with flip), so refining K joints
costs K extra passes: the selection rule now decides a large share of the computation.

Usage (from the repo root):
    python tools/analysis/collect_zoom.py [--zooms 1.0 0.6 0.4] [--split val2017]
Writes results/cache/zoom_<split>.npz.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _bootstrap import setup  # noqa: E402

DEFAULT_CFG = 'configs/ugsr_rtmpose_s_coco_256x192.py'
DEFAULT_CKPT = 'checkpoints/rtmpose-s_coco_256x192.pth'


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=DEFAULT_CFG)
    ap.add_argument('--checkpoint', default=DEFAULT_CKPT)
    ap.add_argument('--zooms', type=float, nargs='*', default=[1.0, 0.6, 0.4])
    ap.add_argument('--ann-file', default=None, help='override the val annotation file')
    ap.add_argument('--img-prefix', default=None)
    ap.add_argument('--bbox-file', default=None, help='detector boxes (COCO results json)')
    ap.add_argument('--tag', default='val2017')
    ap.add_argument('--max-batches', type=int, default=0)
    ap.add_argument('--crop-batch', type=int, default=512)
    return ap.parse_args()


def main():
    args = parse_args()
    setup()
    import cv2
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner
    from mmpose.apis import init_model
    from mmpose.models.utils.tta import flip_vectors
    from mmpose.structures.bbox import get_warp_matrix

    init_default_scope('mmpose')
    cfg = Config.fromfile(args.config)
    ds = cfg.test_dataloader.dataset
    if args.ann_file:
        ds.ann_file = args.ann_file
    if args.img_prefix:
        ds.data_prefix = dict(img=args.img_prefix)
    if args.bbox_file:
        ds.bbox_file = args.bbox_file
    if args.max_batches:  # a reproducible random subset (same people for every model)
        cfg.test_dataloader.sampler = dict(type='DefaultSampler', shuffle=True, seed=0,
                                           round_up=False)
    model = init_model(cfg, args.checkpoint, device='cuda:0').eval()
    head = model.head
    flip_idx = model.dataset_meta['flip_indices']
    W, H = (int(v) for v in head.input_size)  # 192, 256
    mean = torch.tensor([123.675, 116.28, 103.53], device='cuda').view(1, 3, 1, 1)
    std = torch.tensor([58.395, 57.12, 57.375], device='cuda').view(1, 3, 1, 1)
    loader = Runner.build_dataloader(cfg.test_dataloader)

    def run(x):
        """x: [N,3,H,W] normalised. Flip-test logits -> keypoints, score, spread (input px)."""
        px, py = head.forward(model.extract_feat(x))
        fx, fy = flip_vectors(*head.forward(model.extract_feat(x.flip(-1))),
                              flip_indices=flip_idx)
        px, py = (px + fx) * 0.5, (py + fy) * 0.5
        info = head.coarse_from_logits(px, py)
        return info['coarse'], info['score'], info['spread']

    def to_tensor(crops):
        t = torch.from_numpy(np.stack(crops)).cuda().permute(0, 3, 1, 2).float()
        t = t[:, [2, 1, 0]]  # BGR -> RGB, as the data preprocessor does
        return (t - mean) / std

    keep = {k: [] for k in ('id', 'img_id', 'category_id', 'bbox_score', 'area_box',
                             'center', 'scale', 'kp', 'kscore', 'spread', 'gt', 'gt_area')}
    zoom = {z: {'kp': [], 'kscore': [], 'spread': []} for z in args.zooms}
    img_cache = {}
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if args.max_batches and bi >= args.max_batches:
                break
            data = model.data_preprocessor(batch, False)
            x, samples = data['inputs'], data['data_samples']
            coarse, score, spread = run(x)
            B, K, _ = coarse.shape
            ctr = np.stack([np.asarray(s.metainfo['input_center'], np.float64) for s in samples])
            scl = np.stack([np.asarray(s.metainfo['input_scale'], np.float64) for s in samples])
            size = np.array([W, H], np.float64)
            kp_img = coarse.cpu().numpy() / size * scl[:, None] + ctr[:, None] - 0.5 * scl[:, None]
            px2img = scl[:, 0] / W  # input px -> image px (aspect ratio is fixed)
            keep['kp'].append(kp_img)
            keep['kscore'].append(score.cpu().numpy())
            keep['spread'].append(spread.cpu().numpy() * px2img[:, None])
            keep['center'].append(ctr)
            keep['scale'].append(scl)
            for s in samples:
                m = s.metainfo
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
                    keep['gt'].append(np.zeros((K, 3)))
                    keep['gt_area'].append(0.0)

            # ---- zoomed second looks at every joint of every person
            imgs = []
            for s in (samples if args.zooms else []):
                p = s.metainfo['img_path']
                if p not in img_cache:
                    if len(img_cache) > 64:
                        img_cache.clear()
                    img_cache[p] = cv2.imread(p, cv2.IMREAD_COLOR)
                imgs.append(img_cache[p])
            for z in args.zooms:
                crops, meta = [], []
                for b in range(B):
                    zs = scl[b] * z
                    for j in range(K):
                        c = kp_img[b, j]
                        M = get_warp_matrix(c, zs, 0.0, (W, H))
                        crops.append(cv2.warpAffine(imgs[b], M, (W, H), flags=cv2.INTER_LINEAR))
                        meta.append((b, j, c, zs))
                kz = np.zeros((B, K, 2))
                sz = np.zeros((B, K))
                spz = np.zeros((B, K))
                for i0 in range(0, len(crops), args.crop_batch):
                    part = crops[i0:i0 + args.crop_batch]
                    cz, scz, spdz = run(to_tensor(part))
                    cz, scz, spdz = cz.cpu().numpy(), scz.cpu().numpy(), spdz.cpu().numpy()
                    for n, (b, j, c, zs) in enumerate(meta[i0:i0 + len(part)]):
                        kz[b, j] = cz[n, j] / size * zs + c - 0.5 * zs
                        sz[b, j] = scz[n, j]
                        spz[b, j] = spdz[n, j] * zs[0] / W
                zoom[z]['kp'].append(kz)
                zoom[z]['kscore'].append(sz)
                zoom[z]['spread'].append(spz)
            if bi % 10 == 0:
                print(f'batch {bi}/{len(loader)}', flush=True)

    batched = ('center', 'scale', 'kp', 'kscore', 'spread')  # lists of per-batch arrays
    out = {k: (np.concatenate(v) if k in batched else np.asarray(v)) for k, v in keep.items()}
    for z in args.zooms:
        for k, v in zoom[z].items():
            out[f'z{z:g}_{k}'] = np.concatenate(v)
    out['zooms'] = np.asarray(args.zooms)
    os.makedirs('results/cache', exist_ok=True)
    path = f'results/cache/zoom_{args.tag}.npz'
    np.savez_compressed(path, **out)
    print('saved', path, {k: v.shape for k, v in out.items()})


if __name__ == '__main__':
    main()
