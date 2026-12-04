"""COCO val2017 accuracy of the DEPLOYABLE pipeline (frame + boxes -> keypoints, patches cut
straight from the frame, no flip test), in PyTorch or through onnxruntime. Checks that the
deployment path gives the accuracy measured with the research code.

    python tools/deploy/eval_pipeline.py --ckpt work_dirs/ugsr_rtmpose_s_coco_256x192_patch/epoch_6.pth --k 0 3
    python tools/deploy/eval_pipeline.py --ckpt ... --k 3 --onnx deploy/ugsr_s_patch_k3_p1.onnx
Ground-truth boxes (MMPose's GetBBoxCenterScale: box centre, 1.25 x box size, 3:4 aspect).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _bootstrap import setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/ugsr_rtmpose_s_coco_256x192_patch.py')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--k', type=int, nargs='+', default=[0, 3])
    ap.add_argument('--select', default='learned', choices=['learned', 'spread', 'confidence'])
    ap.add_argument('--selector', default='work_dirs/selector/selector_patch_noflip.pth')
    ap.add_argument('--onnx', default=None, help='evaluate this ONNX file (P=1) instead')
    ap.add_argument('--ann', default='data/coco/annotations/person_keypoints_val2017.json')
    ap.add_argument('--img-dir', default='data/coco/val2017')
    ap.add_argument('--max-images', type=int, default=0)
    args = ap.parse_args()
    setup()
    import cv2
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmpose.apis import init_model
    from mmpose.datasets.datasets.utils import parse_pose_metainfo
    from mmpose.evaluation.metrics import CocoMetric
    from xtcocotools.coco import COCO

    from ugsr_pose.models import RefinabilitySelector, SelectiveRefinePipeline

    init_default_scope('mmpose')
    coco = COCO(args.ann)
    img_ids = [i for i in sorted(coco.getImgIds())
               if any(a['num_keypoints'] > 0 for a in coco.loadAnns(coco.getAnnIds(imgIds=i)))]
    if args.max_images:
        img_ids = img_ids[:args.max_images]
    model = init_model(Config.fromfile(args.config), args.ckpt, device='cuda:0').eval()
    meta = parse_pose_metainfo(dict(from_file='configs/_base_/datasets/coco.py'))
    sess = None
    if args.onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.onnx, providers=['CUDAExecutionProvider',
                                                          'CPUExecutionProvider'])
    selector = None
    if args.select == 'learned':
        selector = RefinabilitySelector()
        selector.load_state_dict(torch.load(args.selector, map_location='cpu'))
    results = {}
    for k in args.k:
        pipe = SelectiveRefinePipeline(model, k=k, select=args.select,
                                       selector=selector).cuda().eval()
        metric = CocoMetric(ann_file=args.ann)
        metric.dataset_meta = meta
        res = []
        for n, iid in enumerate(img_ids):
            info = coco.loadImgs(iid)[0]
            anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False))
                    if a['num_keypoints'] > 0]
            img = cv2.imread(f'{args.img_dir}/{info["file_name"]}')[:, :, ::-1]
            frame = torch.from_numpy(img.astype(np.float32).copy()).permute(2, 0, 1)[None]
            boxes = np.array([a['bbox'] for a in anns], np.float32)
            ctr = boxes[:, :2] + 0.5 * boxes[:, 2:]
            wh = boxes[:, 2:] * 1.25
            w = np.where(wh[:, 0] > wh[:, 1] * 0.75, wh[:, 0], wh[:, 1] * 0.75)
            h = np.where(wh[:, 0] > wh[:, 1] * 0.75, wh[:, 0] / 0.75, wh[:, 1])
            scl = np.stack([w, h], 1)
            if sess is not None:
                outs = [sess.run(None, {'frame': frame.numpy(), 'center': ctr[i:i + 1],
                                        'scale': scl[i:i + 1]}) for i in range(len(anns))]
                kp = np.concatenate([o[0] for o in outs])
                sc = np.concatenate([o[1] for o in outs])
            else:
                with torch.no_grad():
                    kp, sc, _ = pipe(frame.cuda(), torch.from_numpy(ctr).cuda(),
                                     torch.from_numpy(scl).cuda())
                kp, sc = kp.cpu().numpy(), sc.cpu().numpy()
            for i, a in enumerate(anns):
                res.append((dict(id=a['id'], img_id=iid, category_id=1, keypoints=kp[i:i + 1],
                                 keypoint_scores=sc[i:i + 1], bbox_scores=np.ones(1),
                                 areas=np.array([scl[i, 0] * scl[i, 1]])), {}))
            if n % 1000 == 0:
                print(f'K={k}: {n}/{len(img_ids)} images', flush=True)
        if args.max_images:
            metric.coco.getImgIds = lambda *a_, **kw: img_ids  # noqa
        ap_ = metric.compute_metrics(res)['AP']
        tag_ = 'onnx' if sess is not None else 'torch'
        Path('results/cache').mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f'results/cache/deploy_{tag_}_{args.select}_k{k}.npz',
                            id=np.array([r[0]['id'] for r in res]),
                            kp=np.concatenate([r[0]['keypoints'] for r in res]),
                            kscore=np.concatenate([r[0]['keypoint_scores'] for r in res]))
        results[f'k{k}'] = ap_
        print(f'deployable pipeline, K={k} ({args.select}, gate), no flip: AP {ap_:.4f}')
        if sess is not None:
            break
    tag = 'onnx' if sess is not None else 'torch'
    Path('results').mkdir(exist_ok=True)
    json.dump(results, open(f'results/deploy_pipeline_{tag}_{args.select}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
