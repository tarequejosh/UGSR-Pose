"""Export the end-to-end pipeline (frame + boxes -> keypoints) to ONNX and check that
onnxruntime reproduces PyTorch on a real COCO image.

    python tools/deploy/export_onnx.py --ckpt work_dirs/ugsr_rtmpose_s_coco_256x192_patch/epoch_6.pth --k 3
Writes deploy/ugsr_s_patch_k<K>_p<P>.onnx (P people per call, fixed shapes, opset 17).
TensorRT: trtexec --onnx=deploy/ugsr_s_patch_k3_p1.onnx --fp16 (on the Jetson, JetPack 6
ships TensorRT >= 8.6, which has GridSample, TopK, GatherElements and ScatterElements).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _bootstrap import setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/ugsr_rtmpose_s_coco_256x192_patch.py')
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--people', type=int, default=1)
    ap.add_argument('--select', default='learned', choices=['learned', 'spread', 'confidence'])
    ap.add_argument('--selector', default='work_dirs/selector/selector_patch_noflip.pth')
    ap.add_argument('--image', default='data/coco/val2017/000000000785.jpg')
    ap.add_argument('--out-dir', default='deploy')
    args = ap.parse_args()
    setup()
    import cv2
    import onnxruntime as ort
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmpose.apis import init_model

    from ugsr_pose.models import RefinabilitySelector, SelectiveRefinePipeline

    init_default_scope('mmpose')
    model = init_model(Config.fromfile(args.config), args.ckpt, device='cpu').eval()
    selector = None
    if args.select == 'learned':
        selector = RefinabilitySelector()
        selector.load_state_dict(torch.load(args.selector, map_location='cpu'))
    pipe = SelectiveRefinePipeline(model, k=args.k, select=args.select, selector=selector).eval()
    img = cv2.imread(args.image)[:, :, ::-1].astype(np.float32)
    H, W = img.shape[:2]
    frame = torch.from_numpy(img.copy()).permute(2, 0, 1)[None]
    P = args.people
    rng = np.random.default_rng(0)
    center = torch.tensor(np.stack([rng.uniform(0.4, 0.6, P) * W, rng.uniform(0.4, 0.6, P) * H],
                                   1), dtype=torch.float32)
    hgt = torch.tensor(rng.uniform(0.6, 0.9, P) * H, dtype=torch.float32)
    scale = torch.stack([hgt * 0.75, hgt], 1)
    with torch.no_grad():
        ref = [t.numpy() for t in pipe(frame, center, scale)]
    Path(args.out_dir).mkdir(exist_ok=True)
    path = f'{args.out_dir}/ugsr_s_patch_{args.select}_k{args.k}_p{P}.onnx'
    torch.onnx.export(pipe, (frame, center, scale), path, opset_version=17,
                      input_names=['frame', 'center', 'scale'],
                      output_names=['keypoints', 'scores', 'spread'],
                      dynamic_axes={'frame': {2: 'H', 3: 'W'}}, dynamo=False)
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    got = sess.run(None, {'frame': frame.numpy(), 'center': center.numpy(),
                          'scale': scale.numpy()})
    for name, a, b in zip(['keypoints', 'scores', 'spread'], ref, got):
        print(f'{name:10s} max |torch - onnxruntime| = {np.abs(a - b).max():.2e}')
    ops = sorted({n.op_type for n in __import__('onnx').load(path).graph.node})
    print('saved', path, '\nONNX operators:', ', '.join(ops))


if __name__ == '__main__':
    main()
