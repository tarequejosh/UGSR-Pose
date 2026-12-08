"""Export the ONNX model used by the live demo (app/ugsr_live.py): the deployable pipeline of
ugsr_pose/models/deploy.py with extra outputs, and a variable number of people per call.

Outputs (P people, K refined joints, image pixels):
    keypoints [P,17,2]  final joints (refined where selected and kept by the gate)
    scores    [P,17]    RTMPose keypoint score
    spread    [P,17]    SimCC spread (per-joint uncertainty), image px
    coarse    [P,17,2]  RTMPose joints before refinement
    selected  [P,K]     joints the learned selector chose
    kept      [P,K]     1 if the refiner's gate kept its correction
    ref_unc   [P,K]     refiner's uncertainty of the refined position, image px

    python tools/deploy/export_demo.py --ckpt work_dirs/ugsr_rtmpose_s_coco_256x192_patch/epoch_6.pth
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _bootstrap import setup  # noqa: E402

OUT = ['keypoints', 'scores', 'spread', 'coarse', 'selected', 'kept', 'ref_unc']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/ugsr_rtmpose_s_coco_256x192_patch.py')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--selector', default='work_dirs/selector/selector_patch_noflip.pth')
    ap.add_argument('--image', default='data/coco/val2017/000000000785.jpg')
    ap.add_argument('--out', default='app/models/ugsr_pose_k3.onnx')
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
    sel = RefinabilitySelector()
    sel.load_state_dict(torch.load(args.selector, map_location='cpu'))
    pipe = SelectiveRefinePipeline(model, k=args.k, select='learned', selector=sel,
                                   details=True).eval()
    img = cv2.imread(args.image)[:, :, ::-1].astype(np.float32)
    H, W = img.shape[:2]
    frame = torch.from_numpy(img.copy()).permute(2, 0, 1)[None]
    center = torch.tensor([[W * 0.5, H * 0.5], [W * 0.4, H * 0.55]], dtype=torch.float32)
    scale = torch.tensor([[H * 0.6, H * 0.8], [H * 0.45, H * 0.6]], dtype=torch.float32)
    with torch.no_grad():
        ref = [t.numpy() for t in pipe(frame, center, scale)]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    dyn = {'frame': {2: 'H', 3: 'W'}, 'center': {0: 'P'}, 'scale': {0: 'P'}}
    dyn.update({o: {0: 'P'} for o in OUT})
    torch.onnx.export(pipe, (frame, center, scale), args.out, opset_version=17,
                      input_names=['frame', 'center', 'scale'], output_names=OUT,
                      dynamic_axes=dyn, dynamo=False)
    sess = ort.InferenceSession(args.out, providers=['CPUExecutionProvider'])
    for P in (2, 1):
        got = sess.run(None, {'frame': frame.numpy(), 'center': center[:P].numpy(),
                              'scale': scale[:P].numpy()})
        print(f'P={P}', {n: float(np.abs(a[:P].astype(np.float64) - b).max())
                         for n, a, b in zip(OUT, ref, got)})
    print('saved', args.out)


if __name__ == '__main__':
    main()
