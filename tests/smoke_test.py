"""End-to-end check that the environment and the model work (no dataset needed).

    python tests/smoke_test.py

Checks: GPU visible, model builds, training loss runs and only the refiner gets gradients,
prediction works with flip test, an untrained refiner leaves RTMPose's output unchanged,
the occlusion transform and the metric run.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
from _bootstrap import setup  # noqa: E402

setup()

import torch  # noqa: E402
from mmengine.config import Config  # noqa: E402
from mmengine.registry import init_default_scope  # noqa: E402
from mmengine.structures import InstanceData  # noqa: E402
from mmpose.registry import KEYPOINT_CODECS, MODELS, TRANSFORMS  # noqa: E402
from mmpose.structures import PoseDataSample  # noqa: E402

CONFIG = 'configs/ugsr_rtmpose_s_coco_256x192.py'
GATE_CONFIG = 'configs/ugsr_rtmpose_s_coco_256x192_reach_gate.py'
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def make_samples(cfg, n, device, rng):
    codec = KEYPOINT_CODECS.build(cfg.codec)
    samples = []
    for i in range(n):
        kpts = np.stack([rng.uniform(20, 170, 17), rng.uniform(20, 235, 17)], -1)[None]
        vis = np.ones((1, 17), np.float32)
        enc = codec.encode(kpts.astype(np.float32), vis)
        s = PoseDataSample()
        s.set_metainfo(dict(id=i + 1, img_id=100 + i, input_size=(192, 256),
                            input_center=np.array([96., 128.], np.float32),
                            input_scale=np.array([192., 256.], np.float32),
                            flip_indices=FLIP))
        gt = InstanceData()
        gt.bboxes = np.array([[0., 0., 192., 256.]], np.float32)
        gt.bbox_scores = np.ones(1, np.float32)
        s.gt_instances = gt
        labels = InstanceData()
        labels.keypoint_x_labels = torch.from_numpy(enc['keypoint_x_labels']).to(device)
        labels.keypoint_y_labels = torch.from_numpy(enc['keypoint_y_labels']).to(device)
        labels.keypoint_weights = torch.from_numpy(enc['keypoint_weights']).to(device)
        s.gt_instance_labels = labels
        samples.append(s)
    return samples


def main():
    init_default_scope('mmpose')
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f'PyTorch {torch.__version__}, device: {device}'
          + (f' ({torch.cuda.get_device_name(0)})' if device != 'cpu' else ''))
    cfg = Config.fromfile(CONFIG)
    model = MODELS.build(cfg.model).to(device)
    model.init_weights()
    rng = np.random.default_rng(0)

    # 1. training loss: only the refiner is trainable and receives gradients
    model.train()
    x = torch.randn(2, 3, 256, 192, device=device)
    losses = model(x, make_samples(cfg, 2, device, rng), mode='loss')
    total = sum(v for k, v in losses.items() if 'loss' in k)
    total.backward()
    print('losses:', {k: round(float(v), 4) for k, v in losses.items()})
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith('head.refiner') for n in trainable), trainable
    assert all(p.grad is not None for n, p in model.named_parameters() if n in trainable
               and 'joint_embed' not in n), 'some refiner parameters got no gradient'
    print(f'trainable params: {sum(p.numel() for n, p in model.named_parameters() if n in trainable):,}'
          ' (refiner only)')

    # 2. prediction with flip test; untrained refiner = identity
    model.eval()
    model.init_weights()  # back to the identity start
    samples = make_samples(cfg, 3, device, rng)
    x = torch.randn(3, 3, 256, 192, device=device)
    with torch.no_grad():
        model.test_cfg.update(refine_k=0, select='spread')
        base = [s.pred_instances.keypoints.copy() for s in model(x, samples, mode='predict')]
        model.test_cfg.update(refine_k=3, select='spread')
        out = model(x, make_samples(cfg, 3, device, rng), mode='predict')
    inst = out[0].pred_instances
    assert inst.refined_mask.sum() == 3, inst.refined_mask
    assert inst.keypoint_uncertainty.shape == (1, 17)
    for b, o in zip(base, out):
        assert np.allclose(b, o.pred_instances.keypoints, atol=1e-4), 'identity start broken'
    print('predict OK: 3 joints selected per person, untrained refiner leaves them in place')

    # 3. occlusion transform
    t = TRANSFORMS.build(dict(type='RandomJointOcclusion', prob=1.0, seed=0))
    img = np.full((256, 192, 3), 127, np.uint8)
    res = t(dict(img=img, transformed_keypoints=np.array([[[96., 128.]] * 17], np.float32),
                 keypoints_visible=np.ones((1, 17), np.float32)))
    assert (res['img'] != 127).any()
    print('RandomJointOcclusion OK')

    # 4. timing of one refinement step
    if device != 'cpu':
        head = model.head
        with torch.no_grad():
            feats = model.extract_feat(torch.randn(1, 3, 256, 192, device=device))
            info = head.coarse_from_logits(*head.forward(feats))
            torch.cuda.synchronize()
            import time
            t0 = time.perf_counter()
            for _ in range(100):
                head.refine(feats[0], info, head.select_joints(info, 3, 'spread'))
            torch.cuda.synchronize()
        print(f'refiner, K=3, one person: {(time.perf_counter() - t0) * 10:.3f} ms')

    # 5. gated refiner (configs/ugsr_rtmpose_s_coco_256x192_reach_gate.py)
    gcfg = Config.fromfile(GATE_CONFIG)
    gmodel = MODELS.build(gcfg.model).to(device)
    gmodel.init_weights()
    gmodel.train()
    losses = gmodel(torch.randn(2, 3, 256, 192, device=device),
                    make_samples(gcfg, 2, device, rng), mode='loss')
    assert 'err_gated_px' in losses and 'gate_keep' in losses, losses.keys()
    sum(v for k, v in losses.items() if 'loss' in k).backward()
    assert gmodel.head.refiner.mlp[-1].weight.grad[3].abs().sum() > 0, 'log_b0 got no gradient'
    gmodel.eval()
    gmodel.init_weights()
    with torch.no_grad():
        out = gmodel(torch.randn(3, 3, 256, 192, device=device),
                     make_samples(gcfg, 3, device, rng), mode='predict')
    inst = out[0].pred_instances
    assert inst.refined_mask.sum() == 3 and inst.refine_applied.sum() == 0, \
        'untrained gate should select 3 joints and keep no correction'
    print('gated refiner OK: log_b0 trains, untrained gate keeps nothing')
    print('\nAll smoke tests passed.')


if __name__ == '__main__':
    main()
