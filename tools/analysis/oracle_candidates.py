"""Feasibility check: are RTMPose's alternative positions worth choosing between?

For the K most uncertain joints of each val person (same selection as UGSR), build
candidates from what RTMPose already outputs:
  * peaks: combinations of the top-2 local maxima of the 1-D SimCC x and y distributions
           (4 positions, the first is RTMPose's own argmax prediction)
  * swap:  the position RTMPose predicts for the left/right partner joint
An oracle picks the candidate closest to the ground truth. Its gain is an upper bound on
what a learned candidate picker could achieve.

Usage: python oracle_candidates.py [k] [max_batches]
"""
import os
import sys

import numpy as np

from pathlib import Path  # noqa: E402
ROOT = str(Path(__file__).resolve().parents[2])
sys.path[:0] = [str(Path(ROOT) / 'mmpose'), ROOT]
os.chdir(ROOT)
import ugsr_pose  # noqa: E402,F401
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from mmengine.config import Config  # noqa: E402
from mmengine.runner import Runner  # noqa: E402
from mmpose.apis import init_model  # noqa: E402
from mmpose.models.utils.tta import flip_vectors  # noqa: E402

from ugsr_pose.evaluation.functional import COCO_SIGMAS  # noqa: E402

CFG = 'configs/ugsr_rtmpose_s_coco_256x192.py'
CKPT = 'checkpoints/rtmpose-s_coco_256x192.pth'
# COCO left/right partners
FLIP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])


def top_peaks(prob, n=2, suppress=8):
    """Indices of the n highest local maxima per row; prob [R, L]. Non-max suppression
    removes bins within +-suppress of a chosen peak (8 bins = 4 input pixels)."""
    p = prob.clone()
    L = p.shape[-1]
    ar = torch.arange(L, device=p.device)
    out = []
    for _ in range(n):
        idx = p.argmax(-1)
        out.append(idx)
        p = p.masked_fill((ar[None] - idx[:, None]).abs() <= suppress, -1.0)
    return torch.stack(out, -1)  # [R, n]


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    max_batches = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
    cfg = Config.fromfile(CFG)
    model = init_model(cfg, CKPT, device='cuda:0').eval()
    head = model.head
    split, beta = float(head.simcc_split_ratio), head.beta
    loader = Runner.build_dataloader(cfg.test_dataloader)
    var = (2 * COCO_SIGMAS) ** 2

    rng = np.random.default_rng(0)
    rows = []  # per selected labelled joint: coarse err, oracle errs..., ks values, v
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            data = model.data_preprocessor(batch, False)
            x, samples = data['inputs'], data['data_samples']
            px, py = head.forward(model.extract_feat(x))
            fx, fy = flip_vectors(*head.forward(model.extract_feat(x.flip(-1))),
                                  flip_indices=samples[0].metainfo['flip_indices'])
            px, py = (px + fx) * 0.5, (py + fy) * 0.5
            info = head.coarse_from_logits(px, py)
            sel = head.select_joints(info, k, 'spread')  # [B, k]
            B, K, Lx = px.shape
            qx = F.softmax(px.float() * beta, -1).reshape(B * K, -1)
            qy = F.softmax(py.float() * beta, -1).reshape(B * K, -1)
            pkx = (top_peaks(qx).float() / split).reshape(B, K, 2).cpu().numpy()
            pky = (top_peaks(qy).float() / split).reshape(B, K, 2).cpu().numpy()
            coarse = info['coarse'].cpu().numpy()
            sel = sel.cpu().numpy()
            for b, ds in enumerate(samples):
                raw = ds.get('raw_ann_info', None)
                if isinstance(raw, list):
                    raw = raw[0] if raw else None
                if raw is None:
                    continue
                m = ds.metainfo
                size, scl, ctr = (np.asarray(m['input_size'], float),
                                  np.asarray(m['input_scale'], float),
                                  np.asarray(m['input_center'], float))
                to_img = lambda p: p / size * scl + ctr - 0.5 * scl  # noqa: E731
                gt = np.asarray(raw['keypoints'], float).reshape(-1, 3)
                area = float(raw.get('area', raw['bbox'][2] * raw['bbox'][3]))
                norm = np.sqrt(max(area, 1.0)) / 100.0
                for j in sel[b]:
                    if gt[j, 2] <= 0:
                        continue
                    peaks = np.array([[pkx[b, j, a], pky[b, j, c]]
                                      for a in range(2) for c in range(2)])
                    swap = coarse[b, FLIP[j]][None]
                    real = np.concatenate([peaks, swap])  # [5, 2]; 0 = argmax
                    # control: same offsets from the argmax, random directions
                    off = real[1:] - real[0]
                    ang = rng.uniform(0, 2 * np.pi, len(off))
                    rad = np.linalg.norm(off, axis=1)
                    ctrl = np.concatenate([real[:1], real[0] + np.stack(
                        [rad * np.cos(ang), rad * np.sin(ang)], 1)])
                    out = []
                    for c in (real, ctrl):
                        d = np.linalg.norm(to_img(c) - gt[j, :2], axis=1)
                        ks = np.exp(-d ** 2 / var[j] / (area + np.spacing(1)) / 2)
                        out.append(np.concatenate([d / norm, ks]))
                    rows.append(np.concatenate(out + [[gt[j, 2]]]))

    r = np.array(rows)
    e, ks, ec, ksc, v = r[:, :5], r[:, 5:10], r[:, 10:15], r[:, 15:20], r[:, 20]
    sets = {'RTMPose (argmax)': [0], 'oracle: 4 peaks': [0, 1, 2, 3],
            'oracle: argmax + swap': [0, 4], 'oracle: 4 peaks + swap': [0, 1, 2, 3, 4]}
    print(f'selected labelled joints: {len(r)}  (k={k}, spread selection)')
    print(f'{"candidates":28s} {"KS all":>7s} {"KS occl":>8s} {"KS vis":>7s}  '
          f'{"err<10% (of gross>=20%)":>24s}')
    gross = e[:, 0] >= 20
    for name, idx in sets.items():
        best = ks[:, idx].max(1)
        fixed = (e[gross][:, idx].min(1) < 10).mean() * 100
        print(f'{name:28s} {best.mean():7.4f} {best[v == 1].mean():8.4f} '
              f'{best[v == 2].mean():7.4f}  {fixed:23.1f}%')
        if len(idx) > 1:
            bc = ksc[:, idx].max(1)
            fc = (ec[gross][:, idx].min(1) < 10).mean() * 100
            print(f'{"   random-direction control":28s} {bc.mean():7.4f} {bc[v == 1].mean():8.4f} '
                  f'{bc[v == 2].mean():7.4f}  {fc:23.1f}%')
    print(f'gross errors (>=20% of person size): {gross.sum()} of {len(r)} selected joints')
    w = ks[:, [0, 1, 2, 3, 4]].argmax(1)
    print('oracle choice (4 peaks + swap): ' + ', '.join(
        f'{n}={np.mean(w == i) * 100:.1f}%' for i, n in
        enumerate(['argmax', 'x2', 'y2', 'x2y2', 'swap'])))
    # how often is the swap candidate far from the argmax at all (otherwise trivial)
    print(f'swap candidate within 5% of argmax: {np.mean(np.abs(e[:, 4] - e[:, 0]) < 1e-9) * 100:.1f}%'
          ' (exact ties)')


if __name__ == '__main__':
    main()
