"""Uncertainty-guided zoomed second look: the deployable (pure PyTorch, static-shape) form.

For P people in one frame and a budget of K joints per person:

    1. crop each person (256x192) from the frame and run RTMPose-s       -> 17 joints, spread
    2. select the K joints with the largest spread (or another rule)
    3. crop a box `zoom` x the person box around each selected joint     -> P*K crops
       and run the same RTMPose-s on them; read off the selected joint
    4. gate: keep the zoomed answer only where its spread is smaller than the coarse one

All crops are made with ``affine_grid`` + ``grid_sample`` on the full frame, so the whole
pipeline is one graph with fixed shapes (P, K fixed) that exports to ONNX / TensorRT
(TopK, Gather, GridSample are standard operators). Cost: (1 + K) RTMPose-s passes per
person instead of 1.
"""
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def crop_affine(img: Tensor, center: Tensor, scale: Tensor, out_hw: Tuple[int, int]) -> Tensor:
    """Crop boxes (center, scale = box w/h in pixels) of one frame to ``out_hw``.

    img: [1, C, H, W]; center, scale: [N, 2] (x, y) in pixels. Returns [N, C, h, w].
    Same mapping as MMPose's TopdownAffine (cv2.warpAffine) with rotation 0: output pixel
    u maps to image x = cx + (u - w/2) * scale_x / w. Pixels outside the frame are 0 (black,
    as cv2's border), so crop the raw 0-255 image and normalise afterwards.
    """
    _, C, H, W = img.shape
    h, w = out_hw
    N = center.shape[0]
    # output pixel u -> image x = cx + (u - w/2) * scale_x / w  (cv2 / MMPose convention),
    # then grid_sample's normalised coordinate (align_corners=False): x_n = (2x + 1) / W - 1.
    # The grid is built explicitly (no affine_grid) so that it exports to any ONNX opset.
    u = torch.arange(w, device=img.device, dtype=img.dtype) - w / 2
    v = torch.arange(h, device=img.device, dtype=img.dtype) - h / 2
    xs = center[:, 0:1] + u[None] * (scale[:, 0:1] / w)                 # [N, w]
    ys = center[:, 1:2] + v[None] * (scale[:, 1:2] / h)                 # [N, h]
    xs = (2 * xs + 1) / W - 1
    ys = (2 * ys + 1) / H - 1
    grid = torch.stack([xs[:, None, :].expand(N, h, w), ys[:, :, None].expand(N, h, w)], -1)
    return F.grid_sample(img.expand(N, -1, -1, -1), grid, mode='bilinear',
                         padding_mode='zeros', align_corners=False)


class ZoomedSecondLook(nn.Module):
    """Wraps a TopdownPoseEstimator whose head is an RTMCCHead/UGSRHead."""

    def __init__(self, pose_model: nn.Module, k: int = 3, zoom: float = 0.6,
                 select: str = 'spread', gate: bool = True):
        super().__init__()
        self.model = pose_model
        self.head = pose_model.head
        self.k, self.zoom, self.select, self.gate = int(k), float(zoom), select, gate
        self.W, self.H = (int(v) for v in self.head.input_size)
        self.register_buffer('mean', torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1))

    def _run(self, crops: Tensor):
        crops = (crops - self.mean) / self.std
        px, py = self.head.forward(self.model.extract_feat(crops))
        info = self.head.coarse_from_logits(px, py)
        return info['coarse'], info['score'], info['spread']

    def _to_img(self, kp: Tensor, center: Tensor, scale: Tensor) -> Tensor:
        size = kp.new_tensor([self.W, self.H])
        return kp / size * scale[:, None] + center[:, None] - 0.5 * scale[:, None]

    def forward(self, img: Tensor, center: Tensor, scale: Tensor):
        """img [1,3,H,W] RGB, 0-255 float (not normalised); center/scale [P,2]. Returns keypoints [P,17,2]
        (image px), scores [P,17], spread [P,17] (image px), selected [P,K] indices."""
        P = center.shape[0]
        crops = crop_affine(img, center, scale, (self.H, self.W))
        kp, score, spread = self._run(crops)
        px2img = (scale[:, 0] / self.W)[:, None]
        kp_img = self._to_img(kp, center, scale)
        spread_img = spread * px2img
        if self.k <= 0:
            return kp_img, score, spread_img, None
        if self.select == 'spread':
            key = spread_img
        elif self.select == 'confidence':
            key = -score
        else:
            raise ValueError(self.select)
        sel = key.topk(self.k, dim=1).indices                                  # [P, K]
        J = kp.shape[1]
        c2 = torch.gather(kp_img, 1, sel.unsqueeze(-1).expand(-1, -1, 2)).reshape(-1, 2)
        s2 = (scale * self.zoom).repeat_interleave(self.k, 0)                    # [P*K, 2]
        kz, scz, spz = self._run(crop_affine(img, c2, s2, (self.H, self.W)))   # [P*K, J, ..]
        j = sel.reshape(-1)
        ar = torch.arange(j.numel(), device=j.device)
        kz = self._to_img(kz[ar, j][:, None], c2, s2)[:, 0].reshape(P, self.k, 2)
        scz = scz[ar, j].reshape(P, self.k)
        spz = (spz[ar, j] * s2[:, 0] / self.W).reshape(P, self.k)
        sp_sel = torch.gather(spread_img, 1, sel)
        keep = spz < sp_sel if self.gate else torch.ones_like(spz, dtype=torch.bool)
        kp_new = torch.gather(kp_img, 1, sel.unsqueeze(-1).expand(-1, -1, 2))
        kp_new = torch.where(keep.unsqueeze(-1), kz, kp_new)
        out_kp = kp_img.scatter(1, sel.unsqueeze(-1).expand(-1, -1, 2), kp_new)
        out_sc = score.scatter(1, sel, torch.where(keep, scz, torch.gather(score, 1, sel)))
        out_sp = spread_img.scatter(1, sel, torch.where(keep, spz, sp_sel))
        return out_kp, out_sc, out_sp, sel
