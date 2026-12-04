"""Lightweight per-joint refinement module (Step 2 of the research plan).

For each *selected* joint, the refiner looks again at two things:

1. Local image evidence: a small P x P grid of features sampled around the coarse joint
   position from a stride-8 feature map (much finer than the stride-32 map RTMPose uses).
2. Skeleton context: where the joint's skeleton neighbours are (e.g. the elbow for a wrist)
   and how uncertain they are.

It predicts a correction ``delta`` (pixels, input-crop space) and a Laplace scale ``log_b``
for the refined position. With ``predict_coarse_unc=True`` it also predicts ``log_b0``, the
Laplace scale of the *uncorrected* (RTMPose) position, on the same scale as ``log_b``, so
the head can keep a correction only where the refiner expects it to help (gating).
Only the selected joints are processed, so the cost grows with the budget K, not with the
number of joints.

This file is plain PyTorch (no MMPose imports) so it can be unit-tested on its own.
"""
import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# COCO-17 skeleton (0-indexed), the same links MMPose draws.
COCO_SKELETON: List[Tuple[int, int]] = [
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
    (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4),
    (3, 5), (4, 6),
]

# Number of signal channels the head passes per joint: log1p(spread), entropy, peak prob.
NUM_SIGNALS = 3


def build_neighbor_table(num_joints: int,
                         links: Sequence[Tuple[int, int]]) -> Tuple[Tensor, Tensor]:
    """Return (index, mask) tensors of shape [K, M] listing each joint's skeleton neighbours.

    M is the largest number of neighbours any joint has; shorter rows are padded with the
    joint's own index and mask 0.
    """
    neighbours = [[] for _ in range(num_joints)]
    for a, b in links:
        if b not in neighbours[a]:
            neighbours[a].append(b)
        if a not in neighbours[b]:
            neighbours[b].append(a)
    max_deg = max(1, max(len(n) for n in neighbours))
    index = torch.zeros(num_joints, max_deg, dtype=torch.long)
    mask = torch.zeros(num_joints, max_deg, dtype=torch.float32)
    for j, nb in enumerate(neighbours):
        for slot in range(max_deg):
            if slot < len(nb):
                index[j, slot] = nb[slot]
                mask[j, slot] = 1.0
            else:
                index[j, slot] = j
    return index, mask


class JointRefiner(nn.Module):
    """Refine the positions of a selected subset of joints.

    Args:
        num_joints: Number of keypoints K.
        input_size: Model input size (W, H) in pixels, e.g. (192, 256).
        in_channels: Channels of the fine feature map (stride 8).
        hidden_dims: Width of the MLP.
        patch_size: P, the sampling grid is P x P around each joint.
        patch_spacing: Distance in input pixels between grid points (8 = one stride-8 cell).
        max_offset: Largest correction in input pixels (the output is tanh-bounded).
        skeleton: Skeleton links used for neighbour context.
        predict_coarse_unc: Also output ``log_b0``, the predicted error scale of the coarse
            position (needed for gating). Off by default, so older checkpoints still load.
    """

    def __init__(self,
                 num_joints: int = 17,
                 input_size: Tuple[int, int] = (192, 256),
                 in_channels: int = 128,
                 hidden_dims: int = 256,
                 patch_size: int = 5,
                 patch_spacing: float = 8.0,
                 max_offset: float = 24.0,
                 skeleton: Sequence[Tuple[int, int]] = COCO_SKELETON,
                 predict_coarse_unc: bool = False):
        super().__init__()
        self.num_joints = num_joints
        self.predict_coarse_unc = predict_coarse_unc
        self.input_w, self.input_h = float(input_size[0]), float(input_size[1])
        self.patch_size = patch_size
        self.max_offset = max_offset

        self.local_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True))
        self.local_fc = nn.Linear(64 * patch_size * patch_size, hidden_dims)
        self.joint_embed = nn.Embedding(num_joints, 32)

        nb_index, nb_mask = build_neighbor_table(num_joints, skeleton)
        self.register_buffer('nb_index', nb_index, persistent=False)
        self.register_buffer('nb_mask', nb_mask, persistent=False)
        num_nb = nb_index.shape[1]

        in_dim = hidden_dims + 32 + num_nb * 4 + NUM_SIGNALS
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dims), nn.GELU(),
            nn.Linear(hidden_dims, hidden_dims), nn.GELU(),
            nn.Linear(hidden_dims, 4 if predict_coarse_unc else 3))

        offsets = (torch.arange(patch_size, dtype=torch.float32) - patch_size // 2) * patch_spacing
        grid_y, grid_x = torch.meshgrid(offsets, offsets, indexing='ij')
        self.register_buffer('grid_offsets', torch.stack([grid_x, grid_y], dim=-1),
                             persistent=False)  # [P, P, 2] as (dx, dy)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Start as an identity: zero correction and a 4-pixel Laplace scale.

        With this start, an untrained refiner leaves every joint where RTMPose put it, so
        the published accuracy is unchanged until the refiner has learned something.
        log_b and log_b0 start equal, so a gate (log_b < log_b0) keeps nothing at first.
        """
        last = self.mlp[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            last.bias[2:] = math.log(4.0)

    @staticmethod
    def _gather(t: Tensor, index: Tensor) -> Tensor:
        """Gather along dim 1. ``t`` is [B, K, ...], ``index`` is [B, S]."""
        shape = index.shape + t.shape[2:]
        idx = index.reshape(*index.shape, *([1] * (t.dim() - 2))).expand(shape)
        return torch.gather(t, 1, idx)

    def forward(self, feat: Tensor, coords: Tensor, signals: Tensor,
                select: Tensor) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """
        Args:
            feat: Fine feature map [B, C, h, w] (stride 8 of the input crop).
            coords: Coarse joint positions [B, K, 2] in input pixels (x, y).
            signals: Per-joint signals [B, K, 3] = (log1p spread, entropy, peak prob).
            select: Indices of the joints to refine [B, S].

        Returns:
            delta: Corrections [B, S, 2] in input pixels.
            log_b: Laplace log-scale of the refined position [B, S].
            log_b0: Laplace log-scale of the coarse position [B, S], or None when
                ``predict_coarse_unc`` is off.
        """
        B, K, _ = coords.shape
        S = select.shape[1]
        P = self.patch_size
        coords = coords.detach().float()
        signals = signals.detach().float()

        # 1. Local evidence: bilinear samples on a P x P grid around each selected joint.
        centre = self._gather(coords, select)                         # [B, S, 2]
        pts = centre[:, :, None, None, :] + self.grid_offsets          # [B, S, P, P, 2]
        gx = (pts[..., 0] + 0.5) / self.input_w * 2.0 - 1.0            # align_corners=False
        gy = (pts[..., 1] + 0.5) / self.input_h * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1).reshape(B, S * P, P, 2).to(feat.dtype)
        patches = F.grid_sample(feat, grid, mode='bilinear', padding_mode='zeros',
                                align_corners=False)                    # [B, C, S*P, P]
        C = feat.shape[1]
        patches = patches.reshape(B, C, S, P, P).permute(0, 2, 1, 3, 4).reshape(B * S, C, P, P)
        local = self.local_fc(self.local_conv(patches).flatten(1)).reshape(B, S, -1).float()

        # 2. Skeleton context: neighbour offsets and neighbour uncertainty.
        nb_idx = self.nb_index[select]                                 # [B, S, M]
        nb_mask = self.nb_mask[select]                                 # [B, S, M]
        M = nb_idx.shape[-1]
        flat = nb_idx.reshape(B, S * M)
        nb_xy = torch.gather(coords, 1, flat.unsqueeze(-1).expand(-1, -1, 2)).reshape(B, S, M, 2)
        scale = coords.new_tensor([self.input_w, self.input_h])
        rel = (nb_xy - centre.unsqueeze(2)) / scale                    # [B, S, M, 2]
        nb_unc = torch.gather(signals[..., 0], 1, flat).reshape(B, S, M)
        context = torch.cat([rel * nb_mask.unsqueeze(-1),
                             (nb_unc * nb_mask).unsqueeze(-1),
                             nb_mask.unsqueeze(-1)], dim=-1).flatten(2)  # [B, S, 4M]

        own = self._gather(signals, select)                            # [B, S, 3]
        embed = self.joint_embed(select).float()                       # [B, S, 32]

        out = self.mlp(torch.cat([local, embed, context, own], dim=-1).to(self.mlp[0].weight.dtype))
        delta = torch.tanh(out[..., :2].float()) * self.max_offset
        log_b = out[..., 2].float().clamp(-3.0, 6.0)
        log_b0 = out[..., 3].float().clamp(-3.0, 6.0) if self.predict_coarse_unc else None
        return delta, log_b, log_b0
