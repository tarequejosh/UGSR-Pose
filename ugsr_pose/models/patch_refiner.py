"""High-resolution patch refiner: spend extra pixels only where they are needed.

For each SELECTED joint, a P x P patch is cut from a ``hr_factor``-times higher-resolution
copy of the person crop, centred on RTMPose's coarse prediction. The patch goes through
the first two stages of RTMPose-s's own backbone (stem + stage 1, initialised from the
published weights, fine-tuned), is modulated by the joint's identity, its uncertainty
signals and its skeleton neighbours (FiLM), and a one-channel heatmap with soft-argmax
gives the refined position. Two Laplace scales are predicted as well: one for the refined
position (log_b) and one for the coarse position (log_b0), so a gate can keep the
correction only where it is expected to help (log_b < log_b0).

Cost per refined joint: stem + stage 1 on a 64x64 patch = 0.018 GFLOPs (RTMPose-s itself:
0.68 GFLOPs per person), so K = 3 joints add about 8%. The base model is untouched.

Interface (same as ``JointRefiner``): forward(img_hr, coords, signals, select) ->
(delta [B,S,2] input px, log_b [B,S], log_b0 [B,S]).
"""
import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .refiner import COCO_SKELETON, NUM_SIGNALS, JointRefiner, build_neighbor_table


def _cspnext_early(deepen_factor: float, widen_factor: float) -> nn.Module:
    from mmpose.models.backbones import CSPNeXt
    bb = CSPNeXt(arch='P5', expand_ratio=0.5, deepen_factor=deepen_factor,
                 widen_factor=widen_factor, out_indices=(1,), channel_attention=True,
                 norm_cfg=dict(type='BN'), act_cfg=dict(type='SiLU'))
    return nn.Sequential(bb.stem, bb.stage1)


class PatchRefiner(nn.Module):
    """
    Args:
        num_joints: K.
        input_size: model input (W, H).
        hr_factor: resolution of the patches relative to the model input.
        patch_size: P (pixels of the high-res crop); the window covers P / hr_factor input px.
        deepen_factor / widen_factor: CSPNeXt size of the encoder (RTMPose-s: 0.33 / 0.5).
        encoder_ckpt: checkpoint to initialise the encoder from ('backbone.stem.*',
            'backbone.stage1.*'); usually the published RTMPose-s weights.
        hidden: width of the FiLM / uncertainty MLPs.
    """

    predict_coarse_unc = True

    def __init__(self,
                 num_joints: int = 17,
                 input_size: Tuple[int, int] = (192, 256),
                 hr_factor: float = 2.0,
                 patch_size: int = 64,
                 deepen_factor: float = 0.33,
                 widen_factor: float = 0.5,
                 encoder_ckpt: Optional[str] = None,
                 hidden: int = 128,
                 skeleton: Sequence[Tuple[int, int]] = COCO_SKELETON):
        super().__init__()
        self.num_joints = num_joints
        self.input_w, self.input_h = float(input_size[0]), float(input_size[1])
        self.hr_factor = float(hr_factor)
        self.patch_size = int(patch_size)
        self.encoder_ckpt = encoder_ckpt
        self.encoder = _cspnext_early(deepen_factor, widen_factor)
        with torch.no_grad():
            C = self.encoder(torch.zeros(1, 3, 32, 32)).shape[1]
        self.C = C
        self.register_buffer('mean', torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer('std', torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1),
                             persistent=False)

        nb_index, nb_mask = build_neighbor_table(num_joints, skeleton)
        self.register_buffer('nb_index', nb_index, persistent=False)
        self.register_buffer('nb_mask', nb_mask, persistent=False)
        ctx_dim = 32 + nb_index.shape[1] * 4 + NUM_SIGNALS
        self.joint_embed = nn.Embedding(num_joints, 32)
        self.film = nn.Sequential(nn.Linear(ctx_dim, hidden), nn.SiLU(),
                                  nn.Linear(hidden, 2 * C))
        self.body = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1, groups=C, bias=False), nn.BatchNorm2d(C), nn.SiLU(),
            nn.Conv2d(C, C, 1, bias=False), nn.BatchNorm2d(C), nn.SiLU(),
            nn.Conv2d(C, C, 3, padding=2, dilation=2, groups=C, bias=False), nn.BatchNorm2d(C),
            nn.SiLU(),
            nn.Conv2d(C, C, 1, bias=False), nn.BatchNorm2d(C), nn.SiLU())
        self.heat = nn.Conv2d(C, 1, 1)
        self.log_temp = nn.Parameter(torch.zeros(()))
        self.unc = nn.Sequential(nn.Linear(2 * C + ctx_dim + 2, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 2))
        self.reset_parameters()

    # ----------------------------------------------------------------- init
    def reset_parameters(self) -> None:
        """Heads start neutral: zero FiLM, flat heatmap (soft-argmax = patch centre = the
        coarse position) and log_b = log_b0 (a gate keeps nothing at first). The encoder is
        (re)loaded from ``encoder_ckpt`` when given."""
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        nn.init.zeros_(self.heat.weight)
        nn.init.zeros_(self.heat.bias)
        nn.init.zeros_(self.unc[-1].weight)
        nn.init.constant_(self.unc[-1].bias, math.log(4.0))
        if self.encoder_ckpt:
            self.load_encoder(self.encoder_ckpt)

    def load_encoder(self, path: str) -> None:
        sd = torch.load(path, map_location='cpu', weights_only=False)
        sd = sd.get('state_dict', sd)
        new = {}
        for k, v in sd.items():
            for src, dst in (('backbone.stem.', '0.'), ('backbone.stage1.', '1.')):
                if k.startswith(src):
                    new[dst + k[len(src):]] = v
        missing, unexpected = self.encoder.load_state_dict(new, strict=False)
        assert not missing, f'encoder weights missing in {path}: {missing[:5]}'

    # ----------------------------------------------------------------- forward
    def _context(self, coords, signals, select, centre):
        B, S = select.shape
        nb_idx, nb_mask = self.nb_index[select], self.nb_mask[select]
        M = nb_idx.shape[-1]
        flat = nb_idx.reshape(B, S * M)
        nb_xy = torch.gather(coords, 1, flat.unsqueeze(-1).expand(-1, -1, 2)).reshape(B, S, M, 2)
        rel = (nb_xy - centre.unsqueeze(2)) / coords.new_tensor([self.input_w, self.input_h])
        nb_unc = torch.gather(signals[..., 0], 1, flat).reshape(B, S, M)
        ctx = torch.cat([rel * nb_mask.unsqueeze(-1), (nb_unc * nb_mask).unsqueeze(-1),
                         nb_mask.unsqueeze(-1)], dim=-1).flatten(2)
        own = JointRefiner._gather(signals, select)
        return torch.cat([self.joint_embed(select).float(), ctx, own], dim=-1)  # [B,S,D]

    def crop_patches(self, img_hr: Tensor, centre: Tensor) -> Tensor:
        """img_hr [B,3,Hh,Wh] (0-255, RGB); centre [B,S,2] input px -> [B*S,3,P,P]."""
        B, _, Hh, Wh = img_hr.shape
        S = centre.shape[1]
        P, f = self.patch_size, self.hr_factor
        # patch pixel u -> hr x = f*cx + (u - P/2)  (MMPose convention, see zoom.crop_affine)
        u = torch.arange(P, device=img_hr.device, dtype=torch.float32) - P / 2
        cx = centre[..., 0:1] * f
        cy = centre[..., 1:2] * f
        xs = (cx + u) * (2.0 / Wh) + (1.0 / Wh) - 1.0                   # [B,S,P]
        ys = (cy + u) * (2.0 / Hh) + (1.0 / Hh) - 1.0
        grid = torch.stack(torch.broadcast_tensors(xs[:, :, None, :], ys[:, :, :, None]), -1)
        grid = grid.reshape(B, S * P, P, 2).to(img_hr.dtype)
        p = F.grid_sample(img_hr, grid, mode='bilinear', padding_mode='zeros',
                          align_corners=False)                            # [B,3,S*P,P]
        return p.reshape(B, 3, S, P, P).permute(0, 2, 1, 3, 4).reshape(B * S, 3, P, P)

    def forward(self, img_hr: Tensor, coords: Tensor, signals: Tensor,
                select: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        B, S = select.shape
        coords = coords.detach().float()
        signals = signals.detach().float()
        centre = JointRefiner._gather(coords, select)                    # [B,S,2]
        ctx = self._context(coords, signals, select, centre)             # [B,S,D]

        patches = self.crop_patches(img_hr.float(), centre)
        return self.forward_patches(patches, ctx)

    def forward_patches(self, patches: Tensor, ctx: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """patches [B*S,3,P,P] RGB 0-255 (already cut, e.g. straight from the camera frame);
        ctx [B,S,D] from :meth:`_context`."""
        B, S = ctx.shape[:2]
        x = self.encoder((patches - self.mean) / self.std)               # [N,C,h,w]
        gamma, beta = self.film(ctx.reshape(B * S, -1)).chunk(2, dim=-1)
        x = x * (1 + gamma[..., None, None]) + beta[..., None, None]
        x = x + self.body(x)
        logit = self.heat(x).float()                                      # [N,1,h,w]
        N, _, h, w = logit.shape
        prob = F.softmax(logit.flatten(1) * torch.exp(self.log_temp), dim=1).view(N, h, w)
        stride = self.patch_size / w
        gx = (torch.arange(w, device=x.device, dtype=torch.float32) + 0.5) * stride - 0.5
        gy = (torch.arange(h, device=x.device, dtype=torch.float32) + 0.5) * stride - 0.5
        px = (prob.sum(1) * gx).sum(-1)                                   # patch px
        py = (prob.sum(2) * gy).sum(-1)
        delta = torch.stack([px, py], -1).view(B, S, 2) - self.patch_size / 2
        delta = delta / self.hr_factor                                    # -> input px

        pooled = torch.cat([(x.float() * prob[:, None]).sum((2, 3)), x.float().mean((2, 3))], 1)
        ent = -(prob.flatten(1) * torch.log(prob.flatten(1) + 1e-9)).sum(1) / math.log(h * w)
        peak = prob.flatten(1).amax(1)
        u = self.unc(torch.cat([pooled, ctx.reshape(N, -1), ent[:, None], peak[:, None]], 1))
        u = u.float().clamp(-3.0, 6.0).view(B, S, 2)
        return delta, u[..., 0], u[..., 1]
