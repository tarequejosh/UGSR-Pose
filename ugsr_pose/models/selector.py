"""Learned "refinability" selector: which joints will a refiner actually improve?

Uncertainty finds wrong joints, but many of them cannot be fixed (out of frame, fully
hidden). This tiny MLP scores each joint by the expected gain of refining it, from signals
available after the RTMPose pass (no extra image computation), so it can sit inside the
deployed graph between RTMPose and the refiner. Features per joint:
    log spread (input px), RTMPose score, log person height (image px),
    distance to the left/right partner joint / crop height, partner score, joint one-hot.
Trained with ``tools/analysis/train_selector.py`` on refiner outputs from train2017 people.
"""
import torch
import torch.nn as nn
from torch import Tensor

PARTNER = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


class RefinabilitySelector(nn.Module):

    def __init__(self, num_joints: int = 17, hidden: int = 64, input_h: float = 256.0):
        super().__init__()
        self.num_joints = num_joints
        self.input_h = float(input_h)
        self.register_buffer('partner', torch.tensor(PARTNER[:num_joints]), persistent=False)
        self.register_buffer('eye', torch.eye(num_joints), persistent=False)
        self.register_buffer('mu', torch.zeros(5))
        self.register_buffer('sd', torch.ones(5))
        self.mlp = nn.Sequential(nn.Linear(5 + num_joints, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def features(self, coarse: Tensor, score: Tensor, spread: Tensor, scale: Tensor) -> Tensor:
        """coarse [B,J,2] input px, score/spread [B,J] (spread in input px), scale [B,2]."""
        B, J = score.shape
        pd = torch.linalg.norm(coarse - coarse[:, self.partner], dim=-1) / self.input_h
        f = torch.stack([torch.log(spread + 1e-3), score,
                         torch.log(scale[:, 1:2]).expand(B, J), pd, score[:, self.partner]], -1)
        f = (f - self.mu) / self.sd
        return torch.cat([f, self.eye.expand(B, J, J)], -1)

    def forward(self, coarse, score, spread, scale) -> Tensor:
        return self.mlp(self.features(coarse, score, spread, scale)).squeeze(-1)  # [B,J]
