"""End-to-end deployable pipeline (one graph, static shapes): frame + person boxes ->
17 keypoints per person, with uncertainty-guided selective refinement.

    frame [1,3,H,W] (RGB, 0-255) + boxes (center, scale) [P,2]
      1. crop each person (256x192)                          crop_affine / GridSample
      2. RTMPose-s (backbone + SimCC head), no flip           -> coarse joints, spread, score
      3. select K joints per person                           TopK
      4. crop the person at hr_factor x the input size and cut a PxP patch around each
         selected joint from it (as in training)                  GridSample x2
      5. PatchRefiner on the P*K patches                      -> delta, log_b, log_b0
      6. gate: keep the correction only if log_b < log_b0     Where / Scatter
The selection rule is 'learned' (``RefinabilitySelector``, a tiny MLP on the RTMPose
signals, trained on train2017), 'spread' (largest SimCC spread) or 'confidence'. K = 0 gives
plain RTMPose-s. Exports to ONNX (opset >= 16 for GridSample).
"""
import torch
import torch.nn as nn
from torch import Tensor

from .zoom import crop_affine


class SelectiveRefinePipeline(nn.Module):

    def __init__(self, pose_model: nn.Module, k: int = 3, select: str = 'spread',
                 gate: bool = True, selector: nn.Module = None, details: bool = False):
        super().__init__()
        self.details = details  # also return coarse joints, selection, gate (for the live demo)
        assert select != 'learned' or selector is not None, "select='learned' needs a selector"
        self.selector = selector
        self.model = pose_model
        self.head = pose_model.head
        self.refiner = self.head.refiner
        self.k, self.select, self.gate = int(k), select, gate
        self.W, self.H = (int(v) for v in self.head.input_size)
        self.register_buffer('mean', torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1))

    def forward(self, frame: Tensor, center: Tensor, scale: Tensor):
        P = center.shape[0]
        crops = crop_affine(frame, center, scale, (self.H, self.W))
        px, py = self.head.forward(self.model.extract_feat((crops - self.mean) / self.std))
        info = self.head.coarse_from_logits(px, py)
        coarse, score, spread = info['coarse'], info['score'], info['spread']   # input px
        size = coarse.new_tensor([self.W, self.H])
        to_img = scale[:, None] / size                                           # [P,1,2]
        kp_img = coarse * to_img + center[:, None] - 0.5 * scale[:, None]
        spread_img = spread * to_img[..., 0]                                       # image px
        if self.k <= 0:
            if self.details:
                z = torch.zeros_like(score[:, :1])
                return kp_img, score, spread_img, kp_img, z.long(), z, z
            return kp_img, score, spread
        if self.select == 'learned':
            key = self.selector(coarse, score, spread, scale)
        elif self.select == 'spread':
            key = spread
        else:
            key = -score
        sel = key.topk(self.k, dim=1).indices                                    # [P,K]
        ref = self.refiner
        centre = torch.gather(coarse, 1, sel.unsqueeze(-1).expand(-1, -1, 2))   # input px
        ctx = ref._context(coarse, info['signals'], sel, centre)
        # Same two-step sampling as in training (TopdownAffineHR + PatchRefiner.crop_patches):
        # the person crop at hr_factor x the input size, then patches from it. Cutting the
        # patches straight from the frame (one resampling) changes the image statistics
        # enough to lose most of the refiner's gain.
        f = ref.hr_factor
        img_hr = crop_affine(frame, center, scale, (int(round(self.H * f)), int(round(self.W * f))))
        patches = ref.crop_patches(img_hr, centre)
        delta, log_b, log_b0 = ref.forward_patches(patches, ctx)                 # input px
        if self.gate:
            delta = delta * (log_b < log_b0).unsqueeze(-1).to(delta.dtype)
        d_img = delta * to_img                                                   # [P,K,2]
        upd = torch.gather(kp_img, 1, sel.unsqueeze(-1).expand(-1, -1, 2)) + d_img
        coarse_img = kp_img
        kp_img = kp_img.scatter(1, sel.unsqueeze(-1).expand(-1, -1, 2), upd)
        if self.details:
            keep = (log_b < log_b0).to(score.dtype) if self.gate else torch.ones_like(log_b)
            b_img = log_b.exp() * to_img[..., 0]          # refined-position Laplace scale, image px
            return kp_img, score, spread_img, coarse_img, sel, keep, b_img
        return kp_img, score, spread
