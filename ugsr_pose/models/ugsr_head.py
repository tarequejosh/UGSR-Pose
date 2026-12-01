"""UGSRHead: RTMPose head + per-joint uncertainty + uncertainty-guided selective refinement.

Pipeline for each person crop (this is the method in the research plan):

    Step 1  RTMPose-s predicts all 17 joints (published weights, unchanged).
            Each joint gets an uncertainty: the spread (std, in pixels) of its 1-D SimCC
            distributions. It needs no training and no extra parameters.
    Step 2  The K joints with the highest uncertainty are refined by ``JointRefiner``,
            which looks at fine (stride-8) features around them and at their skeleton
            neighbours. All other joints keep the RTMPose prediction.

Why the spread? In our earlier UA-Pose study (same hardware, same RTMPose models), the
SimCC spread detected wrong joints at least as well as a trained uncertainty head and
20-pass MC-Dropout, at almost zero cost. ``select='confidence'`` (RTMPose's own score)
and ``select='random'`` are kept as baselines for the main experiment.

Test-time options (``model.test_cfg``):
    refine_k (int):  joints refined per person (the computation budget). 0 = plain RTMPose.
    select (str):    'spread' | 'confidence' | 'random' | 'all' | 'none'.
"""
from contextlib import nullcontext
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from mmpose.models.heads.coord_cls_heads.rtmcc_head import RTMCCHead
from mmpose.models.utils.tta import flip_vectors
from mmpose.registry import MODELS
from mmpose.utils.tensor_utils import to_numpy
from mmpose.utils.typing import InstanceList, OptConfigType, OptSampleList

from .refiner import JointRefiner

SELECT_MODES = ('spread', 'confidence', 'random', 'all', 'none')


def simcc_signals(logits_x: Tensor, logits_y: Tensor, beta: float,
                  split_ratio: float) -> Tuple[Tensor, Tensor, Tensor]:
    """Spread (std in input pixels), normalised entropy and peak probability per joint.

    The softmax uses the same temperature (beta) as RTMPose's training loss, so the
    signals read the distribution the model was trained to output.
    """
    px = F.softmax(logits_x.float() * beta, dim=-1)
    py = F.softmax(logits_y.float() * beta, dim=-1)
    gx = torch.arange(px.size(-1), device=px.device, dtype=px.dtype) / split_ratio
    gy = torch.arange(py.size(-1), device=py.device, dtype=py.dtype) / split_ratio
    mx = (px * gx).sum(-1, keepdim=True)
    my = (py * gy).sum(-1, keepdim=True)
    var = (px * (gx - mx) ** 2).sum(-1) + (py * (gy - my) ** 2).sum(-1)
    spread = torch.sqrt(var + 1e-8)
    ent = 0.5 * (-(px * torch.log(px + 1e-12)).sum(-1) / np.log(px.size(-1))
                 - (py * torch.log(py + 1e-12)).sum(-1) / np.log(py.size(-1)))
    peak = torch.minimum(px.amax(-1), py.amax(-1))
    return spread, ent, peak


@MODELS.register_module()
class UGSRHead(RTMCCHead):
    """RTMCCHead with uncertainty-guided selective refinement.

    Args:
        refiner_cfg: Keyword arguments for :class:`JointRefiner`.
        freeze_base: Keep the RTMPose head frozen and train only the refiner. Together with
            a frozen backbone this keeps the published RTMPose-s accuracy for k=0.
        refine_k: Default budget K at test time.
        select: Default selection rule at test time.
        train_select: Joints used to train the refiner: 'all' (every labelled joint) or
            'spread' (only the ``refine_k`` most uncertain ones).
        loss_refine_weight / loss_unc_weight: Weights of the L1 position loss and of the
            Laplace NLL that trains the refined-uncertainty output.
        All other arguments are passed to :class:`RTMCCHead`.
    """

    def __init__(self,
                 *args,
                 refiner_cfg: Optional[dict] = None,
                 freeze_base: bool = True,
                 refine_k: int = 3,
                 select: str = 'spread',
                 train_select: str = 'all',
                 loss_refine_weight: float = 1.0,
                 loss_unc_weight: float = 0.1,
                 **kwargs):
        super().__init__(*args, **kwargs)
        assert select in SELECT_MODES, f'select must be one of {SELECT_MODES}'
        assert train_select in ('all', 'spread')
        self.refiner = JointRefiner(num_joints=self.out_channels,
                                    input_size=tuple(self.input_size),
                                    **(refiner_cfg or {}))
        self.freeze_base = freeze_base
        self.default_k = int(refine_k)
        self.default_select = select
        self.train_select = train_select
        self.loss_refine_weight = loss_refine_weight
        self.loss_unc_weight = loss_unc_weight
        if freeze_base:
            for name in ('final_layer', 'mlp', 'gau', 'cls_x', 'cls_y'):
                for p in getattr(self, name).parameters():
                    p.requires_grad_(False)

    # ------------------------------------------------------------------ helpers
    def init_weights(self):
        super().init_weights()
        self.refiner.reset_parameters()  # keep the identity start after MMEngine's init

    @property
    def beta(self) -> float:
        return float(getattr(self.loss_module, 'beta', 1.0))

    def coarse_from_logits(self, pred_x: Tensor, pred_y: Tensor) -> dict:
        """Coarse joints (input pixels) and all per-joint signals from SimCC logits."""
        split = float(self.simcc_split_ratio)
        coarse = torch.stack([pred_x.argmax(-1).float() / split,
                              pred_y.argmax(-1).float() / split], dim=-1)  # [B, K, 2]
        spread, ent, peak = simcc_signals(pred_x, pred_y, self.beta, split)
        # RTMPose's own keypoint score: min of the two raw-logit maxima (as the decoder).
        score = torch.minimum(pred_x.float().amax(-1), pred_y.float().amax(-1))
        signals = torch.stack([torch.log1p(spread), ent, peak], dim=-1)  # [B, K, 3]
        return dict(coarse=coarse, spread=spread, score=score, signals=signals)

    def select_joints(self, info: dict, k: int, mode: str) -> Optional[Tensor]:
        """Indices [B, k] of the joints to refine, or None for no refinement."""
        B, K = info['spread'].shape
        if mode == 'none' or k <= 0:
            return None
        if mode == 'all':
            return torch.arange(K, device=info['spread'].device).expand(B, K)
        k = min(int(k), K)
        if mode == 'spread':
            key = info['spread']
        elif mode == 'confidence':
            key = -info['score']
        elif mode == 'random':
            key = torch.rand(B, K, device=info['spread'].device)
        else:
            raise ValueError(f'Unknown select mode {mode}')
        return key.topk(k, dim=1).indices

    def refine(self, fine_feat: Tensor, info: dict, select: Optional[Tensor]) -> dict:
        """Apply the refiner to the selected joints and scatter results back to [B, K]."""
        coarse = info['coarse']
        B, K, _ = coarse.shape
        delta_full = coarse.new_zeros(B, K, 2)
        mask = torch.zeros(B, K, dtype=torch.bool, device=coarse.device)
        log_b_full = coarse.new_full((B, K), float('nan'))
        if select is not None:
            delta, log_b = self.refiner(fine_feat, coarse, info['signals'], select)
            delta_full = delta_full.scatter(1, select.unsqueeze(-1).expand(-1, -1, 2), delta)
            mask = mask.scatter(1, select, torch.ones_like(select, dtype=torch.bool))
            log_b_full = log_b_full.scatter(1, select, log_b)
        return dict(delta=delta_full, mask=mask, log_b=log_b_full,
                    refined=coarse + delta_full)

    # ------------------------------------------------------------------ inference
    def predict(self, feats, batch_data_samples: OptSampleList,
                test_cfg: OptConfigType = {}) -> InstanceList:
        k = int(test_cfg.get('refine_k', self.default_k))
        mode = test_cfg.get('select', self.default_select)

        if test_cfg.get('flip_test', False):
            assert isinstance(feats, list) and len(feats) == 2
            flip_indices = batch_data_samples[0].metainfo['flip_indices']
            _feats, _feats_flip = feats
            _px, _py = self.forward(_feats)
            _px_f, _py_f = flip_vectors(*self.forward(_feats_flip), flip_indices=flip_indices)
            pred_x = (_px + _px_f) * 0.5
            pred_y = (_py + _py_f) * 0.5
            base_feats = _feats
        else:
            pred_x, pred_y = self.forward(feats)
            base_feats = feats

        preds = self.decode((pred_x, pred_y))
        info = self.coarse_from_logits(pred_x, pred_y)
        out = self.refine(base_feats[0], info, self.select_joints(info, k, mode))

        delta = to_numpy(out['delta'])
        fields = dict(keypoint_uncertainty=to_numpy(info['spread']),
                      refined_mask=to_numpy(out['mask']),
                      refine_delta=delta,
                      refined_log_b=to_numpy(out['log_b']))
        for i, inst in enumerate(preds):
            # Keypoints are still in input-crop space here; the pose estimator maps them to
            # the image afterwards, so the correction is added in the same space.
            inst.keypoints = inst.keypoints + delta[i:i + 1]
            for name, value in fields.items():
                setattr(inst, name, value[i:i + 1])
        return preds

    # ------------------------------------------------------------------ training
    def loss(self, feats: Tuple[Tensor], batch_data_samples: OptSampleList,
             train_cfg: OptConfigType = {}) -> dict:
        ctx = torch.no_grad() if self.freeze_base else nullcontext()
        with ctx:
            pred_x, pred_y = self.forward(feats)

        gt_x = torch.cat([d.gt_instance_labels.keypoint_x_labels for d in batch_data_samples])
        gt_y = torch.cat([d.gt_instance_labels.keypoint_y_labels for d in batch_data_samples])
        weights = torch.cat([d.gt_instance_labels.keypoint_weights
                             for d in batch_data_samples]).float()

        losses = dict()
        if not self.freeze_base:
            losses['loss_kpt'] = self.loss_module((pred_x, pred_y), (gt_x, gt_y), weights)

        with torch.no_grad():
            info = self.coarse_from_logits(pred_x.detach(), pred_y.detach())
            split = float(self.simcc_split_ratio)
            # SimCC labels are Gaussians centred on the ground truth, so their argmax is the
            # ground-truth position (0.5-pixel resolution with split ratio 2).
            gt = torch.stack([gt_x.argmax(-1).float() / split,
                              gt_y.argmax(-1).float() / split], dim=-1)  # [B, K, 2]
            B, K, _ = gt.shape
            if self.train_select == 'all':
                select = torch.arange(K, device=gt.device).expand(B, K)
            else:
                select = self.select_joints(info, max(self.default_k, 1), 'spread')

        delta, log_b = self.refiner(feats[0], info['coarse'], info['signals'], select)
        coarse_sel = JointRefiner._gather(info['coarse'], select)
        target = JointRefiner._gather(gt, select)
        w = torch.gather(weights, 1, select)
        denom = w.sum().clamp_min(1.0)

        err = (coarse_sel + delta - target).abs().sum(-1)                   # [B, S] L1
        losses['loss_refine'] = self.loss_refine_weight * (err * w).sum() / denom
        # Laplace NLL on the detached error trains log_b to predict the remaining error.
        nll = err.detach() * torch.exp(-log_b) + 2.0 * log_b
        losses['loss_unc'] = self.loss_unc_weight * (nll * w).sum() / denom

        with torch.no_grad():
            err_coarse = (coarse_sel - target).abs().sum(-1)
            losses['err_coarse_px'] = (err_coarse * w).sum() / denom
            losses['err_refined_px'] = (err * w).sum() / denom
        return losses
