"""MMEngine metric that reports the keypoint-level results of UGSR-Pose.

Use it next to MMPose's ``CocoMetric`` (which gives AP). It reads the extra fields that
``UGSRHead`` attaches to each prediction and the raw COCO annotation of each person.
"""
from typing import Optional, Sequence

import numpy as np
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger

from mmpose.registry import METRICS

from .functional import summarize_keypoints


@METRICS.register_module()
class UGSRMetric(BaseMetric):
    default_prefix: Optional[str] = 'ugsr'

    def __init__(self, oks_thr: float = 0.5, collect_device: str = 'cpu',
                 prefix: Optional[str] = None) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.oks_thr = oks_thr

    def process(self, data_batch: Sequence[dict], data_samples: Sequence[dict]) -> None:
        for ds in data_samples:
            raw = ds.get('raw_ann_info', None)
            if isinstance(raw, list):
                raw = raw[0] if raw else None
            if raw is None or 'keypoints' not in raw:
                continue
            pred = ds['pred_instances']
            final = np.asarray(pred['keypoints'], dtype=np.float64)[0, :, :2]
            k = final.shape[0]
            delta = np.asarray(pred.get('refine_delta', np.zeros((1, k, 2))),
                               dtype=np.float64)[0]
            # The correction was added in input-crop pixels; convert it to image pixels.
            scale = np.asarray(ds['input_scale'], dtype=np.float64) / \
                np.asarray(ds['input_size'], dtype=np.float64)
            coarse = final - delta * scale[None, :]
            gt = np.asarray(raw['keypoints'], dtype=np.float64).reshape(-1, 3)
            bw, bh = raw['bbox'][2], raw['bbox'][3]
            area = float(raw.get('area', bw * bh))
            self.results.append(dict(
                gt=gt, area=area, coarse=coarse, final=final,
                spread=np.asarray(pred.get('keypoint_uncertainty', np.zeros((1, k))),
                                  dtype=np.float64)[0],
                score=np.asarray(pred['keypoint_scores'], dtype=np.float64)[0],
                selected=np.asarray(pred.get('refined_mask', np.zeros((1, k), bool)),
                                    dtype=bool)[0],
                applied=np.asarray(pred.get('refine_applied',
                                            pred.get('refined_mask', np.zeros((1, k), bool))),
                                   dtype=bool)[0]))

    def compute_metrics(self, results: list) -> dict:
        logger = MMLogger.get_current_instance()
        if not results:
            logger.warning('UGSRMetric: no annotated predictions to evaluate.')
            return {}
        stack = lambda key: np.stack([r[key] for r in results])  # noqa: E731
        metrics = summarize_keypoints(
            gt=stack('gt'), area=np.array([r['area'] for r in results]),
            coarse=stack('coarse'), final=stack('final'), spread=stack('spread'),
            score=stack('score'), selected=stack('selected'), oks_thr=self.oks_thr)
        # With gating, fewer joints are actually moved than selected.
        metrics['joints_corrected_per_person'] = float(stack('applied').sum(1).mean())
        logger.info('UGSR keypoint metrics: ' +
                    ', '.join(f'{k}={v:.4f}' for k, v in metrics.items()))
        return metrics
