"""UGSR-Pose: Uncertainty-Guided Selective Refinement for lightweight 2D pose estimation.

An MMPose plugin. Importing this package registers:

* ``UGSRHead``              RTMPose head + per-joint uncertainty + top-K joint refinement
* ``RandomJointOcclusion``  training transform that hides random joints behind patches
* ``UGSRMetric``            keypoint-level metrics (occluded-joint accuracy, failure AUROC, ECE)
"""
from . import compat  # noqa: F401  (must run before mmpose is imported)
from .datasets import RandomJointOcclusion
from .evaluation import UGSRMetric
from .models import JointRefiner, UGSRHead

__all__ = ['UGSRHead', 'JointRefiner', 'RandomJointOcclusion', 'UGSRMetric']
