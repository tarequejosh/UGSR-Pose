"""UGSR-Pose: Uncertainty-Guided Selective Refinement for lightweight 2D pose estimation.

An MMPose plugin. Importing this package registers:

* ``UGSRHead``              RTMPose head + per-joint uncertainty + top-K joint refinement
* ``RandomJointOcclusion``  training transform that hides random joints behind patches
* ``UGSRMetric``            keypoint-level metrics (occluded-joint accuracy, failure AUROC, ECE)
* ``UGSRPatchHead`` + ``TopdownAffineHR``  refinement from high-resolution image patches
"""
from . import compat  # noqa: F401  (must run before mmpose is imported)
from .datasets import RandomJointOcclusion, TopdownAffineHR
from .evaluation import UGSRMetric
from .models import JointRefiner, PatchRefiner, UGSRHead, UGSRPatchHead

__all__ = ['UGSRHead', 'UGSRPatchHead', 'JointRefiner', 'PatchRefiner', 'RandomJointOcclusion',
           'TopdownAffineHR', 'UGSRMetric']
