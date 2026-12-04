# Related work and novelty assessment

Checked on 2026-12-05 (web search of publisher pages, arXiv, CVF open access, PMLR, AAAI,
MDPI). This is a focused review around the project's claim, not a systematic review: a
missing match does not prove that no such work exists.

## Works named in the proposal

| Paper | Venue (verified) | Objective / method | Uncertainty | Adaptive compute | Joint-specific | Edge | Relation to this project |
|---|---|---|---|---|---|---|---|
| Jiang et al., *RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose* | arXiv 2303.07399, 2023 | CSPNeXt backbone + SimCC coordinate-classification head; real-time top-down pose | peak of the SimCC logits used as score | no | — | yes (mobile/CPU/GPU results) | the frozen base model |
| Gu, Chen, Yu, Yao, *On the Calibration of Human Pose Estimation* | ICML 2024, PMLR 235: 16530–16547 (the arXiv version lists three authors, without Yu) | shows heatmap-peak confidence is miscalibrated w.r.t. OKS; closed-form corrections from instance size/visibility; CCNet post-hoc branch (up to +1.4 AP) | calibrated confidence | no | scores only | light | calibration side only; does not change coordinates |
| Purkrabek & Matas, *ProbPose* | CVPR 2025, pp. 27124–27133 | calibrated presence probability per location, out-of-image keypoints, visibility; CropCOCO and Ex-OKS | probabilistic per joint | no | representation | no | uncertainty representation; no selective computation |
| An, Zhao, Gong, Wang, Wang, Yang, *SHaRPose* | AAAI 2024, 38(2): 691–699 | coarse pose → quality predictor decides whether to refine with sparse high-resolution keypoint regions; ~25% fewer GFLOPs than ViTPose-B at +0.5 AP | learned pose quality | **yes** | per person | partly | the closest adaptive-computation method; gates whole people, not joints |
| Zakir, Salman, Benitez-Garcia, Takahashi, *AMFACPose* | Electronics 14(11): 2107, 2025 | depthwise-separable PoseResNet with adaptive FPN, context blocks and coordinate classification | none | no | no | yes | efficient-architecture baseline only |

## Closely related work found during the review

| Paper | Venue | What it does | Relation |
|---|---|---|---|
| Kirillov, Wu, He, Girshick, *PointRend* | CVPR 2020 | refines only the most uncertain points of a coarse mask with a point-wise network on fine features | the same "select uncertain locations, refine them" pattern, in segmentation |
| Wang et al., *Graph-PCNN* | ECCV 2020 | second stage samples guided points around each keypoint and refines it from local features plus a pose graph | per-keypoint local refinement, applied to all joints |
| Yang, Bhalgat, Chang, Porikli, Kwak, *Dynamic Iterative Refinement for Efficient 3D Hand Pose Estimation* | WACV 2022 | weight-sharing refinement loop; a gate on predicted keypoint variance decides when to stop | uncertainty-gated refinement, per sample, hands |
| Li et al., *Is 2D Heatmap Representation Even Necessary? (SimCC)* | ECCV 2022 | 1-D coordinate classification | the output representation whose spread is used as uncertainty |
| Li et al., *Human Pose Regression with Residual Log-likelihood Estimation (RLE)* | ICCV 2021 | learned (flow-based) likelihood for regression | heteroscedastic keypoint uncertainty |
| Bramlage et al., *Plausible Uncertainties for Human Pose Regression* | ICCV 2023 | Laplace-likelihood uncertainty for 2D/3D pose regression | heteroscedastic uncertainty; same Laplace NLL as our refiner's log_b |
| Chen et al., *Cascaded Pyramid Network* | CVPR 2018 | RefineNet with online hard keypoint mining | extra capacity for hard joints at training time, not selective at inference |
| *Pose-Oriented Transformer with Uncertainty-Guided Refinement* | AAAI 2023 | 2D→3D lifting refined using per-joint uncertainty | uncertainty-guided refinement in 3D lifting |
| *Pose Relation Transformer (PORT)* | ICRA 2023 | refines occluded joints from joint coordinates only | structural (not image-based) refinement of occluded joints |

## What already exists, and what this project can claim

Already done: local refinement of keypoints (Graph-PCNN), refinement restricted to
uncertain points (PointRend, segmentation), uncertainty-gated refinement (DIR-Net, hands,
per sample), quality-gated sparse high-resolution refinement (SHaRPose, per person),
calibrated per-joint confidence (Gu et al., ProbPose).

Not found in this review: a per-JOINT, fixed-budget, selective high-resolution refinement
for lightweight 2D body pose, evaluated against random / confidence / uncertainty / oracle
selection at matched budgets and against the accuracy–compute curve of model scaling.

The defensible contribution is therefore empirical and methodological:

1. a controlled answer to "does uncertainty tell us where extra computation helps?" (our
   data: uncertainty finds wrong joints, but the joints that *benefit* from refinement are
   a different set; a learned "refinability" score selects better than uncertainty), and
2. a cheap, genuinely selective refiner whose cost and accuracy are measured end to end,
   positioned honestly against simply using a larger model.

Novelty is incremental (a combination of known ideas applied per joint, with careful
evaluation). Realistic venues: ICIP / ICASSP-style conferences, WACV workshops, or journals
such as Sensors, Electronics, IEEE Access, or Image and Vision Computing; a stronger venue
needs a clear gain over the model-scaling curve.
