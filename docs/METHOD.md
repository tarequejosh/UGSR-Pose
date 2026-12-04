# Method and architecture

## Pipeline (deployed form: `ugsr_pose/models/deploy.py`)

```mermaid
flowchart LR
    F[camera frame] --> D[person detector<br/>boxes]
    D --> C1[person crop 256x192<br/>GridSample]
    F --> C1
    C1 --> R[RTMPose-s<br/>CSPNeXt + SimCC head<br/>frozen, 0.68 GFLOPs]
    R --> J[17 coarse joints<br/>score, SimCC spread]
    J --> S{select K joints<br/>per person<br/>TopK}
    S -->|K selected| P[64x64 patch per joint<br/>at 2x input resolution<br/>from a 2x person crop]
    F --> P
    P --> E[stem + stage 1 of RTMPose-s<br/>fine-tuned copy<br/>0.018 GFLOPs / joint]
    J -->|joint id, signals,<br/>skeleton neighbours| M[FiLM]
    E --> M --> H[depthwise conv block<br/>1-channel heatmap<br/>soft-argmax]
    H --> O[delta, log_b, log_b0]
    O --> G{gate<br/>log_b < log_b0}
    G -->|keep| U[refined joint]
    G -->|reject| K[coarse joint]
    S -->|17 - K others| K
```

All shapes are static for a fixed number of people P and budget K; every operation
(GridSample, TopK, GatherElements, ScatterElements, Conv, Softmax) exists in ONNX opset 17
and TensorRT ≥ 8.6.

## Components and the files that implement them

| Component | File | Notes |
|---|---|---|
| Base model | `configs/ugsr_rtmpose_s_coco_256x192.py` | RTMPose-s, published COCO weights, frozen |
| Per-joint signals (spread, entropy, peak, score) | `ugsr_pose/models/ugsr_head.py: simcc_signals, coarse_from_logits` | no parameters |
| Selection | `UGSRHead.select_joints` (spread / confidence / random / all) | learned selection is evaluated offline (`tools/analysis/learned_policy.py`) |
| High-resolution person crop (training/eval) | `ugsr_pose/datasets/hr_crop.py: TopdownAffineHR` | same affine as the model input, 2x size, from the original image |
| Patch refiner | `ugsr_pose/models/patch_refiner.py: PatchRefiner` | 0.11 M parameters |
| Head wiring | `ugsr_pose/models/ugsr_head.py: UGSRPatchHead` | the refiner reads `img_hr`, not backbone features |
| Earlier feature-based refiner (negative result) | `ugsr_pose/models/refiner.py: JointRefiner` | kept for the ablation |
| Zoomed second look (analysis tool) | `ugsr_pose/models/zoom.py: ZoomedSecondLook` | one RTMPose-s pass per refined joint |
| End-to-end deployable graph | `ugsr_pose/models/deploy.py: SelectiveRefinePipeline` | frame + boxes -> keypoints |
| ONNX export + check | `tools/deploy/export_onnx.py` | onnxruntime vs PyTorch |

## Training objective of the patch refiner

For every labelled joint j of a training person (RTMPose-s frozen, its predictions computed
on the fly under the usual augmentation: flip, half-body, scale 0.75–1.25, rotation ±60°):

* position: L1 between `coarse_j + delta_j` and the ground truth (input pixels);
* uncertainty: Laplace negative log-likelihood of the refined error with scale `exp(log_b)`
  and of RTMPose's own error with scale `exp(log_b0)` (errors detached), weight 0.1.

At test time a correction is kept only when `log_b < log_b0`, i.e. when the refiner
expects its answer to be closer than RTMPose's.

## Why the design changed from the original plan

| Original plan | What the experiments showed | Change |
|---|---|---|
| Refine the K most *uncertain* joints | The joints that benefit from refinement are a different set; uncertainty-based selection is no better than random or confidence when a gate is used (`docs/FINDINGS.md` §4) | Selection is treated as an experimental variable; a learned "refinability" score is evaluated alongside spread / confidence / random / oracle |
| Refiner on RTMPose-s's own stride-8 features | Never beats RTMPose-s (4 variants) | Refiner reads new pixels: high-resolution patches |
| Selective refinement saves computation | With a tiny MLP refiner, refining all 17 joints costs 1.4% of RTMPose-s, so selection saves nothing measurable | The refiner is made expensive enough per joint (an image encoder on a patch) that selecting K joints matters, and every result is placed on the accuracy–compute curve of RTMPose-t/s/m |
