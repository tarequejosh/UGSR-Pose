# Findings

All numbers: COCO val2017 (6,352 people), flip test unless stated (the deployable pipeline, §6, has none), protocol in `docs/PROTOCOL.md`.
"Verified" = produced by the scripts named in each section; single training seed unless
stated. ΔKS = mean change of per-joint OKS over all labelled joints, 95% CI from an
image-level bootstrap.

## 1. Baseline and the accuracy–compute curve (verified)

`tools/analysis/baseline_table.py`, `tools/analysis/complexity.py`; official OpenMMLab
weights, no refinement.

| Model | GFLOPs | Params | AP (GT boxes) | AP50 | AP75 | KS all | KS occluded | AP (detector boxes) |
|---|---|---|---|---|---|---|---|---|
| RTMPose-t | 0.359 | 3.34 M | 0.6976 | 0.9056 | 0.7755 | 0.8565 | 0.6551 | 0.6802 |
| RTMPose-s | 0.682 | 5.47 M | 0.7332 | 0.9167 | 0.8081 | 0.8740 | 0.6836 | 0.7139 |
| RTMPose-m | 1.929 | 13.59 M | 0.7662 | 0.9267 | 0.8403 | 0.8882 | 0.7139 | 0.7465 |

Between RTMPose-s and -m, accuracy grows by about **+0.026 AP per extra GFLOP**. A
refinement method that adds ΔF GFLOPs to RTMPose-s is only worth it if it gains more than
≈ 0.026·ΔF AP; otherwise a larger model is the better use of the computation.

## 2. Per-joint uncertainty (Component B, verified)

`tools/analysis/uncertainty_eval.py`; failure = per-joint OKS < 0.5 (7.2% of 68,215
labelled joints).

| Signal | Failure AUROC | Spearman vs error | AURC ↓ | ECE (cross-fitted Platt) |
|---|---|---|---|---|
| RTMPose confidence | 0.891 | 0.653 | 0.0314 | 0.0059 |
| SimCC spread (image px) | 0.758 | 0.210 | 0.0461 | 0.0126 |
| SimCC spread / person size | **0.894** | 0.565 | 0.0335 | 0.0163 |
| Learned error predictor (cheap features, cross-fitted) | 0.878 | **0.681** | **0.0304** | **0.0055** |
| (oracle / random AURC) | | | 0.0211 / 0.0715 | |

* Uncertainty detects wrong joints well, but **no signal is clearly better than RTMPose's
  own confidence** for ranking. The spread only works once it is normalised by person
  size (in the 256x192 crop it already is; in image pixels it mostly measures person size).
* Top-K selection uses only the ranking *within a person*, so calibration does not affect
  it; calibration matters only for threshold-based selection and for reporting.
* MC-Dropout and evidential heads were not re-run here: they cost extra passes or extra
  training, and the earlier UA-Pose study on the same models found the SimCC spread at
  least as good as a trained head and 20-pass MC-Dropout (`ugsr_head.py` docstring).

## 3. Refining from RTMPose-s's own features does not work (verified, negative)

5 epochs each, refiner only, K = 3 most uncertain joints, GT boxes.

| Refiner | AP | KS occluded | ΔKS on refined joints |
|---|---|---|---|
| none (RTMPose-s) | 0.7331 | 0.6836 | — |
| stride-8 patch MLP, trained on all joints | 0.7329 | 0.6808 | −0.0038 |
| same, trained on the 3 most uncertain joints | 0.7329 | 0.6817 | −0.0038 |
| + reach (±64 px) + gate (log_b < log_b0) | 0.7331 | 0.6824 | −0.0025 |
| stride-4 features + gate | 0.7331 | 0.6822 | −0.0027 |

Diagnosis (`tools/analysis/diag_refine.py`, `tools/analysis/oracle_candidates.py`):
* Near-correct joints (error < 10% of person size, where OKS is most sensitive) get slightly
  worse; gross errors (≥ 20%, 19% of the selected joints, mean 50% of person size) shrink by
  only ~4%. Gross errors are wrong limbs / left-right swaps / guessed hidden joints, not
  local localisation errors.
* RTMPose's own alternative SimCC peaks hardly help: an oracle choosing among the top-2 x/y
  peaks and the left/right partner reaches KS 0.815 vs 0.803 for random-direction decoys at
  the same distances (RTMPose's argmax: 0.749), i.e. little real information.
* The frozen features have already been decoded into RTMPose's sub-pixel prediction; a
  small head on the same features has nothing new to read.

## 4. A higher-resolution second look carries new information, and the joints that benefit are not the uncertain ones (verified)

`tools/analysis/collect_zoom.py`, `eval_policies.py`, `learned_policy.py`. For a joint, crop
the original image around RTMPose's prediction with a box `z` × the person box, run the
same RTMPose-s on it (1/z more pixels per body part), read off that joint.

Hand-made gate ("keep the zoomed answer if its spread is smaller"), tuned on the dev half
and reported on the test half: **no gain** for any selection rule (best: −0.0001 AP).

Learned selector + learned gate (gradient-boosted trees, cross-fitted), zoom 0.6
(chosen before seeing results), full val2017 from out-of-fold halves; base AP 0.7332:

| Selection (gate: learned) | K = 1 | K = 3 | K = 5 | K = 17 |
|---|---|---|---|---|
| random | 0.7333 | 0.7343 | 0.7361 | — |
| lowest confidence | 0.7337 | 0.7345 | 0.7364 | — |
| largest spread (uncertainty) | 0.7337 | 0.7340 | 0.7346 | 0.7389 (all joints) |
| **learned "refinability"** | **0.7342** | **0.7363** | **0.7379** | — |
| oracle (ceiling) | 0.7435 | 0.7489 | 0.7485 | — |

ΔKS (95% CI), K = 3: learned +0.0017 [+0.0014, +0.0020]; spread +0.0010 [+0.0007, +0.0012];
confidence +0.0011 [+0.0008, +0.0013]; random +0.0007 [+0.0005, +0.0009].

Controls and ablations:
* **Re-centring without zooming (z = 1.0)** gives nothing (learned K = 3: 0.7330; all joints:
  0.7328): the gain comes from the extra resolution, not from a second look as such.
* Zoom level (learned/learned): z = 0.75 → 0.7350 (K = 3), 0.7364 (all); z = 0.45 → 0.7355
  (K = 3), 0.7391 (K = 5), 0.7391 (all).
* With learned selection, K = 3 recovers 56% and K = 5 recovers 82% of the gain of
  re-looking at all 17 joints.
* Selecting the most *uncertain* joints is no better than random or confidence; at K = 3–5
  it is the worst of the three. Uncertainty tells where RTMPose is wrong, not where a
  second look helps (many uncertain joints are hidden or ambiguous, and stay so at higher
  resolution).

Cost: each zoomed look is a full RTMPose-s pass, so K = 3 costs 4 × 0.68 = 2.7 GFLOPs per
person, more than RTMPose-m (1.93 GFLOPs, AP 0.7662). **As a method the zoomed second look
is dominated by model scaling.** It is used here as evidence that higher-resolution pixels
around selected joints contain information RTMPose-s misses.

## 5. Selective high-resolution patch refiner (the proposed method)

`configs/ugsr_rtmpose_s_coco_256x192_patch.py`, trained 6 epochs on COCO train2017
(refiner only, seed 21), evaluated at the last epoch. For each refined joint: a 64x64 patch
at 2x the input resolution, RTMPose-s stem + stage 1 (fine-tuned copy), FiLM conditioning
on joint id / signals / skeleton neighbours, soft-argmax heatmap, Laplace log_b / log_b0.
**0.020 GFLOPs and 0.11 M parameters per refined joint** (`results/complexity.json`).

### 5.1 Accuracy (GT boxes, flip test, full val2017; base AP 0.7332)

Selection rules × gates (`tools/analysis/learned_policy.py --cache results/cache/zoom_patch_gt.npz --zoom 0`;
"own" = the refiner's gate log_b < log_b0; "learned" = cross-fitted gradient-boosted gate):

| Selection | gate | K = 1 | K = 2 | K = 3 | K = 5 | K = 8 | K = 17 |
|---|---|---|---|---|---|---|---|
| random | own | 0.7332 | 0.7332 | 0.7333 | 0.7336 | 0.7336 | |
| lowest confidence | own | 0.7331 | 0.7331 | 0.7332 | 0.7337 | 0.7353 | |
| largest spread | own | 0.7335 | 0.7335 | 0.7337 | 0.7338 | 0.7353 | 0.7353 (all) |
| **learned refinability** | own | 0.7334 | 0.7338 | 0.7346 | 0.7353 | 0.7353 | |
| **learned refinability** | learned | 0.7334 | **0.7345** | **0.7353** | **0.7353** | 0.7354 | |
| largest spread | learned | 0.7335 | 0.7332 | 0.7333 | 0.7338 | 0.7353 | 0.7354 (all) |
| oracle (ceiling) | learned | 0.7386 | 0.7397 | 0.7388 | 0.7380 | 0.7369 | |

Per-joint ΔKS (95% CI), K = 3: learned/learned +0.0006 [+0.0004, +0.0008];
spread/own +0.0001 [−0.0001, +0.0002]; confidence/own +0.0000 [−0.0001, +0.0001];
random/own +0.0002 [+0.0001, +0.0003]. All 17 joints: +0.0007 [+0.0005, +0.0010].

**AP uncertainty.** COCOeval cannot score an image twice, so an image bootstrap of AP is not
possible. Instead, AP differences were scored on 100 random halves of the val images
(`tools/analysis/ap_uncertainty.py`). For a delete-d jackknife with d = n/2, the variance
of the full-set difference is approximately the variance across halves. This uses the
in-graph selector from train2017 with the own gate, at K = 3:

| vs RTMPose-s (0.7332) | ΔAP | approx. 95% CI | halves with ΔAP > 0 |
|---|---|---|---|
| learned selector, K = 3 | +0.0022 | [+0.0005, +0.0038] | 98% |
| largest spread, K = 3 | +0.0005 | [−0.0007, +0.0017] | 82% |
| all 17 joints | +0.0022 | [+0.0004, +0.0040] | 96% |

The learned-selection gain is distinguishable from zero, but only just. The spread-selection
gain is not. Every AP difference in this report below about ±0.0015 should be read as
within noise. The per-joint ΔKS intervals are much tighter because they use every joint.

* With learned selection, **K = 3 recovers ~91% of the gain of refining all 17 joints**
  (+0.0021 vs +0.0023 AP) at 18% of the refinement cost. Selection by uncertainty (spread)
  or confidence recovers almost none of it at K ≤ 5.
* Reason (`tools/analysis/refiner_breakdown.py`): **70% of the joints chosen by spread (68%
  by confidence) are unlabelled in COCO** (v = 0: out of frame or fully hidden), versus 37%
  of all joints. The model is rightly uncertain about them, but refining them cannot help
  (and cannot be scored). The learned selector picks more labelled occluded joints
  (9.9% vs 7.7%) and chooses better among labelled joints.
* Where it helps: RTMPose errors of 20–40% of person size (ΔKS +0.022 with the gate), 10–20%
  (+0.0025) and > 40% (+0.007); it slightly hurts near-correct joints (< 10%: −0.0002 to
  −0.0012), the same failure mode as the feature-based refiners but much weaker. Occluded
  joints gain 7x more than visible ones (+0.0030 vs +0.0004). Largest per-joint gains: hips
  and knees.
* **Training-seed variation.** The refiner was retrained with seeds 22 and 23 using the same
  config (`tools/analysis/seed_summary.py`, `results/seed_summary.json`,
  `results/selector_eval_seed2{2,3}.json`). The base model is the same frozen RTMPose-s in
  every run, AP 0.7332.

  | ΔAP vs base | seed 21 | seed 22 | seed 23 | mean ± sd |
  |---|---|---|---|---|
  | all 17 joints, own gate | +0.0022 | +0.0021 | +0.0021 | +0.0021 ± 0.0000 |
  | in-graph selector (trained once, on seed 21's refiner), K = 3 | +0.0022 | +0.0021 | +0.0019 | +0.0021 ± 0.0002 |
  | in-graph selector, K = 5 | +0.0018 | +0.0021 | +0.0016 | +0.0018 ± 0.0003 |
  | GBM selector + learned gate (cross-fitted per seed), K = 3 | +0.0021 | +0.0015 | +0.0015 | +0.0017 ± 0.0004 |
  | GBM selector + own gate, K = 3 | +0.0014 | +0.0015 | +0.0014 | +0.0014 ± 0.0000 |
  | largest spread + own gate, K = 3 | +0.0005 | +0.0001 | +0.0001 | +0.0002 ± 0.0003 |

  The refiner's gain is stable across seeds. The selection result is stable too: the learned
  selector keeps about 90–100% of the all-joints gain at K = 3, and spread selection keeps
  almost none of it. The seed-21 GBM learned-gate number (+0.0021, shown in the table
  above) is at the top of its range across seeds; the seed mean is +0.0017. The in-graph
  selector was trained only against seed 21's refiner, yet it transfers unchanged to the
  other two refiners, so it learns properties of RTMPose-s's errors rather than of one
  particular refiner.

### 5.2 Detector boxes

Faster R-CNN person boxes (torchvision, `tools/analysis/detect_persons.py`), flip test, full
val2017. Nothing was re-tuned on detector boxes: the selector (trained on train2017 with GT
boxes) and the refiner are applied as they are. Base RTMPose-s AP 0.7139 (published: 0.716
with MMDet boxes); RTMPose-t 0.6802, RTMPose-m 0.7465.

Patch refiner, own gate (`eval_selector.py --cache results/cache/zoom_patch_det.npz`):

| Selection | K = 3: AP (Δ) | joints kept / person | K = 5: AP (Δ) |
|---|---|---|---|
| random | 0.7141 (+0.0002) | 2.15 | 0.7144 (+0.0005) |
| lowest confidence | 0.7142 (+0.0003) | 2.46 | 0.7144 (+0.0005) |
| largest spread | 0.7146 (+0.0007) | 2.58 | 0.7146 (+0.0007) |
| **learned selector (in-graph MLP)** | **0.7154 (+0.0014)** | 2.50 | **0.7154 (+0.0014)** |

There is a cross-check with the offline gradient-boosted selector. It was fitted on GT-box
val halves and transferred to detector boxes (`results/zoom_policies/learned_patch_det.json`).
With the own gate it gains +0.0013 at K = 3 and +0.0016 at K = 5. Refining all 17 joints
gains +0.0015, so on detector boxes K = 3–5 recovers essentially the whole all-joint gain.
The learned gate adds nothing over the own gate here.

Zoomed second look (z = 0.6), selector and gate trained on GT-box val halves and applied
unchanged (`learned_policy.py --apply-cache results/cache/zoom_s_det.npz`): learned/learned
K = 3 0.7168 (+0.0029); spread/learned K = 3 0.7152 (+0.0013); random/learned 0.7157;
with the hand-made spread gate every rule *loses* AP at K = 3 (−0.0005 to −0.0050).

The ranking of selection rules carries over to detector boxes (learned > spread >
confidence ≈ random), and the gain is about two-thirds of the GT-box gain. It remains
small next to RTMPose-m (+0.033 AP on the same boxes).

### 5.3 Is it worth the computation?

| Pipeline | GFLOPs / person | AP (GT boxes, flip) | CPU, 1 person (ms) | CPU, 4 people (ms) |
|---|---|---|---|---|
| RTMPose-t | 0.359 | 0.6976 | 7.8 | 13.4 |
| RTMPose-s | 0.682 | 0.7332 | 10.1 | 16.7 |
| RTMPose-s + patch, learned K = 1 | 0.702 | 0.7340 | 16.0 | 24.3 |
| RTMPose-s + patch, learned K = 3 | 0.742 | 0.7353 | 17.5 | 25.4 |
| RTMPose-s + patch, learned K = 5 | 0.782 | 0.7350 | 17.9 | 25.6 |
| RTMPose-s + patch, all 17 | 1.023 | 0.7354 | 19.6 | 30.4 |
| RTMPose-s + zoomed look, K = 3 | 2.728 | 0.7363 | 25.0 | 64.0 |
| RTMPose-m | 1.929 | 0.7662 | 16.1 | 29.6 |

Latency comes from `tools/analysis/benchmark_e2e.py` (`results/benchmark_e2e_cpu.json`). The
timed path takes a 1280x720 frame already in memory plus person boxes, and covers person
crops, the model, the in-graph learned selector, the 2x person crop and patches, the
refiner and the gate. No detector, no flip. Each figure is the median of 40 runs on the CPU
(PyTorch eager, fp32, 20 threads), measured with the machine otherwise idle. The selector
MLP costs < 0.001 GFLOPs per person. The patch AP values use the in-graph selector
(`results/selector_eval.json`).

The GPU measurements (`results/benchmark_e2e_cuda*.json`, RTX 5060 laptop, eager PyTorch)
are not reported as a comparison. Every pipeline is launch-bound at 4–10 ms, and the
medians are not even monotonic in model size between runs, because of laptop-GPU clock
changes. They say nothing about an optimised TensorRT engine. **All numbers here are
desktop measurements, not Jetson.**

* **Per FLOP**, learned K = 3 gains +0.0022 AP for +0.060 GFLOPs (≈ 0.036 AP/GFLOP). That
  is above the RTMPose-s→m slope (≈ 0.026 AP/GFLOP). Refining all 17 joints gives ≈ 0.006
  AP/GFLOP, far below it. Selection is what makes the refiner competitive per FLOP.
* **Per millisecond**, it is not competitive.
  * On CPU, K = 3 adds +52% latency (+8.7 ms for 4 people) for +0.002 AP: ≈ 0.0003 AP/ms.
  * RTMPose-m adds +78% (+13 ms) for +0.033 AP: ≈ 0.0025 AP/ms, about 10x better.
  * Most of the refiner's latency is fixed cost: the second (2x) person crop and the extra
    kernel launches. K = 1 already costs 7.7 of the 8.7 ms. Grid sampling and small
    depthwise convolutions also run far below peak throughput, so the refiner's share of
    the latency (≈ 35%) is much larger than its share of the FLOPs (≈ 8%).
* **Conclusion.** In its current form the selective refiner does **not** beat simply using
  RTMPose-m on measured latency. Selection saves real time only relative to refining every
  joint (4 people: 25.4 vs 30.4 ms on CPU). To compete with model scaling it would need a
  fused, optimised implementation, measured on the target device, and a larger accuracy
  gain.


## 6. Deployment

`ugsr_pose/models/deploy.py` (`SelectiveRefinePipeline`) is the whole path as one graph:
frame + person boxes → person crop → RTMPose-s → in-graph selector (MLP, 22→64→64→1) →
TopK → high-resolution patches → refiner → gate → keypoints in image coordinates. It exports
to ONNX opset 17 using only standard operators: GridSample, TopK, GatherElements,
ScatterElements, Conv, MatMul and similar (`tools/deploy/export_onnx.py`). `affine_grid`
was replaced by an explicit sampling grid because it does not export.

**Deployable accuracy** (`tools/deploy/eval_pipeline.py`, full val2017, GT boxes, **no flip
test**, no-flip-trained selector, own gate):

| K | AP | per-joint ΔKS vs K = 0 (95% image-bootstrap CI) |
|---|---|---|
| 0 (RTMPose-s alone) | 0.7214 | — |
| 3 | 0.7226 | +0.0007 [+0.0005, +0.0009] |
| 5 | 0.7226 | +0.0008 [+0.0006, +0.0010] |
| 17 | 0.7226 | +0.0009 [+0.0007, +0.0012] |
| 3, through onnxruntime | 0.7225 | — |

* **ONNX vs PyTorch.**
  * On a test image the outputs agree to 3e-5 px.
  * Over all 6,352 val people, 0.4% of joints differ by more than 1 px. These are near-ties
    in the SimCC argmax or in the TopK selection, which floating-point differences flip.
  * AP is 0.7225 vs 0.7226.
* **The gain matches the research path.** The research path (flip test, cached features)
  gives +0.0006 [+0.0004, +0.0008] at K = 3. Without flip the base model is weaker, and the
  deployed refiner recovers a little more of the K = 17 gain at K = 3.
* **Lesson: resample patches the way the refiner was trained.** The first version of the
  pipeline cut each patch from the frame in one bilinear resampling. During training the
  refiner sees two: person crop at 2×, then patch. With the one-step patches the gain fell
  to +0.0002 ΔKS, about a third of the gain. With two-step sampling, as in training, the
  whole gain returned. The refiner is sensitive to small changes in its input statistics.
* **Not done: Jetson / TensorRT.** No Jetson was available. Every latency in this report
  is a desktop measurement (§5.3). The ONNX files in `deploy/` and the `trtexec`
  commands in `docs/REPRODUCE.md` are ready for that measurement, which is needed before
  making any edge-device claim.

## 7. Person-level cascade (tested after §5; negative)

`tools/analysis/cascade.py`, `results/cascade/*.json`. Selective refinement loses on latency
because its cost is mostly fixed (§5.3). So I tested selecting at the level of whole people
instead. A cheap model (RTMPose-t or -s) runs on every person, and RTMPose-m runs only on the
fraction f of people a router picks. Router inputs are the cheap model's outputs only
(sorted and per-joint scores and spreads, box shape, extent). It is a gradient-boosted
regressor of the per-person OKS gain. Two training regimes were tried: cross-fitted on
val2017 halves, or trained on 25,600 train2017 people (`--train-cheap`). The two give the
same results to within 0.001 AP.

The fair comparator is the **model-scaling frontier**: the piecewise-linear AP of
t → s → m at the same GFLOPs. It can be realised by running s or m per person at random,
which costs less than the cascade, since the cascade runs the cheap model on everyone.

GT boxes, flip test. Cascade GFLOPs = cheap + f × 1.929:

| Cascade | f | GFLOPs | learned router | random | oracle | frontier at same GFLOPs |
|---|---|---|---|---|---|---|
| s → m | 0.1 | 0.87 | 0.7400 | 0.7380 | 0.7576 | 0.7383 |
| s → m | 0.2 | 1.07 | 0.7451 | 0.7418 | 0.7678 | 0.7434 |
| s → m | 0.3 | 1.26 | 0.7475 | 0.7446 | 0.7740 | 0.7485 |
| s → m | 0.5 | 1.65 | 0.7530 | 0.7519 | 0.7800 | 0.7587 |
| t → m | 0.2 | 0.74 | 0.7191 | 0.7107 | 0.7491 | 0.7349 |
| t → m | 0.3 | 0.94 | 0.7282 | 0.7172 | 0.7613 | 0.7400 |
| t → m | 0.5 | 1.32 | 0.7429 | 0.7329 | 0.7750 | 0.7502 |

* **The learned router is better than random routing.** Against the straight line between
  the two models, the half-sampling 95% CI is clear of zero:
  * s → m: +0.0045 [+0.0020, +0.0070] at f = 0.3;
  * t → m: +0.0101 [+0.0066, +0.0136] at f = 0.3.
* **It is not better than model scaling.**
  * s → m is at most +0.0017 above the frontier (f ≤ 0.2, within the AP noise of §5.1) and
    below it from f = 0.3.
  * t → m is 0.007–0.016 below the frontier everywhere.
* **The oracle shows large headroom.** With perfect routing, 20% of people sent from s to m
  would beat RTMPose-m on everyone (0.7678 vs 0.7662). But which people the bigger model
  will fix is mostly not predictable from the cheap model's outputs.
* **Detector boxes break it** (router trained on GT boxes, applied unchanged).
  * Learned, confidence and spread routing all do *worse than random*. For example, s → m at
    f = 0.3 gives learned 0.7207, confidence 0.7149, random 0.7244, frontier 0.7290.
  * With detector boxes the least confident "people" are often false or poor detections.
    Sending them to a better pose model does not raise AP.
  * A router trained on detector boxes might fix the ranking, but the GT-box result already
    shows its best case is about the frontier.

Conclusion: in this setting, adaptive computation does not beat choosing a larger model,
whether per joint (§5) or per person (§7). The consistent positive finding is narrower. When
extra computation has to be allocated, a small learned predictor of *benefit* allocates it
better than uncertainty or confidence does. This holds at the joint level (§5.1, all seeds)
and at the person level with GT boxes (§7).
