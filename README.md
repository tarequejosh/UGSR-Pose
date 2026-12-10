# UGSR-Pose

**Uncertainty-Guided Selective Refinement for Lightweight 2D Human Pose Estimation on Edge Devices**

Code for my MEXT research plan. A small pose model (RTMPose-s) predicts all 17 joints,
estimates how uncertain each joint is, and spends extra computation **only on a few
selected joints**.

**Live demo on a Mac (webcam, CPU only): four applications of one uncertainty-aware model:**
human–robot collaboration, a home rehabilitation coach, an elderly-care fall monitor and a
workplace ergonomics check (keys `1`–`4`).

```bash
git clone https://github.com/tarequejosh/UGSR-Pose.git
cd UGSR-Pose
bash app/run_mac.sh        # first run: installs 3 packages and downloads the models (60 MB)
```

The demo needs no PyTorch. See `app/README.md` for keys and troubleshooting.

> **Research status (Dec 2026): read `docs/FINDINGS.md` first.** The experiments changed
> the method. In short:
> * refiners that re-read RTMPose-s's own features never beat RTMPose-s (4 variants);
> * a refiner that reads **new high-resolution pixels** around a joint does help, a little
>   (`PatchRefiner`, +0.0022 AP at K = 3 on COCO val2017, GT boxes, approx. 95% CI
>   [+0.0005, +0.0038]; +0.0014 with detector boxes; +0.0012 in the exported, no-flip
>   deployable pipeline, which matches PyTorch through onnxruntime);
> * the joints worth refining are **not** the most uncertain ones: 70% of the joints chosen
>   by SimCC spread are unlabelled (out of frame / fully hidden); a small learned
>   "refinability" selector, trained on train2017, gets ~91% of the all-joints gain at K = 3;
> * per FLOP this is slightly better than scaling RTMPose-s up, but on measured CPU latency
>   RTMPose-m is the better use of the time. Jetson numbers are still to be measured;
> * a person-level cascade (cheap model for everyone, RTMPose-m for routed people) does not
>   beat model scaling either, and with detector boxes its routing is worse than random
>   (FINDINGS §7). The robust finding is that a learned predictor of *benefit* allocates
>   extra compute better than uncertainty does.
>
> Documents: `docs/FINDINGS.md` (results), `docs/METHOD.md` (architecture),
> `docs/PROTOCOL.md` (evaluation rules), `docs/LITERATURE.md` (related work, novelty),
> `docs/REPRODUCE.md` (every command behind every number).

```
frame ─► person box ─► RTMPose-s (published, frozen) ─► 17 joints + per-joint signals
   │                                                         │
   │                                   learned selector: pick K joints per person
   │                                                         │
   └─► person crop at 2x resolution ─► 64x64 patch around each selected joint
                         │
              PatchRefiner (RTMPose-s stem+stage1, FiLM, soft-argmax, log_b/log_b0)
                         │
          gate: keep the correction only if log_b < log_b0; other joints unchanged
```

| Step in the plan | Where in the code |
|---|---|
| Step 1: per-joint uncertainty | `ugsr_pose/models/ugsr_head.py` (`simcc_signals`); comparison of signals: `tools/analysis/uncertainty_eval.py` |
| Joint selection | `UGSRHead.select_joints` (spread / confidence / random / all), `ugsr_pose/models/selector.py` (learned) |
| Step 2: selective refinement | `ugsr_pose/models/patch_refiner.py` (`PatchRefiner`, current), `ugsr_pose/models/refiner.py` (`JointRefiner`, feature-based, negative result) |
| Main experiment (same budget: learned / uncertain / confidence / random / oracle / all) | `tools/analysis/learned_policy.py`, `tools/analysis/eval_selector.py` |
| Step 3: speed and deployment | `ugsr_pose/models/deploy.py`, `tools/analysis/benchmark_e2e.py`, `tools/deploy/export_onnx.py`, `tools/deploy/eval_pipeline.py` |

---

## 0. Setup (once)

Windows 11, RTX 5060, Python 3.12. This is the same software stack as UA-Pose
(PyTorch 2.11 + CUDA 12.8, MMEngine 0.10.7, mmcv-lite, MMPose 1.3.2 bundled in `mmpose/`).

```bat
git clone https://github.com/tarequejosh/UGSR-Pose.git
cd UGSR-Pose
run.bat setup
```

`run.bat setup` creates `.venv`, installs everything and runs the tests. You can rerun the
tests at any time with `run.bat test`. They need no dataset and should end with
`All smoke tests passed.`

## 1. Demo (no training, no dataset)

```bat
run.bat weights          :: downloads RTMPose-s (~70 MB) into checkpoints\
```

Put a few photos of people in `demo\samples\` (ideally with an arm or leg partly hidden), then:

```bat
run.bat demo             :: results in outputs\demo\
run.bat webcam           :: live camera, press q to quit
```

What you see: green joints are confident, red joints are uncertain, and a white ring marks
the K = 3 most uncertain joints of each person, the ones the refiner will correct. Before
training, the refiner starts as an identity, so it leaves them in place. This already shows
Step 1 working: the rings should land on hidden or blurry joints.

## 2. Dataset

```bat
run.bat data             :: COCO annotations + val2017 (~1 GB)
run.bat data-train       :: + train2017 (~18 GB download, ~40 GB free space while unzipping)
```

Then measure the baseline, which is plain RTMPose-s with ground-truth boxes:

```bat
run.bat baseline
```

The published RTMPose-s AP is 0.716 with detected person boxes. With ground-truth boxes,
expect a similar or slightly higher number. This checks that data and weights are right.

## 3. Training (refiner only)

```bat
run.bat train                    :: 20 epochs, AMP, batch 128
run.bat train --epochs 5         :: quick first run
run.bat train --resume           :: continue after a stop
```

The backbone and the RTMPose head stay frozen. Only the refiner (about 0.6 M parameters) is
trained, on all labelled joints, with random patches hiding joints in half of the crops.
Logs show `err_coarse_px` (RTMPose's error) and `err_refined_px` (after the refiner). The
second should drop below the first. Checkpoints go to
`work_dirs\ugsr_rtmpose_s_coco_256x192\`, and `best_coco_AP_epoch_*.pth` is the one to keep.
If memory or data loading is a problem, use `--batch-size 64 --workers 4`.

## 4. Main experiment: which joints should get the extra computation?

```bat
run.bat sweep
```

For K = 1, 2, 3, 5 joints per person, it compares refining:

* `spread`: the K most uncertain joints (**the method**)
* `confidence`: the K joints with the lowest RTMPose score
* `random`: K random joints

It also includes `none` (plain RTMPose-s) and `all` (all 17 joints, the expensive upper
reference). Outputs go to `results\budget_sweep.md`, `results\budget_sweep.csv` and
`results\ap_vs_budget.png`. The table also shows OKS on occluded joints and how many of the
selected joints were really wrong. Add `--max-people 2000` for a quick run.

The claim to test: **at the same K, `spread` beats `random` and `confidence`, and gets close
to `all` with far less computation.**

## 5. Speed

```bat
run.bat bench            :: fp32 and fp16, 1 and 8 people per frame, K = 0..17
```

This writes `results\benchmark*.json`. Jetson Orin + TensorRT deployment is planned for
later (Step 3 of the research plan).

## Other datasets

OCHuman (heavy occlusion, COCO-format, 17 joints) works by pointing
`test_dataloader.dataset` at its JSON and image folder. CrowdPose uses 14 joints and needs
its own config.

## Layout

```text
ugsr_pose/            the method (MMPose plugin)
  models/ugsr_head.py   RTMPose head + uncertainty + selection + refinement
  models/refiner.py     JointRefiner (plain PyTorch)
  datasets/occlusion.py RandomJointOcclusion
  evaluation/           UGSRMetric and NumPy metrics (OKS, AUROC, ECE)
  compat.py             shims for the RTX 5060 stack (from UA-Pose)
configs/              ugsr_rtmpose_s_coco_256x192.py (one config for everything)
tools/                download_data, train, test, budget_sweep, benchmark
demo/demo.py          image / folder / video / webcam demo
tests/                smoke_test.py (model), test_metrics.py (metrics)
mmpose/               MMPose 1.3.2 (Apache-2.0), bundled
```

## Status

See the research status at the top and `docs/FINDINGS.md`. Sections 3-5 above describe the
first (feature-based) refiner; the experiments that replaced it are listed in
`docs/REPRODUCE.md`.
