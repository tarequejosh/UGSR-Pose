# UGSR-Pose

**Uncertainty-Guided Selective Refinement for Lightweight 2D Human Pose Estimation on Edge Devices**

Code for my MEXT research plan. A small pose model (RTMPose-s) predicts all 17 joints,
estimates how uncertain each joint is, and spends extra computation **only on the few most
uncertain joints**, which are usually the hidden ones.

```
image ─► person box ─► RTMPose-s (published, frozen) ─► 17 joints + per-joint uncertainty
                                   │                               │
                       stride-8 features                pick the K most uncertain joints
                                   └──────────► Refiner ◄──────────┘
                                                (local features + skeleton neighbours)
                                                    │
                                    K corrected joints, other joints unchanged
```

| Step in the plan | Where in the code |
|---|---|
| Step 1: per-joint uncertainty | `ugsr_pose/models/ugsr_head.py` (`simcc_signals`): spread of RTMPose's 1-D SimCC distributions, no training needed |
| Step 2: selective refinement | `ugsr_pose/models/refiner.py` (`JointRefiner`) + `UGSRHead.refine` |
| Training data with hidden joints | `ugsr_pose/datasets/occlusion.py` (`RandomJointOcclusion`) |
| Main experiment (same budget: uncertain vs. all / random / confidence) | `tools/budget_sweep.py` |
| Step 3: speed | `tools/benchmark.py` (Jetson / TensorRT comes later) |

**Why the spread as the uncertainty?** In my earlier UA-Pose study on the same PC and the same
RTMPose models, the spread of the SimCC distribution found wrong joints at least as well as a
trained uncertainty head and 20-pass MC-Dropout, at almost no cost. So Step 1 uses it directly,
and the training budget goes to the refiner.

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

This is the first version, built before any training. The code has not run on a GPU yet.
Run `run.bat test` first. If something fails, the error message points to the file to fix.
