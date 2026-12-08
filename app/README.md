# UGSR-Pose live demo (macOS / Windows / Linux, CPU only)

An uncertainty-aware **human–robot collaboration safety monitor**, built on the UGSR-Pose model.
The webcam watches a person next to a (virtual) robot workspace:

| Robot state | When |
|---|---|
| **STOP** | a reliably detected wrist is inside the workspace |
| **SLOW** | a wrist's uncertainty region reaches the workspace, or a wrist cannot be seen while the person is close to it |
| **GO** | otherwise |

The panel also shows what a naive monitor, which uses the joint position only, would decide.
The two differ exactly when uncertainty matters, for example a hidden hand near the robot.

## Run on a MacBook (Apple Silicon or Intel)

```bash
cd ugsr_live                      # this folder
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python ugsr_live.py               # webcam; first start asks for camera permission
```

If the camera does not open, go to System Settings → Privacy & Security → Camera, allow your
terminal app (Terminal / iTerm / VS Code), and restart it.

Other inputs:

```bash
python ugsr_live.py --save demo_recording.mp4        # also record the session (backup video)
python ugsr_live.py --source clip.mp4 --save out.mp4  # a video file
python ugsr_live.py --source photos/                  # a folder of images (any key = next)
python ugsr_live.py --zone left                       # workspace on the left
```

Keys: `q` quit · `r` refinement on/off · `u` uncertainty discs on all joints ·
`z` move workspace · `s` screenshot · `space` pause.

## What is on the screen

* **Skeleton colour = reliability.** Each joint's reliability is P(joint is accurate), meaning
  per-joint OKS > 0.5. It comes from RTMPose-s's score and SimCC spread through a logistic
  calibration fitted on COCO val2017. On the held-out half the AUROC is 0.90 and the
  calibration error is 0.6% (`models/reliability.json`). Green ≥ 80%, yellow ≥ 50%,
  red ≥ 25%, grey dashed < 25% (not trusted).
* **Uncertainty disc** (wrists; all joints with `u`). Its radius is the predicted spread,
  which contains the true joint for 90% of labelled COCO val2017 joints: 92% of visible and
  77% of occluded ones.
* **Cyan rings** mark the 3 joints per person that the learned selector sends to the
  high-resolution patch refiner. The arrow is the correction, drawn 4x longer. "kept" means
  the refiner's own gate rejected its correction. The corrections are usually a few pixels:
  on COCO the refiner gains +0.002 AP. The demo does not hide that.
* **Joint angles** (elbow, knee) are shown only when all three joints are reliable.

## Models (`models/`)

| File | What |
|---|---|
| `ugsr_pose_k3.onnx` | RTMPose-s + learned selector + patch refiner (K = 3), one graph, any number of people |
| `ugsr_pose_k0.onnx` | the same without refinement (`r` toggles) |
| `person_detector_yolox_tiny.onnx` | OpenMMLab YOLOX-tiny person detector (HumanArt), from the official RTMPose ONNX model zoo |
| `reliability.json` | the reliability calibration |

They are rebuilt from the repository with `tools/deploy/export_demo.py` and
`tools/deploy/fit_reliability.py`. Speed on a Windows laptop CPU (Intel, 720p, two people):
detection 13 ms + pose and refinement 23 ms, about 28 FPS. This is a laptop measurement,
not a Jetson.
