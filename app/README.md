# UGSR-Pose live demo (macOS / Windows / Linux, CPU only)

One pose model (RTMPose-s with uncertainty, learned joint selector and patch refiner) and
**four applications** on top of it. Switch between them live with the keys `1`–`4`. Each one
shows its decision next to the decision of a **naive system that ignores uncertainty**. The
naive line turns yellow whenever the two disagree.

| Key | Application | Decision | What the uncertainty changes |
|---|---|---|---|
| `1` | **Human–robot collaboration** | GO / SLOW / STOP for a robot workspace | A hidden or uncertain hand near the robot gives SLOW instead of GO |
| `2` | **Home rehabilitation coach** | Joint angle with a 90% error bar, repetition counter, best range of motion. Exercises: arm raise, elbow curl, squat (`e` switches) | An angle is shown and a repetition counted only when the joints are reliable. Otherwise it says "can't see your elbow: step back" instead of giving wrong numbers. |
| `3` | **Elderly care monitor** | Standing / sitting / bending / lying, a 60-second timeline, fall alert when standing or sitting turns into lying within about 1 s | A partly hidden body (blanket, furniture) gives PLEASE CHECK, not a false alarm and not a silent OK |
| `4` | **Workplace ergonomics** | Posture risk LOW / MEDIUM / HIGH from upper arms, trunk and neck, in the spirit of RULA, and the time at each level | Each score is computed on 256 plausible poses. A body part that can't be seen gives "AT LEAST MEDIUM" or "INCOMPLETE" instead of a falsely reassuring LOW. |

Each error bar comes from the model's own calibrated spread. The app draws 256 plausible poses
from it and reports the 5–95% range of the measured angle.

**These are demonstrations, not validated medical or safety products.** The pose model is
trained on COCO (everyday photos), and none of the applications was tested with patients,
residents or workers.

### Showing it to an audience (about 4 minutes)

| Mode | What to do | What to point out |
|---|---|---|
| `1` robot | Move your hand into the red box, then hide it behind your back while close to the box | STOP; then SLOW while the naive monitor says GO |
| `2` coach | Arm raise: raise and lower one arm 3 times, then once with the arm out of the frame | Angle ± error bar, 3 repetitions; out of frame: CAN'T MEASURE, not a wrong count |
| `2` coach, `e` | Elbow curl while seated | Works at a desk; the elbow angle follows your arm |
| `3` care | Stand up and sit down; then cover your legs with the desk or a coat | The timeline changes colour; hidden hips give PLEASE CHECK |
| `3` care | Fall: play a recording (below) | FALL DETECTED; compare with the naive box-shape rule |
| `4` ergo | Stand sideways, bend forward and lift both arms above shoulder height | LOW → HIGH; each part's angle ± error |

To show a fall without falling: at home, sit on your bed and drop sideways onto the pillow
within one second. Record it with `python ugsr_live.py --mode care --save fall_demo.mp4`
and play it back with `python ugsr_live.py --mode care --source fall_demo.mp4`.

## Run on a MacBook (Apple Silicon or Intel)

From a fresh clone, one command:

```bash
git clone https://github.com/tarequejosh/UGSR-Pose.git
cd UGSR-Pose
bash app/run_mac.sh
```

The first run takes a minute or two. It creates `app/.venv`, installs numpy, OpenCV and
onnxruntime (no PyTorch needed), and downloads the models (60 MB) from the GitHub release
`v0.2.0`. The models are not stored in git. After that it starts in a few seconds.

To do the same by hand:

```bash
cd app
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python ugsr_live.py
```

**If it does not work**

| Symptom | Fix |
|---|---|
| `Cannot read from camera 0` | System Settings → Privacy & Security → Camera: switch on your terminal app (Terminal, iTerm or VS Code). Then quit the terminal completely (Cmd+Q), reopen it and run again. macOS only applies the permission after a restart of the app. |
| The wrong camera opens (your iPhone) | Continuity Camera may take index 0. Run `python ugsr_live.py --list-cameras` (or `bash app/run_mac.sh --list-cameras`), then `--source 1`. |
| Camera busy / black | Close Zoom, Teams, FaceTime, Photo Booth. |
| `pip install` fails | Your Python is too old or too new for onnxruntime. `brew install python@3.12`, then `rm -rf app/.venv && bash app/run_mac.sh`. |
| `CERTIFICATE_VERIFY_FAILED` | Handled: the app falls back to `curl`. Or run *Install Certificates.command* in your Python folder. |
| Keys do nothing | Click on the video window first, then press the key. |
| No download possible | Download `ugsr_live_demo.zip` from the GitHub release page and copy its `models/*.onnx` into `app/models/`. |

Other inputs:

```bash
python ugsr_live.py --save demo_recording.mp4        # also record the session (backup video)
python ugsr_live.py --source clip.mp4 --save out.mp4  # a video file
python ugsr_live.py --source photos/                  # a folder of images (any key = next)
python ugsr_live.py --zone left                       # workspace on the left
```

Start in an application with `--mode robot|coach|care|ergo` (coach: `--exercise 0|1|2`).

Keys: `1`–`4` application · `e` next exercise (coach) · `c` reset (coach, care, ergo) ·
`q` quit · `r` refinement on/off · `u` uncertainty discs on all joints ·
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
