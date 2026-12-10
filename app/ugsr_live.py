"""UGSR-Pose live: uncertainty-aware pose estimation, four applications, one model.

Runs on a laptop CPU (macOS, Windows, Linux) with only numpy, OpenCV and onnxruntime.

    python ugsr_live.py                          # webcam (models download on first run)
    python ugsr_live.py --mode coach             # start in another application
    python ugsr_live.py --list-cameras           # which camera index is which
    python ugsr_live.py --source 1               # another camera (e.g. if 0 is an iPhone)
    python ugsr_live.py --source clip.mp4 --save out.mp4
    python ugsr_live.py --source photos/         # a folder of images (any key = next)

Applications (keys 1-4), each next to the decision of a naive system that ignores uncertainty:
  1 robot   human-robot collaboration: GO / SLOW / STOP near a robot workspace
  2 coach   home rehabilitation: joint angles with 90% error bars, repetition counter
  3 care    elderly care: standing / sitting / bending / lying, fall alert, "please check"
  4 ergo    workplace ergonomics: posture risk in the spirit of RULA, with uncertainty

On every person: skeleton coloured by calibrated joint reliability P(accurate), the K = 3
joints refined by the learned selector + patch refiner (cyan rings), and uncertainty discs
that contain the true joint for 90% of labelled COCO val2017 joints.

These are demonstrations, not validated medical or safety products: the pose model is
trained on COCO (everyday photos).

Keys: 1-4 application | r refinement on/off | u discs on all joints | s screenshot |
      space pause | q / Esc quit | robot: z move workspace | coach: e next exercise, c reset |
      care: c clear alert | ergo: c reset timer
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from applications import (CYAN, DISC, FONT, GREY, MODES, WHITE, WRISTS, YELLOW, CareMode,
                          CoachMode, ErgoMode, RobotMode, rel_colour, text)

HERE = Path(__file__).resolve().parent
MODELS = HERE / 'models'
MODEL_FILES = ('person_detector_yolox_tiny.onnx', 'ugsr_pose_k3.onnx', 'ugsr_pose_k0.onnx')
RELEASE_ZIP = 'https://github.com/tarequejosh/UGSR-Pose/releases/download/v0.2.0/ugsr_live_demo.zip'
RELEASE_SHA256 = '5d871492f97e6f745eb5cda491a95da7e470d1a9244d861e22b0c2d1fb70c6f0'


def ensure_models():
    """The ONNX models are not in git (60 MB): fetch them from the GitHub release once."""
    missing = [f for f in MODEL_FILES if not (MODELS / f).exists()]
    if not missing:
        return
    print(f'First run: downloading the models (60 MB) from\n  {RELEASE_ZIP}', flush=True)
    tmp = MODELS / '_models_download.zip'
    try:
        def hook(n, bs, total):
            if total > 0 and n % 50 == 0:
                print(f'\r  {min(n * bs / total, 1) * 100:5.1f}%', end='', flush=True)
        urllib.request.urlretrieve(RELEASE_ZIP, tmp, hook)
        print()
    except Exception as e:  # python.org builds on macOS often have no SSL certificates
        print(f'\n  Python download failed ({e}); trying curl ...', flush=True)
        if subprocess.call(['curl', '-fL', '--progress-bar', '-o', str(tmp), RELEASE_ZIP]) != 0:
            tmp.unlink(missing_ok=True)
            raise SystemExit('Could not download the models. Download ugsr_live_demo.zip from the '
                             'GitHub release page (v0.2.0) and copy its models/*.onnx into '
                             f'{MODELS}')
    h = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if h != RELEASE_SHA256:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f'Downloaded file is corrupt (sha256 {h}); please run again.')
    with zipfile.ZipFile(tmp) as z:
        for f in missing:
            part = MODELS / (f + '.part')
            part.write_bytes(z.read('ugsr_live/models/' + f))
            part.replace(MODELS / f)
    tmp.unlink()
    print('  models ready.', flush=True)


def camera_hint(idx):
    if sys.platform == 'darwin':
        return (f'Cannot read from camera {idx}.\n'
                '  1. System Settings > Privacy & Security > Camera: switch ON your terminal app\n'
                '     (Terminal, iTerm or VS Code), then QUIT the terminal completely (Cmd+Q),\n'
                '     reopen it and run again.\n'
                '  2. If an iPhone is nearby, Continuity Camera may take index 0: run\n'
                '     python ugsr_live.py --list-cameras   and then   --source 1\n'
                '  3. Close other apps using the camera (Zoom, Teams, FaceTime, Photo Booth).')
    return f'Cannot read from camera {idx} (is another app using it? try --source 1)'


def open_camera(idx, wait=8.0):
    """Open a webcam; on macOS the first frames can be empty while the camera starts."""
    backend = cv2.CAP_AVFOUNDATION if sys.platform == 'darwin' else cv2.CAP_ANY
    cap = cv2.VideoCapture(idx, backend)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    t = time.time()
    while time.time() - t < wait:
        ok, f = cap.read()
        if ok and f is not None and f.size:
            return cap
        time.sleep(0.1)
    cap.release()
    return None


def list_cameras(n=5):
    for i in range(n):
        cap = open_camera(i, wait=3.0)
        if cap is None:
            print(f'camera {i}: not available')
            continue
        ok, f = cap.read()
        print(f'camera {i}: {f.shape[1]}x{f.shape[0]}' if ok else f'camera {i}: opens, no frames')
        cap.release()


def session(path, providers):
    so = ort.SessionOptions()
    # several sessions take turns: spinning worker threads would steal each other's CPU
    so.add_session_config_entry('session.intra_op.allow_spinning', '0')
    return ort.InferenceSession(str(path), sess_options=so, providers=providers)
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
            (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5),
            (4, 6)]
PANEL_W = 400


class Detector:
    """YOLOX-tiny person detector (OpenMMLab, HumanArt), ONNX with NMS inside."""

    def __init__(self, path, providers):
        self.sess = session(path, providers)
        self.size = 416

    def __call__(self, bgr, thr=0.5, max_people=3):
        h, w = bgr.shape[:2]
        r = min(self.size / h, self.size / w)
        img = np.full((self.size, self.size, 3), 114, np.uint8)
        img[:int(h * r), :int(w * r)] = cv2.resize(bgr, (int(w * r), int(h * r)))
        dets = self.sess.run(None, {'input': img.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        dets = dets[dets[:, 4] > thr]
        boxes = dets[:, :4] / r
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        boxes = boxes[np.argsort(-area)][:max_people]
        return np.clip(boxes, 0, [w, h, w, h]).astype(np.float32)


class UGSRPose:
    """RTMPose-s + learned joint selector + high-resolution patch refiner (one ONNX graph)."""

    def __init__(self, path_k3, path_k0, providers):
        self.k3 = session(path_k3, providers)
        self.k0 = session(path_k0, providers)
        rel = json.load(open(MODELS / 'reliability.json'))
        self.coef, self.bias = np.array(rel['coef']), rel['intercept']

    @staticmethod
    def box_to_cs(boxes):
        """MMPose convention: box centre, 1.25 x box size, aspect 3:4 (w:h)."""
        ctr = (boxes[:, :2] + boxes[:, 2:]) / 2
        wh = (boxes[:, 2:] - boxes[:, :2]) * 1.25
        w = np.maximum(wh[:, 0], wh[:, 1] * 0.75)
        return ctr.astype(np.float32), np.stack([w, w / 0.75], 1).astype(np.float32)

    def __call__(self, rgb, boxes, refine=True):
        ctr, scl = self.box_to_cs(boxes)
        frame = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
        sess = self.k3 if refine else self.k0
        kp, score, spread, coarse, sel, kept, ref_unc = sess.run(
            None, {'frame': frame, 'center': ctr, 'scale': scl})
        z = self.coef[0] * score + self.coef[1] * np.log(spread / scl[:, 1:2] + 1e-6) + self.bias
        rel = 1 / (1 + np.exp(-z))
        return dict(kp=kp, score=score, spread=spread, coarse=coarse, sel=sel, kept=kept,
                    ref_unc=ref_unc, rel=rel, refine=refine, box=boxes)


def draw_person(img, out, p, show_all_discs):
    kp, rel, spr = out['kp'][p], out['rel'][p], out['spread'][p]
    for a, b in SKELETON:
        r = min(rel[a], rel[b])
        pa, pb = tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b])
        if r < 0.25:
            for t in np.linspace(0, 1, 8)[::2]:  # dashed: not trusted
                q0 = kp[a] + (kp[b] - kp[a]) * t
                q1 = kp[a] + (kp[b] - kp[a]) * min(t + 1 / 7, 1)
                cv2.line(img, tuple(int(v) for v in q0), tuple(int(v) for v in q1), GREY, 1,
                         cv2.LINE_AA)
        else:
            cv2.line(img, pa, pb, rel_colour(r), 2, cv2.LINE_AA)
    for j in range(17):
        c = tuple(int(v) for v in kp[j])
        if show_all_discs or j in WRISTS:
            cv2.circle(img, c, max(int(DISC * spr[j]), 3), rel_colour(rel[j]), 1, cv2.LINE_AA)
        if rel[j] >= 0.25:
            cv2.circle(img, c, 4, rel_colour(rel[j]), -1, cv2.LINE_AA)
        else:
            cv2.circle(img, c, 4, GREY, 1, cv2.LINE_AA)
    if out['refine']:
        for i, j in enumerate(out['sel'][p]):
            c0, c1 = out['coarse'][p, j], kp[j]
            ok = out['kept'][p, i] > 0.5
            cv2.circle(img, tuple(int(v) for v in c1), 10, CYAN if ok else GREY, 2, cv2.LINE_AA)
            if ok:
                tip = c0 + 4 * (c1 - c0)
                cv2.arrowedLine(img, tuple(int(v) for v in c0), tuple(int(v) for v in tip), CYAN,
                                1, cv2.LINE_AA, tipLength=0.3)


def draw_panel(h, out, mode, modes, timing, state, colour, why, naive, refine):
    pan = np.full((max(h, 720), PANEL_W, 3), 32, np.uint8)
    y = 28
    text(pan, 'UGSR-Pose  live', (14, y), 0.7, WHITE, 2)
    text(pan, 'uncertainty-aware pose', (220, y), 0.42, GREY)
    y += 14
    x = 12
    for m in modes:  # mode tabs: press 1-4
        lab = f'{m.key} {m.name}'
        (tw, _), _ = cv2.getTextSize(lab, FONT, 0.45, 1)
        on = m is mode
        cv2.rectangle(pan, (x, y), (x + tw + 12, y + 22), (200, 200, 200) if on else (70, 70, 70),
                      -1 if on else 1)
        text(pan, lab, (x + 6, y + 16), 0.45, (20, 20, 20) if on else (190, 190, 190))
        x += tw + 18
    y += 46
    text(pan, mode.title, (14, y), 0.62, WHITE, 2)
    y += 20
    fps = f'{timing["fps"]:4.1f} FPS  ' if timing['fps'] else ''
    text(pan, f'{fps}det {timing["det"]:4.1f} ms  pose {timing["pose"]:4.1f} ms  '
              f'refine {"ON" if refine else "OFF"}', (14, y), 0.42, CYAN if refine else GREY)
    y += 12
    lines = wrap(why, 54)[:2]
    bh = 44 + 17 * len(lines)
    cv2.rectangle(pan, (12, y), (PANEL_W - 12, y + bh), colour, -1)
    (tw, _), _ = cv2.getTextSize(state, FONT, 0.85, 2)
    text(pan, state, (22, y + 32), 0.85 if tw < PANEL_W - 50 else 0.62, WHITE, 2)
    for i, ln in enumerate(lines):
        text(pan, ln, (22, y + 52 + 17 * i), 0.42, WHITE)
    y += bh + 20
    text(pan, f'naive (ignores uncertainty): {naive}'[:62], (14, y), 0.42,
         YELLOW if mode.disagree else GREY)
    y += 26
    if out is None or not len(out['kp']):
        text(pan, 'no person detected', (14, y + 10), 0.55, GREY)
    else:
        mode.draw_body(pan, y, out)
    text(pan, 'keys: 1-4 application | r refine | u discs | s screenshot | q quit',
         (14, pan.shape[0] - 28), 0.36, GREY)
    text(pan, f'      {mode.keys_help} | space pause', (14, pan.shape[0] - 12), 0.36, GREY)
    return pan


def wrap(s, n):
    words, lines, cur = s.split(), [], ''
    for wd in words:
        if len(cur) + len(wd) + 1 > n and cur:
            lines.append(cur)
            cur = wd
        else:
            cur = f'{cur} {wd}'.strip()
    return lines + [cur] if cur else lines


def frames(source):
    """Yield (frame, still, name, t): t in seconds (real time for a webcam, video time for files)."""
    p = Path(str(source))
    if p.is_dir() or p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'):
        files = sorted(f for f in (p.iterdir() if p.is_dir() else [p])
                       if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'))
        for i, f in enumerate(files):
            yield cv2.imread(str(f)), True, f.stem, float(i)
        return
    webcam = str(source).isdigit()
    if webcam:
        cap = open_camera(int(source))
        if cap is None:
            raise SystemExit(camera_hint(source))
        fps = None
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise SystemExit(f'cannot open {source}')
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fails, n, t0 = 0, 0, time.monotonic()
    while True:
        ok, f = cap.read()
        if not ok or f is None:
            fails += 1
            if not webcam or fails > 50:  # a webcam may drop a frame now and then
                break
            time.sleep(0.02)
            continue
        fails = 0
        t = time.monotonic() - t0 if webcam else n / fps
        n += 1
        yield (cv2.flip(f, 1) if webcam else f), False, None, t
    cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--source', default='0', help='webcam index, video file, image or folder')
    ap.add_argument('--mode', default='robot', choices=[m.name for m in MODES],
                    help='application to start with (switch live with keys 1-4)')
    ap.add_argument('--exercise', type=int, default=0, help='coach: 0 arm raise, 1 elbow curl, 2 squat')
    ap.add_argument('--save', default=None, help='write the annotated output (video or folder)')
    ap.add_argument('--no-display', action='store_true')
    ap.add_argument('--max-width', type=int, default=1280)
    ap.add_argument('--zone', default='right', choices=['right', 'left'])
    ap.add_argument('--coreml', action='store_true', help='try the CoreML provider (macOS)')
    ap.add_argument('--list-cameras', action='store_true', help='probe camera indices 0-4 and exit')
    args = ap.parse_args()
    if args.list_cameras:
        return list_cameras()
    ensure_models()
    prov = (['CoreMLExecutionProvider'] if args.coreml else []) + ['CPUExecutionProvider']
    det = Detector(MODELS / 'person_detector_yolox_tiny.onnx', prov)
    pose = UGSRPose(MODELS / 'ugsr_pose_k3.onnx', MODELS / 'ugsr_pose_k0.onnx', prov)
    warm = np.full((720, 1280, 3), 114, np.uint8)  # first ONNX runs are slow: warm up
    for _ in range(2):
        det(warm)
        for r in (True, False):
            pose(warm, np.array([[400, 100, 700, 650]], np.float32), r)
    modes = [RobotMode(args.zone), CoachMode(args.exercise), CareMode(), ErgoMode()]
    mode = next(m for m in modes if m.name == args.mode)
    refine, discs, paused = True, False, False
    writer, fps, shot = None, 0.0, 0
    win = 'UGSR-Pose live (q to quit)'
    if not args.no_display:  # resizable window: a 13-inch MacBook screen is ~1470 points wide
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    sized = False
    print('Running. Click the video window, then: 1 robot | 2 coach | 3 care | 4 ergo | '
          'r refinement | u discs | s screenshot | space pause | q quit', flush=True)
    for bgr, still, stem, t in frames(args.source):
        if bgr is None:
            continue
        if bgr.shape[1] > args.max_width:
            s = args.max_width / bgr.shape[1]
            bgr = cv2.resize(bgr, None, fx=s, fy=s)
        h, w = bgr.shape[:2]
        t0 = time.perf_counter()
        boxes = det(bgr)
        t1 = time.perf_counter()
        out = pose(bgr[:, :, ::-1], boxes, refine) if len(boxes) else None
        t2 = time.perf_counter()
        fps = 1 / (t2 - t0) if fps == 0 else 0.9 * fps + 0.1 / (t2 - t0)
        if still:
            for m in modes:  # unrelated photos: no history between them
                if hasattr(m, 'reset'):
                    m.reset()
        state, colour, why, naive = mode.update(out, bgr.shape, t)
        vis = bgr.copy()
        if mode.name == 'robot':  # the workspace goes under the skeleton, labels go over it
            mode.draw_scene(vis, out)
        if out is not None:
            for p in range(len(out['kp'])):
                draw_person(vis, out, p, discs)
        if mode.name != 'robot':
            mode.draw_scene(vis, out)
        timing = dict(fps=0 if still else fps, det=(t1 - t0) * 1000, pose=(t2 - t1) * 1000)
        pan = draw_panel(h, out, mode, modes, timing, state, colour, why, naive, refine)
        canvas = np.zeros((pan.shape[0], w + PANEL_W, 3), np.uint8)
        canvas[:h, :w] = vis
        canvas[:, w:] = pan
        if args.save:
            if still:
                Path(args.save).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(args.save) / f'{stem}_{mode.name}.jpg'), canvas)
            else:
                if writer is None:
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*'mp4v'), 20,
                                             (canvas.shape[1], canvas.shape[0]))
                writer.write(canvas)
        if args.no_display:
            continue
        if not sized:
            s = min(1.0, 1360 / canvas.shape[1], 820 / canvas.shape[0])
            cv2.resizeWindow(win, int(canvas.shape[1] * s), int(canvas.shape[0] * s))
            sized = True
        cv2.imshow(win, canvas)
        while True:
            k = cv2.waitKey(0 if still else 1) & 0xFF
            if k in (ord('q'), 27):
                if writer:
                    writer.release()
                return
            if k in (ord('1'), ord('2'), ord('3'), ord('4')):
                mode = modes[k - ord('1')]
            elif k == ord('r'):
                refine = not refine
            elif k == ord('u'):
                discs = not discs
            elif k == ord('s'):
                shot += 1
                cv2.imwrite(f'ugsr_screenshot_{shot}.jpg', canvas)
                print(f'saved ugsr_screenshot_{shot}.jpg')
            elif k == ord(' '):
                paused = not paused
            elif k != 255:
                mode.key_press(k)
            if still or not paused:
                break
    if writer:
        writer.release()


if __name__ == '__main__':
    main()
