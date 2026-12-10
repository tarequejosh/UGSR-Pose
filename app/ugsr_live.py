"""UGSR-Pose live demo: uncertainty-aware pose estimation for human-robot collaboration.

Runs on a laptop CPU (macOS, Windows, Linux) with only numpy, OpenCV and onnxruntime.

    python ugsr_live.py                          # webcam (models download on first run)
    python ugsr_live.py --list-cameras           # which camera index is which
    python ugsr_live.py --source 1               # another camera (e.g. if 0 is an iPhone)
    python ugsr_live.py --source clip.mp4 --save out.mp4
    python ugsr_live.py --source photos/         # a folder of images (any key = next)

What it shows
  * skeleton coloured by per-joint reliability, P(joint accurate), calibrated on COCO val2017
  * the K = 3 joints per person that the learned selector sends to the high-resolution patch
    refiner (cyan rings; the arrow is the correction, drawn 4x longer than it is)
  * an uncertainty disc around each wrist: the predicted spread, which contains the true
    joint for 90% of labelled COCO val2017 joints (calibrated, see README)
  * a robot workspace (red box). Robot state:
        STOP  a reliable wrist is inside the workspace
        SLOW  a wrist's uncertainty disc reaches the workspace, or a wrist cannot be
              seen while the person is close to it
        GO    otherwise
    next to the decision a naive monitor would take from the joint position alone.

Keys: q / Esc quit | r refinement on/off | u uncertainty discs on all joints |
      z move workspace left/right | s screenshot | space pause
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

HERE = Path(__file__).resolve().parent
DISC = 1.0  # disc radius = DISC x spread: contains the true joint for 90% of labelled COCO joints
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
NAMES = ['nose', 'L eye', 'R eye', 'L ear', 'R ear', 'L shoulder', 'R shoulder', 'L elbow',
         'R elbow', 'L wrist', 'R wrist', 'L hip', 'R hip', 'L knee', 'R knee', 'L ankle',
         'R ankle']
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
            (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5),
            (4, 6)]
WRISTS = (9, 10)
PANEL_W = 380
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, YELLOW, RED, GREY, CYAN, WHITE = ((80, 200, 80), (0, 210, 255), (60, 60, 230),
                                         (150, 150, 150), (255, 220, 0), (255, 255, 255))
STATE_COL = {'GO': (60, 170, 60), 'SLOW': (0, 170, 255), 'STOP': (40, 40, 220)}


def rel_colour(p):
    return GREEN if p >= 0.8 else YELLOW if p >= 0.5 else RED if p >= 0.25 else GREY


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
        return np.clip(boxes, 0, [w, h, w, h])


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
                    ref_unc=ref_unc, rel=rel, refine=refine)


def angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def dist_to_rect(p, rect):
    x0, y0, x1, y1 = rect
    dx = max(x0 - p[0], 0, p[0] - x1)
    dy = max(y0 - p[1], 0, p[1] - y1)
    return float(np.hypot(dx, dy))


def robot_state(out, rect, near_px):
    """Uncertainty-aware decision, the naive decision, and the reason."""
    state, naive, why = 'GO', 'GO', 'workspace clear'
    rank = {'GO': 0, 'SLOW': 1, 'STOP': 2}
    for p in range(len(out['kp'])):
        kp, rel, spr = out['kp'][p], out['rel'][p], out['spread'][p]
        person_near = min(dist_to_rect(kp[j], rect) for j in range(17) if rel[j] >= 0.5) \
            if (rel >= 0.5).any() else 1e9
        for j in WRISTS:
            d = dist_to_rect(kp[j], rect)
            if d == 0 and rank[naive] < 2:
                naive = 'STOP'
            r = DISC * spr[j]
            if rel[j] >= 0.5 and d == 0:
                s, w = 'STOP', f'{NAMES[j]} inside workspace'
            elif rel[j] >= 0.25 and d <= r:
                s, w = 'SLOW', f'{NAMES[j]} uncertain, may reach workspace'
            elif rel[j] < 0.25 and person_near < near_px:
                s, w = 'SLOW', f'{NAMES[j]} not visible near robot'
            else:
                continue
            if rank[s] > rank[state]:
                state, why = s, w
    if rank[naive] > rank[state]:  # uncertainty may only add caution, never remove it
        state, why = naive, 'wrist position inside workspace'
    return state, naive, why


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


def text(img, s, org, scale=0.5, col=WHITE, th=1):
    cv2.putText(img, s, org, FONT, scale, col, th, cv2.LINE_AA)


def draw_panel(h, out, timing, state, naive, why, refine):
    pan = np.full((max(h, 640), PANEL_W, 3), 32, np.uint8)
    y = 28
    text(pan, 'UGSR-Pose  live', (14, y), 0.7, WHITE, 2)
    y += 22
    text(pan, 'RTMPose-s + learned selector + patch refiner', (14, y), 0.42, GREY)
    y += 18
    text(pan, f'refinement: {"ON (K=3 joints/person)" if refine else "OFF (RTMPose-s only)"}',
         (14, y), 0.45, CYAN if refine else GREY)
    y += 20
    fps = f'{timing["fps"]:5.1f} FPS   ' if timing['fps'] else ''
    text(pan, f'{fps}detect {timing["det"]:4.1f} ms   pose+refine {timing["pose"]:4.1f} ms',
         (14, y), 0.45)
    y += 16
    cv2.rectangle(pan, (12, y), (PANEL_W - 12, y + 58), STATE_COL[state], -1)
    text(pan, f'ROBOT: {state}', (22, y + 30), 0.9, WHITE, 2)
    text(pan, why, (22, y + 50), 0.42, WHITE)
    y += 76
    text(pan, f'naive monitor (position only): {naive}', (14, y), 0.45,
         WHITE if naive == state else YELLOW)
    y += 22
    if out is None or not len(out['kp']):
        text(pan, 'no person detected', (14, y + 10), 0.55, GREY)
        return pan
    p = 0
    text(pan, f'person 1 of {len(out["kp"])}: joint reliability P(accurate)', (14, y), 0.45)
    y += 8
    sel = set(out['sel'][p].tolist()) if refine else set()
    for j in range(17):
        y += 17
        r = float(out['rel'][p, j])
        text(pan, NAMES[j], (14, y), 0.42, CYAN if j in sel else WHITE)
        x0 = 112
        cv2.rectangle(pan, (x0, y - 10), (x0 + 170, y), (60, 60, 60), -1)
        cv2.rectangle(pan, (x0, y - 10), (x0 + int(170 * r), y), rel_colour(r), -1)
        text(pan, f'{r * 100:3.0f}%', (x0 + 176, y), 0.42)
        if j in sel:
            i = out['sel'][p].tolist().index(j)
            d = np.linalg.norm(out['kp'][p, j] - out['coarse'][p, j])
            text(pan, f'{d:3.1f}px' if out['kept'][p, i] > 0.5 else 'kept', (x0 + 222, y), 0.4, CYAN)
    y += 24
    kp, rel = out['kp'][p], out['rel'][p]
    for nm, (a, b, c) in [('L elbow', (5, 7, 9)), ('R elbow', (6, 8, 10)),
                          ('L knee', (11, 13, 15)), ('R knee', (12, 14, 16))]:
        ok = min(rel[a], rel[b], rel[c]) >= 0.5
        s = f'{angle(kp[a], kp[b], kp[c]):5.0f} deg' if ok else '  unreliable'
        text(pan, f'{nm} angle: {s}', (14, y), 0.42, WHITE if ok else GREY)
        y += 16
    y += 6
    text(pan, 'cyan = refined joints (arrow 4x)   disc = 90% region', (14, y), 0.38, GREY)
    y += 14
    text(pan, 'grey dashed = not trusted (P < 25%)', (14, y), 0.38, GREY)
    return pan


def frames(source):
    p = Path(str(source))
    if p.is_dir() or p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'):
        files = sorted(f for f in (p.iterdir() if p.is_dir() else [p])
                       if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'))
        for f in files:
            yield cv2.imread(str(f)), True, f.stem
        return
    webcam = str(source).isdigit()
    if webcam:
        cap = open_camera(int(source))
        if cap is None:
            raise SystemExit(camera_hint(source))
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise SystemExit(f'cannot open {source}')
    fails = 0
    while True:
        ok, f = cap.read()
        if not ok or f is None:
            fails += 1
            if not webcam or fails > 50:  # a webcam may drop a frame now and then
                break
            time.sleep(0.02)
            continue
        fails = 0
        yield (cv2.flip(f, 1) if webcam else f), False, None
    cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--source', default='0', help='webcam index, video file, image or folder')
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
    refine, discs, zone, paused = True, False, args.zone, False
    writer, fps, shot = None, 0.0, 0
    win = 'UGSR-Pose live (q to quit)'
    if not args.no_display:  # resizable window: a 13-inch MacBook screen is ~1470 points wide
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    sized = False
    print('Running. Click the video window, then: q quit | r refinement | u discs | '
          'z move workspace | s screenshot | space pause', flush=True)
    for bgr, still, stem in frames(args.source):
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
        rect = (int(w * 0.70), int(h * 0.15), w - 8, int(h * 0.85)) if zone == 'right' else \
            (8, int(h * 0.15), int(w * 0.30), int(h * 0.85))
        state, naive, why = robot_state(out, rect, near_px=0.15 * w) if out else ('GO', 'GO', 'workspace clear')
        vis = bgr.copy()
        ov = vis.copy()
        cv2.rectangle(ov, rect[:2], rect[2:], (40, 40, 200), -1)
        vis = cv2.addWeighted(ov, 0.18, vis, 0.82, 0)
        cv2.rectangle(vis, rect[:2], rect[2:], (40, 40, 220), 2)
        cv2.rectangle(vis, rect[:2], (rect[0] + 190, rect[1] + 30), (40, 40, 220), -1)
        text(vis, 'ROBOT WORKSPACE', (rect[0] + 8, rect[1] + 21), 0.55, WHITE, 2)
        if out is not None:
            for p in range(len(out['kp'])):
                draw_person(vis, out, p, discs)
        timing = dict(fps=0 if still else fps, det=(t1 - t0) * 1000, pose=(t2 - t1) * 1000)
        canvas = np.zeros((max(h, 640), w + PANEL_W, 3), np.uint8)
        canvas[:h, :w] = vis
        canvas[:, w:] = draw_panel(h, out, timing, state, naive, why, refine)
        if args.save:
            if still:
                Path(args.save).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(args.save) / f'{stem}_ugsr.jpg'), canvas)
            else:
                if writer is None:
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*'mp4v'), 20,
                                             (canvas.shape[1], canvas.shape[0]))
                writer.write(canvas)
        if args.no_display:
            continue
        if not sized:
            s = min(1.0, 1360 / canvas.shape[1])
            cv2.resizeWindow(win, int(canvas.shape[1] * s), int(canvas.shape[0] * s))
            sized = True
        cv2.imshow(win, canvas)
        while True:
            k = cv2.waitKey(0 if still else 1) & 0xFF
            if k in (ord('q'), 27):
                if writer:
                    writer.release()
                return
            if k == ord('r'):
                refine = not refine
            elif k == ord('u'):
                discs = not discs
            elif k == ord('z'):
                zone = 'left' if zone == 'right' else 'right'
            elif k == ord('s'):
                shot += 1
                cv2.imwrite(f'ugsr_screenshot_{shot}.jpg', canvas)
                print(f'saved ugsr_screenshot_{shot}.jpg')
            elif k == ord(' '):
                paused = not paused
            if still or not paused:
                break
    if writer:
        writer.release()


if __name__ == '__main__':
    main()
