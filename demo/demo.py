"""Step 1 / interview demo: RTMPose-s + per-joint uncertainty + the joints chosen for refinement.

    # before training: RTMPose-s, uncertainty colours, and the K joints that WOULD be refined
    python demo/demo.py --input demo/samples --out outputs/demo
    python demo/demo.py --input webcam --show

    # after training: the same, and the selected joints are actually moved by the refiner
    python demo/demo.py --input demo/samples --checkpoint work_dirs/.../best_coco_AP_epoch_20.pth

Inputs: an image, a folder of images, a video file, or "webcam" (or a camera index).
Colours: green = confident joint, red = uncertain joint. White ring = selected for refinement
(hollow dot = RTMPose position, arrow = correction by the refiner, when trained).
"""
import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np

from _paths import START_DIR, setup, user_path  # noqa: E402

DEFAULT_CONFIG = 'configs/ugsr_rtmpose_s_coco_256x192.py'
DEFAULT_CKPT = 'checkpoints/rtmpose-s_coco_256x192.pth'
IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def parse_args():
    ap = argparse.ArgumentParser(description='UGSR-Pose demo')
    ap.add_argument('--input', default='demo/samples',
                    help='image, folder, video, "webcam" or camera index')
    ap.add_argument('--config', default=DEFAULT_CONFIG)
    ap.add_argument('--checkpoint', default=DEFAULT_CKPT)
    ap.add_argument('--k', type=int, default=3, help='joints refined per person')
    ap.add_argument('--select', default='spread', choices=['spread', 'confidence', 'random'])
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--det-thr', type=float, default=0.6, help='person detector threshold')
    ap.add_argument('--max-people', type=int, default=10)
    ap.add_argument('--no-detector', action='store_true',
                    help='treat the whole image as one person box')
    ap.add_argument('--unc-range', type=float, nargs=2, default=[2.0, 12.0],
                    help='uncertainty (pixels) mapped to green..red')
    ap.add_argument('--out', default='outputs/demo', help='output folder')
    ap.add_argument('--show', action='store_true', help='show a window (press q to quit)')
    return ap.parse_args()


class PersonDetector:
    """torchvision Faster R-CNN (MobileNetV3) person detector, weights download on first use."""

    def __init__(self, device: str, thr: float, max_people: int):
        import torch
        import torchvision
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
        self.torch = torch
        weights = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        self.model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).to(device).eval()
        self.device, self.thr, self.max_people = device, thr, max_people

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        t = self.torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(self.device)
        with self.torch.no_grad():
            out = self.model([t])[0]
        keep = (out['labels'] == 1) & (out['scores'] >= self.thr)  # COCO label 1 = person
        boxes = out['boxes'][keep][: self.max_people].cpu().numpy()
        return boxes.astype(np.float32)


def colour(u: float, lo: float, hi: float):
    """Green (certain) -> yellow -> red (uncertain), BGR."""
    t = float(np.clip((u - lo) / max(hi - lo, 1e-6), 0, 1))
    return (0, int(255 * min(1, 2 * (1 - t))), int(255 * min(1, 2 * t)))


def draw(img, results, links, unc_range, trained: bool, k: int, fps=None):
    lo, hi = unc_range
    for res in results:
        p = res.pred_instances
        kpts = np.asarray(p.keypoints)[0]
        unc = np.asarray(p.keypoint_uncertainty)[0]
        mask = np.asarray(p.refined_mask)[0].astype(bool)
        delta = np.asarray(p.refine_delta)[0]
        scale = np.asarray(res.metainfo['input_scale'], np.float32) / \
            np.asarray(res.metainfo['input_size'], np.float32)
        coarse = kpts - delta * scale
        for a, b in links:
            cv2.line(img, tuple(map(int, kpts[a])), tuple(map(int, kpts[b])),
                     (200, 200, 200), 2, cv2.LINE_AA)
        for j, (x, y) in enumerate(kpts):
            c = colour(unc[j], lo, hi)
            if mask[j]:
                cx, cy = coarse[j]
                if trained and np.hypot(*(kpts[j] - coarse[j])) > 1.0:
                    cv2.circle(img, (int(cx), int(cy)), 5, c, 1, cv2.LINE_AA)
                    cv2.arrowedLine(img, (int(cx), int(cy)), (int(x), int(y)),
                                    (255, 255, 255), 1, cv2.LINE_AA, tipLength=0.3)
                cv2.circle(img, (int(x), int(y)), 9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), 5, c, -1, cv2.LINE_AA)

    title = ('UGSR-Pose: RTMPose-s + uncertainty-guided refinement' if trained else
             'Step 1: RTMPose-s + per-joint uncertainty (refiner not trained yet)')
    lines = [title, f'white ring = {k} most uncertain joints per person'
             + (' (refined)' if trained else ' (would be refined)'),
             'green = confident   red = uncertain']
    if fps is not None:
        lines.append(f'{fps:.1f} FPS')
    y = 22
    for line in lines:
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
        y += 22
    return img


def main():
    args = parse_args()
    src = args.input
    if src not in ('webcam',) and not src.isdigit():
        src = user_path(src)
    config, ckpt = user_path(args.config), user_path(args.checkpoint)
    out_dir = Path(args.out) if os.path.isabs(args.out) else START_DIR / args.out
    setup()
    import torch
    from mmpose.apis import inference_topdown, init_model

    if not Path(ckpt).exists():
        raise SystemExit(f'{ckpt} not found. Run: python tools/download_data.py --weights-only')
    device = args.device if torch.cuda.is_available() else 'cpu'
    model = init_model(config, ckpt, device=device)
    model.test_cfg['refine_k'] = args.k
    model.test_cfg['select'] = args.select
    model.test_cfg['flip_test'] = False  # real-time path
    trained = any(n.startswith('head.refiner') for n in
                  torch.load(ckpt, map_location='cpu', weights_only=False)
                  .get('state_dict', {}))
    links = model.dataset_meta['skeleton_links']
    detector = None if args.no_detector else PersonDetector(device, args.det_thr,
                                                             args.max_people)
    out_dir.mkdir(parents=True, exist_ok=True)

    def process(frame):
        boxes = None if detector is None else detector(frame)
        if boxes is not None and len(boxes) == 0:
            return []
        return inference_topdown(model, frame, boxes, bbox_format='xyxy')

    is_stream = src == 'webcam' or src.isdigit() or Path(src).suffix.lower() in {
        '.mp4', '.avi', '.mov', '.mkv'}
    if is_stream:
        cap = cv2.VideoCapture(0 if src == 'webcam' else (int(src) if src.isdigit() else src))
        if not cap.isOpened():
            raise SystemExit(f'Cannot open {src}')
        writer, fps, t_prev = None, None, time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            results = process(frame)
            now = time.time()
            fps = 1.0 / max(now - t_prev, 1e-6) if fps is None else \
                0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            vis = draw(frame, results, links, args.unc_range, trained, args.k, fps)
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(str(out_dir / 'demo.mp4'),
                                         cv2.VideoWriter_fourcc(*'mp4v'), 25, (w, h))
            writer.write(vis)
            if args.show:
                cv2.imshow('UGSR-Pose', vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        cap.release()
        if writer is not None:
            writer.release()
            print(f'Saved {out_dir / "demo.mp4"}')
        cv2.destroyAllWindows()
        return

    p = Path(src)
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
    if not files:
        raise SystemExit(f'No images found in {p}. Put a few photos of people there, or use '
                         '--input path/to/image.jpg')
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f'skip {f} (cannot read)')
            continue
        results = process(img)
        vis = draw(img.copy(), results, links, args.unc_range, trained, args.k)
        out_path = out_dir / f'{f.stem}_ugsr.jpg'
        cv2.imwrite(str(out_path), vis)
        print(f'{f.name}: {len(results)} people -> {out_path}')
        if args.show:
            cv2.imshow('UGSR-Pose', vis)
            cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
