"""Person boxes for COCO val2017 from a public detector (torchvision Faster R-CNN R50-FPN v2,
COCO weights from pytorch.org), written as a COCO detection-results JSON that MMPose's
CocoDataset reads through ``bbox_file``. Used for the detector-box evaluation (the usual
top-down protocol); the main analysis uses ground-truth boxes to isolate keypoint accuracy.

    python tools/analysis/detect_persons.py --out data/coco/person_detection_results/frcnn_val2017.json
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', default='data/coco/annotations/person_keypoints_val2017.json')
    ap.add_argument('--img-dir', default='data/coco/val2017')
    ap.add_argument('--out', default='data/coco/person_detection_results/frcnn_val2017.json')
    ap.add_argument('--score-thr', type=float, default=0.05)
    args = ap.parse_args()
    os.chdir(ROOT)
    import torch
    import torchvision
    from torchvision.io import ImageReadMode, read_image

    w = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
        weights=w, box_score_thresh=args.score_thr).cuda().eval()
    images = json.load(open(args.ann))['images']
    out = []
    with torch.no_grad():
        for i, im in enumerate(images):
            x = read_image(os.path.join(args.img_dir, im['file_name']), ImageReadMode.RGB)
            det = model([x.cuda().float() / 255.0])[0]
            keep = det['labels'] == 1  # person
            for b, s in zip(det['boxes'][keep].tolist(), det['scores'][keep].tolist()):
                out.append(dict(image_id=im['id'], category_id=1, score=round(s, 5),
                                bbox=[round(b[0], 2), round(b[1], 2), round(b[2] - b[0], 2),
                                      round(b[3] - b[1], 2)]))
            if i % 500 == 0:
                print(f'{i}/{len(images)} images, {len(out)} boxes', flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, 'w'))
    print('saved', args.out, len(out), 'boxes')


if __name__ == '__main__':
    main()
