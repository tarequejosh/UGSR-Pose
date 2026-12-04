"""End-to-end latency of the deployable pipelines (desktop measurement, NOT a Jetson).

Timed path: camera frame (1280x720, already on the device) + P person boxes -> person crops
-> RTMPose -> joint selection -> high-res patches from the frame -> refiner -> gate ->
keypoints in image coordinates. Person detection is not included (same for all rows).
No flip test (the deployed path).

Rows: RTMPose-t / -s / -m (plain), RTMPose-s + patch refiner (K = 1, 3, 5, 17),
RTMPose-s + zoomed second look (K = 3, the expensive variant).

    python tools/analysis/benchmark_e2e.py --patch-ckpt work_dirs/ugsr_rtmpose_s_coco_256x192_patch/epoch_6.pth
    python tools/analysis/benchmark_e2e.py --device cpu --iters 30 --people 1 4
Writes results/benchmark_e2e_<device>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _bootstrap import setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--patch-config', default='configs/ugsr_rtmpose_s_coco_256x192_patch.py')
    ap.add_argument('--patch-ckpt', default=None)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--people', type=int, nargs='+', default=[1, 4, 8])
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--fp16', action='store_true')
    ap.add_argument('--selector', default='work_dirs/selector/selector_patch_noflip.pth')
    args = ap.parse_args()
    setup()
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmpose.apis import init_model

    from ugsr_pose.models import RefinabilitySelector, SelectiveRefinePipeline, ZoomedSecondLook

    init_default_scope('mmpose')
    dev = args.device
    cuda = dev.startswith('cuda')

    def build(cfg, ckpt):
        return init_model(Config.fromfile(cfg), ckpt, device=dev).eval()

    models = {
        'RTMPose-t': build('configs/baselines/rtmpose-t_coco_256x192.py',
                           'checkpoints/rtmpose-t_coco_256x192.pth'),
        'RTMPose-m': build('configs/baselines/rtmpose-m_coco_256x192.py',
                           'checkpoints/rtmpose-m_coco_256x192.pth'),
    }
    s_patch = build(args.patch_config, args.patch_ckpt)
    rows_def = [('RTMPose-t', SelectiveRefinePipeline(models['RTMPose-t'], k=0)),
                ('RTMPose-s', SelectiveRefinePipeline(s_patch, k=0)),
                ('RTMPose-m', SelectiveRefinePipeline(models['RTMPose-m'], k=0))]
    selector = RefinabilitySelector()
    if Path(args.selector).exists():
        selector.load_state_dict(torch.load(args.selector, map_location='cpu'))
    for k in (1, 3, 5, 17):
        rows_def.append((f'RTMPose-s + patch K={k}', SelectiveRefinePipeline(
            s_patch, k=k, select='learned', selector=selector)))
    rows_def.append(('RTMPose-s + zoomed look K=3', ZoomedSecondLook(s_patch, k=3, zoom=0.6)))

    g = torch.Generator().manual_seed(0)
    frame = (torch.rand(1, 3, 720, 1280, generator=g) * 255).to(dev)
    out = dict(device=torch.cuda.get_device_name(0) if cuda else 'cpu', fp16=args.fp16,
               note='desktop measurement; not Jetson', rows=[])
    for P in args.people:
        center = torch.stack([torch.rand(P, generator=g) * 800 + 240,
                              torch.rand(P, generator=g) * 300 + 210], 1).to(dev)
        h = torch.rand(P, generator=g).to(dev) * 300 + 200
        scale = torch.stack([h * 0.75, h], 1)
        for name, pipe in rows_def:
            pipe = pipe.to(dev).eval()
            ctx = torch.autocast('cuda', dtype=torch.float16) if (cuda and args.fp16) \
                else torch.autocast('cpu', enabled=False)
            with torch.no_grad(), ctx:
                for _ in range(10):
                    pipe(frame, center, scale)
                if cuda:
                    torch.cuda.synchronize()
                times = []
                for _ in range(args.iters):
                    t0 = time.perf_counter()
                    pipe(frame, center, scale)
                    if cuda:
                        torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000)
            times.sort()
            med = times[len(times) // 2]
            out['rows'].append(dict(people=P, pipeline=name, median_ms=round(med, 3),
                                    p90_ms=round(times[int(len(times) * 0.9)], 3)))
            print(f'P={P:2d}  {name:30s} {med:8.3f} ms (p90 {times[int(len(times) * 0.9)]:.3f})',
                  flush=True)
    tag = 'cuda' if cuda else 'cpu'
    tag += '_fp16' if args.fp16 else ''
    Path('results').mkdir(exist_ok=True)
    json.dump(out, open(f'results/benchmark_e2e_{tag}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
