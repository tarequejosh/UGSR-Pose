"""Step 5: how much does refinement cost? Latency of RTMPose-s with and without the refiner.

    python tools/benchmark.py                         # GPU, batch 1 and 8, K = 0,1,2,3,5,17
    python tools/benchmark.py --device cpu --iters 50

The batch is the number of people in one frame. Times cover backbone + head (+ refiner),
without person detection and without flip test, i.e. the deployed path.
Writes results/benchmark.json.
"""
import argparse
import json
import time
from pathlib import Path

from _bootstrap import setup, user_path

DEFAULT_CONFIG = 'configs/ugsr_rtmpose_s_coco_256x192.py'


def main():
    ap = argparse.ArgumentParser(description='Latency benchmark')
    ap.add_argument('--config', default=DEFAULT_CONFIG)
    ap.add_argument('--checkpoint', default=None, help='weights do not change the timing')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batches', type=int, nargs='+', default=[1, 8])
    ap.add_argument('--budgets', type=int, nargs='+', default=[0, 1, 2, 3, 5, 17])
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--fp16', action='store_true', help='autocast to fp16 (GPU only)')
    ap.add_argument('--out', default='results/benchmark.json')
    args = ap.parse_args()
    config, ckpt = user_path(args.config), user_path(args.checkpoint)
    setup()
    import torch
    from mmpose.apis import init_model

    model = init_model(config, ckpt, device=args.device)
    model.eval()
    head = model.head
    cuda = args.device.startswith('cuda')
    params_base = sum(p.numel() for n, p in model.named_parameters()
                      if not n.startswith('head.refiner'))
    params_ref = sum(p.numel() for p in head.refiner.parameters())

    def run(x, k):
        feats = model.extract_feat(x)
        px, py = head.forward(feats)
        info = head.coarse_from_logits(px, py)
        sel = head.select_joints(info, k, 'spread')
        return head.refine(feats[0], info, sel)['refined']

    results = dict(device=args.device, fp16=args.fp16, params_rtmpose_s=params_base,
                   params_refiner=params_ref, rows=[])
    if cuda:
        results['gpu'] = torch.cuda.get_device_name(0)
    print(f'RTMPose-s params: {params_base / 1e6:.2f} M, refiner: {params_ref / 1e6:.2f} M')

    for b in args.batches:
        x = torch.randn(b, 3, 256, 192, device=args.device)
        for k in args.budgets:
            ctx = torch.autocast('cuda', dtype=torch.float16) if (cuda and args.fp16) \
                else torch.autocast('cpu', enabled=False)
            with torch.no_grad(), ctx:
                for _ in range(20):
                    run(x, k)
                if cuda:
                    torch.cuda.synchronize()
                times = []
                for _ in range(args.iters):
                    t0 = time.perf_counter()
                    run(x, k)
                    if cuda:
                        torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000)
            times.sort()
            median = times[len(times) // 2]
            row = dict(batch=b, k=k, median_ms=round(median, 3),
                       p90_ms=round(times[int(len(times) * 0.9)], 3),
                       people_per_s=round(1000 * b / median, 1))
            results['rows'].append(row)
            print(f'batch={b:2d} K={k:2d}  median {median:7.3f} ms  '
                  f'({row["people_per_s"]:.0f} people/s)')

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
