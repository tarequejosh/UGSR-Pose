"""Theoretical cost (FLOPs, parameters) of RTMPose-t/s/m per person crop, for the
accuracy-vs-compute comparison. Counted with mmengine's FLOP counter (fvcore-style: one
multiply-add = 1 FLOP), on one 256x192 crop, backbone + head, no flip, no refiner.

    python tools/analysis/complexity.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _bootstrap import setup  # noqa: E402

CFGS = {'RTMPose-t': 'configs/baselines/rtmpose-t_coco_256x192.py',
        'RTMPose-s': 'configs/ugsr_rtmpose_s_coco_256x192.py',
        'RTMPose-m': 'configs/baselines/rtmpose-m_coco_256x192.py'}


def main():
    setup()
    import torch
    from mmengine.analysis import FlopAnalyzer
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmpose.registry import MODELS

    init_default_scope('mmpose')

    class Net(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m.head.forward(self.m.extract_feat(x))

    out = {}
    for name, cfg in CFGS.items():
        m = MODELS.build(Config.fromfile(cfg).model).eval()
        params = sum(p.numel() for n, p in m.named_parameters() if 'refiner' not in n)
        fl = FlopAnalyzer(Net(m), (torch.zeros(1, 3, 256, 192),))
        fl.unsupported_ops_warnings(False)
        fl.uncalled_modules_warnings(False)
        out[name] = dict(gflops=fl.total() / 1e9, params_m=params / 1e6)
        print(f'{name}: {fl.total() / 1e9:.3f} GFLOPs, {params / 1e6:.2f} M params')
    Path('results').mkdir(exist_ok=True)
    json.dump(out, open('results/complexity.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
