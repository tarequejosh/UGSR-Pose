"""Unit tests for the NumPy metrics (no GPU, torch or dataset needed).

    python -m pytest tests/test_metrics.py -q
"""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    'functional', Path(__file__).resolve().parent.parent / 'ugsr_pose' / 'evaluation' /
    'functional.py')
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)


def test_oks_perfect_and_half():
    gt = np.zeros((1, 17, 3))
    gt[..., 2] = 2
    area = np.array([10000.0])
    ks = F.keypoint_oks(gt[..., :2], gt, area)
    assert np.allclose(ks, 1.0)
    # distance that gives OKS 0.5 for joint 0
    d = np.sqrt(2 * np.log(2) * (2 * F.COCO_SIGMAS[0]) ** 2 * area[0])
    pred = gt[..., :2].copy()
    pred[0, 0, 0] += d
    assert abs(F.keypoint_oks(pred, gt, area)[0, 0] - 0.5) < 1e-9


def test_oks_ignores_unlabelled():
    gt = np.zeros((1, 17, 3))
    gt[0, :5, 2] = 1
    ks = F.keypoint_oks(gt[..., :2], gt, np.array([100.0]))
    assert np.isnan(ks[0, 5:]).all() and np.allclose(ks[0, :5], 1)


def test_auroc():
    assert F.auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert F.auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert F.auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5


def test_ece_and_platt():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    p_true = 1 / (1 + np.exp(-(2.0 * x - 0.5)))
    y = rng.random(x.size) < p_true
    w = F.fit_platt(x, y)
    assert abs(w[0] - 2.0) < 0.15 and abs(w[1] + 0.5) < 0.1
    assert F.ece(F.apply_platt(x, w), y) < 0.02
    assert F.ece(np.full(1000, 0.9), np.zeros(1000)) > 0.85


def test_summary_refinement_gain():
    rng = np.random.default_rng(1)
    n = 200
    gt = np.zeros((n, 17, 3))
    gt[..., :2] = rng.uniform(0, 100, (n, 17, 2))
    gt[..., 2] = 2
    gt[:, 9:11, 2] = 1                       # wrists occluded
    area = np.full(n, 10000.0)
    coarse = gt[..., :2] + rng.normal(0, 1, (n, 17, 2))
    coarse[:, 9:11] += 30                    # occluded wrists are badly placed
    spread = np.full((n, 17), 1.0)
    spread[:, 9:11] = 10.0                   # ...and uncertain
    selected = np.zeros((n, 17), bool)
    selected[:, 9:11] = True
    final = coarse.copy()
    final[:, 9:11] = gt[:, 9:11, :2]         # a perfect refiner
    out = F.summarize_keypoints(gt, area, coarse, final, spread, -spread, selected)
    assert out['fail_auroc_spread'] > 0.99
    assert out['selected_fail_rate'] > 0.99
    assert out['selected_ks_gain'] > 0.5
    assert out['ks_occluded_final'] > out['ks_occluded_coarse']
    assert out['joints_refined_per_person'] == 2


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
