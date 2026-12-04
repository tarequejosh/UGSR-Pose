"""Unit tests for the zoomed-second-look crop (CPU, no model or dataset needed).

    python -m pytest tests/test_zoom.py -q
"""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import torch

_root = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location('zoom', _root / 'ugsr_pose' / 'models' / 'zoom.py')
Z = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(Z)


def _cv2_crop(img, center, scale, w, h):
    """MMPose's TopdownAffine (rotation 0) with cv2."""
    sx, sy = scale[0] / w, scale[1] / h
    # inverse map: x = cx + (u - w/2) * sx  ->  u = (x - cx) / sx + w/2
    M = np.array([[1 / sx, 0, w / 2 - center[0] / sx], [0, 1 / sy, h / 2 - center[1] / sy]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)


def test_crop_matches_cv2():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.uniform(0, 255, (120, 160, 3)).astype(np.float32), (7, 7), 2)
    t = torch.from_numpy(img).permute(2, 0, 1)[None]
    for center, scale in (((80.0, 60.0), (48.0, 64.0)), ((30.5, 90.25), (96.0, 128.0)),
                          ((150.0, 10.0), (30.0, 40.0))):
        ref = _cv2_crop(img, center, scale, 48, 64)
        out = Z.crop_affine(t, torch.tensor([center]), torch.tensor([scale]), (64, 48))
        out = out[0].permute(1, 2, 0).numpy()
        # interior pixels: bilinear sampling must agree (borders differ by cv2's edge rule)
        err = np.abs(out[2:-2, 2:-2] - ref[2:-2, 2:-2])
        inside = ref[2:-2, 2:-2] > 0
        assert np.median(err[inside]) < 0.5, (center, scale, np.median(err[inside]))


def test_crop_shapes_and_identity():
    img = torch.arange(2 * 8 * 6, dtype=torch.float32).reshape(1, 2, 8, 6)
    # MMPose convention: output pixel u maps to x = cx + (u - w/2) * s, so the identity
    # crop has center (w/2, h/2)
    out = Z.crop_affine(img, torch.tensor([[3.0, 4.0]]), torch.tensor([[6.0, 8.0]]),
                        (8, 6))
    assert out.shape == (1, 2, 8, 6)
    assert torch.allclose(out, img, atol=1e-4)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
