"""Synthetic occlusion for training the refiner.

After the crop is made (``TopdownAffine``), cover a random rectangle with a flat colour or
noise. Most rectangles are placed over a labelled joint, so the refiner sees many joints
that are hidden but still labelled, which is exactly the case it is meant to fix.
The labels are not changed: the model must still predict the hidden joint.
"""
import numpy as np
from mmcv.transforms import BaseTransform

from mmpose.registry import TRANSFORMS


@TRANSFORMS.register_module()
class RandomJointOcclusion(BaseTransform):
    """Paste 1..max_patches random rectangles on the input crop.

    Args:
        prob: Probability of occluding a sample at all.
        max_patches: Maximum number of rectangles.
        size_range: Rectangle side as a fraction of the crop side (min, max).
        joint_centered_prob: Probability that a rectangle is centred on a labelled joint.
        seed: Optional seed (only for tests).
    """

    def __init__(self, prob: float = 0.5, max_patches: int = 2,
                 size_range=(0.1, 0.3), joint_centered_prob: float = 0.8, seed=None):
        self.prob = prob
        self.max_patches = max_patches
        self.size_range = size_range
        self.joint_centered_prob = joint_centered_prob
        # A fixed generator only when a seed is given (tests). Otherwise a fresh one per
        # call, so dataloader workers do not repeat the same occlusions.
        self._fixed_rng = np.random.default_rng(seed) if seed is not None else None

    def transform(self, results: dict) -> dict:
        self.rng = self._fixed_rng or np.random.default_rng()
        if self.rng.random() >= self.prob:
            return results
        img = results['img']
        h, w = img.shape[:2]
        kpts = results.get('transformed_keypoints', None)
        vis = results.get('keypoints_visible', None)
        centres = None
        if isinstance(kpts, np.ndarray) and kpts.ndim == 3 and vis is not None:
            v = np.asarray(vis).reshape(kpts.shape[0], kpts.shape[1], -1)[..., 0] > 0
            pts = kpts[..., :2][v]
            inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
            centres = pts[inside] if inside.any() else None

        img = img.copy()
        for _ in range(int(self.rng.integers(1, self.max_patches + 1))):
            pw = max(2, int(w * self.rng.uniform(*self.size_range)))
            ph = max(2, int(h * self.rng.uniform(*self.size_range)))
            if centres is not None and self.rng.random() < self.joint_centered_prob:
                cx, cy = centres[self.rng.integers(len(centres))]
            else:
                cx, cy = self.rng.uniform(0, w), self.rng.uniform(0, h)
            x0 = int(np.clip(cx - pw / 2, 0, max(0, w - pw)))
            y0 = int(np.clip(cy - ph / 2, 0, max(0, h - ph)))
            if self.rng.random() < 0.5:
                patch = self.rng.integers(0, 256, size=(ph, pw, img.shape[2]), dtype=np.uint8)
            else:
                patch = np.empty((ph, pw, img.shape[2]), dtype=np.uint8)
                patch[:] = self.rng.integers(0, 256, size=img.shape[2], dtype=np.uint8)
            img[y0:y0 + ph, x0:x0 + pw] = patch.astype(img.dtype)
        results['img'] = img
        return results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(prob={self.prob}, max_patches={self.max_patches}, '
                f'size_range={self.size_range})')
