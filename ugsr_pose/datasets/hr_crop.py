"""TopdownAffine that also keeps a higher-resolution copy of the person crop.

The patch refiner (``ugsr_pose.models.patch_refiner``) reads small patches around the
selected joints at ``hr_factor`` times the model's input resolution. They are cut from
``results['img_hr']``: the same affine crop as the model input (same centre, scale,
rotation, flip), rendered at (hr_factor * W, hr_factor * H) from the ORIGINAL image, so it
contains real extra detail, not an upsampled copy of the 256x192 input.

Mapping: input pixel (x, y)  <->  hr pixel (hr_factor * x, hr_factor * y).

At deployment the high-res person crop is never built: the patches are cut straight from
the camera frame (``ugsr_pose.models.zoom.crop_affine``).
"""
import cv2
import numpy as np
import torch

from mmpose.datasets.transforms import TopdownAffine
from mmpose.registry import TRANSFORMS
from mmpose.structures.bbox import get_warp_matrix


@TRANSFORMS.register_module()
class TopdownAffineHR(TopdownAffine):

    def __init__(self, input_size, hr_factor: float = 2.0, **kwargs):
        super().__init__(input_size=input_size, **kwargs)
        assert not self.use_udp, 'TopdownAffineHR assumes use_udp=False'
        self.hr_factor = float(hr_factor)

    def transform(self, results: dict):
        w, h = self.input_size
        hw, hh = int(round(w * self.hr_factor)), int(round(h * self.hr_factor))
        scale = self._fix_aspect_ratio(results['bbox_scale'], aspect_ratio=w / h)[0]
        center = results['bbox_center'][0]
        rot = results['bbox_rotation'][0] if 'bbox_rotation' in results else 0.
        mat = get_warp_matrix(center, scale, rot, output_size=(hw, hh))
        # a torch tensor (not numpy): DataLoader workers pass tensors through shared memory
        # instead of pickling them, which matters for 128 x 512 x 384 x 3 bytes per batch
        results['img_hr'] = torch.from_numpy(np.ascontiguousarray(
            cv2.warpAffine(results['img'], mat, (hw, hh), flags=cv2.INTER_LINEAR)))
        return super().transform(results)
