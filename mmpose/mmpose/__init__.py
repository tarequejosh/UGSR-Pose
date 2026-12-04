# Copyright (c) OpenMMLab. All rights reserved.

# UGSR-Pose: apply the RTX 5060 stack shims (ugsr_pose/compat.py) in every process that
# imports mmpose. Windows DataLoader workers are spawned fresh and import mmpose directly
# while unpickling the dataset, before ugsr_pose is imported, so without this they fail
# on ``import xtcocotools``. Loaded by file path to avoid a circular package import; the
# shims are idempotent, so running them again from ``ugsr_pose`` is harmless.
def _apply_ugsr_compat():
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), 'ugsr_pose', 'compat.py')
    if os.path.exists(path):
        spec = importlib.util.spec_from_file_location('_ugsr_compat_early', path)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


_apply_ugsr_compat()
del _apply_ugsr_compat

import mmcv  # noqa: E402
import mmengine
from mmengine.utils import digit_version

from .version import __version__, short_version

mmcv_minimum_version = '2.0.0rc4'
mmcv_maximum_version = '3.0.0'
mmcv_version = digit_version(mmcv.__version__)

mmengine_minimum_version = '0.6.0'
mmengine_maximum_version = '1.0.0'
mmengine_version = digit_version(mmengine.__version__)

assert (mmcv_version >= digit_version(mmcv_minimum_version)
        and mmcv_version <= digit_version(mmcv_maximum_version)), \
    f'MMCV=={mmcv.__version__} is used but incompatible. ' \
    f'Please install mmcv>={mmcv_minimum_version}, <={mmcv_maximum_version}.'

assert (mmengine_version >= digit_version(mmengine_minimum_version)
        and mmengine_version <= digit_version(mmengine_maximum_version)), \
    f'MMEngine=={mmengine.__version__} is used but incompatible. ' \
    f'Please install mmengine>={mmengine_minimum_version}, ' \
    f'<={mmengine_maximum_version}.'

__all__ = ['__version__', 'short_version']
