"""Shared start-up for every script: run from the repository root and find the code.

Config paths (data/, checkpoints/, configs/) are relative to the repository root, so each
script changes into it first. The bundled MMPose 1.3.2 lives in ./mmpose and is imported
from there, so it does not need to be pip-installed.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START_DIR = Path.cwd()


def setup() -> Path:
    os.chdir(ROOT)
    for p in (ROOT / 'mmpose', ROOT):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import ugsr_pose  # noqa: F401  (registers UGSRHead, RandomJointOcclusion, UGSRMetric)
    return ROOT


def user_path(path):
    """A path the user typed, resolved against the folder the script was started from."""
    if path is None or path == '' or os.path.isabs(path):
        return path
    p = START_DIR / path
    return str(p if p.exists() else ROOT / path)
