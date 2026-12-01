"""Re-use tools/_bootstrap.py so the demo runs from any folder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
from _bootstrap import ROOT, START_DIR, setup, user_path  # noqa: E402,F401
