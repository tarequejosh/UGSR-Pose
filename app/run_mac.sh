#!/usr/bin/env bash
# One command to run the live demo on a Mac (or Linux):   bash app/run_mac.sh
# Creates app/.venv the first time, installs numpy + OpenCV + onnxruntime, downloads the
# models (60 MB) on the first run, then opens the webcam. Extra arguments are passed on,
# e.g.  bash app/run_mac.sh --source 1   or   bash app/run_mac.sh --save demo.mp4
set -e
cd "$(dirname "$0")"

PY=""
for c in python3.12 python3.11 python3.10 python3.13 python3; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3 not found. Install it from https://www.python.org/downloads/ (3.12 recommended)"
  echo "or with Homebrew:  brew install python@3.12"
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "Creating a virtual environment with $PY ($("$PY" --version 2>&1)) ..."
  "$PY" -m venv .venv
fi
.venv/bin/python -m pip install -q --upgrade pip
if ! .venv/bin/python -m pip install -q -r requirements.txt; then
  echo
  echo "Installing the packages failed. Most often this is a Python that is too new or too old"
  echo "for onnxruntime. Install Python 3.12 (brew install python@3.12), then run:"
  echo "  rm -rf app/.venv && bash app/run_mac.sh"
  exit 1
fi
exec .venv/bin/python ugsr_live.py "$@"
