# One-time setup for Windows 11 + NVIDIA RTX 5060 (Blackwell, sm_120, needs CUDA 12.8).
# Usage (from the repository folder):
#   powershell -ExecutionPolicy Bypass -File .\setup_windows_rtx5060.ps1
#
# Creates .venv with Python 3.12, PyTorch 2.11 + CUDA 12.8 and the OpenMMLab packages.
# This is the same stack that runs the UA-Pose project on this PC. MMPose 1.3.2 is bundled
# in .\mmpose and imported from there, so it is not pip-installed.

$ErrorActionPreference = "Stop"

Write-Host "[1/4] Creating virtual environment .venv (use Python 3.12) ..." -ForegroundColor Green
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip setuptools wheel

Write-Host "[2/4] Installing PyTorch 2.11 with CUDA 12.8 ..." -ForegroundColor Green
& $py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

Write-Host "[3/4] Installing the other packages ..." -ForegroundColor Green
& $py -m pip install -r requirements.txt

Write-Host "[4/4] Running tests ..." -ForegroundColor Green
& $py -m pytest tests\test_metrics.py -q
& $py -W ignore tests\smoke_test.py

Write-Host ""
Write-Host "Setup complete. Next:" -ForegroundColor Cyan
Write-Host "  run.bat weights    (download RTMPose-s, ~70 MB)" -ForegroundColor Yellow
Write-Host "  run.bat demo       (Step 1 demo on demo\samples)" -ForegroundColor Yellow
