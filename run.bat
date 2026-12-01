@echo off
REM UGSR-Pose step-by-step commands for Windows (run from the repository folder).
REM   run.bat setup | test | weights | demo | webcam | data | data-train
REM   run.bat baseline | train | sweep | bench
setlocal
set PY=.venv\Scripts\python.exe
if not exist %PY% set PY=python

if "%1"=="setup"      goto setup
if "%1"=="test"       goto test
if "%1"=="weights"    goto weights
if "%1"=="demo"       goto demo
if "%1"=="webcam"     goto webcam
if "%1"=="data"       goto data
if "%1"=="data-train" goto datatrain
if "%1"=="baseline"   goto baseline
if "%1"=="train"      goto train
if "%1"=="sweep"      goto sweep
if "%1"=="bench"      goto bench
echo Usage: run.bat [setup^|test^|weights^|demo^|webcam^|data^|data-train^|baseline^|train^|sweep^|bench]
goto end

:setup
powershell -ExecutionPolicy Bypass -File .\setup_windows_rtx5060.ps1
goto end

:test
%PY% -m pytest tests\test_metrics.py -q
%PY% -W ignore tests\smoke_test.py
goto end

:weights
%PY% tools\download_data.py --weights-only
goto end

:demo
%PY% demo\demo.py --input demo\samples --out outputs\demo
goto end

:webcam
%PY% demo\demo.py --input webcam --show --out outputs\webcam
goto end

:data
%PY% tools\download_data.py
goto end

:datatrain
%PY% tools\download_data.py --train
goto end

:baseline
%PY% tools\test.py --checkpoint checkpoints\rtmpose-s_coco_256x192.pth --k 0
goto end

:train
%PY% tools\train.py %2 %3 %4 %5 %6
goto end

:sweep
set CKPT=
for /f "delims=" %%f in ('dir /b /s /o:d work_dirs\ugsr_rtmpose_s_coco_256x192\best_coco_AP_*.pth 2^>nul') do set CKPT=%%f
if "%CKPT%"=="" (
  echo No trained checkpoint found in work_dirs\ugsr_rtmpose_s_coco_256x192. Run: run.bat train
  goto end
)
echo Using %CKPT%
%PY% tools\budget_sweep.py --checkpoint "%CKPT%"
goto end

:bench
%PY% tools\benchmark.py
%PY% tools\benchmark.py --fp16 --out results\benchmark_fp16.json
goto end

:end
endlocal
