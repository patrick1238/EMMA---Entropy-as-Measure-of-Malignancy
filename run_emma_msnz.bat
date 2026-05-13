```bat
@echo off
setlocal

REM =========================================================
REM EMMA / Cellpose Offline Launcher
REM =========================================================

REM Root directory of this BAT file
set ROOT=%~dp0

REM Conda-packed local environment
set ENV=%ROOT%local_installation\emma_msnz

REM =========================================================
REM PATH SETUP
REM =========================================================

set PYTHONPATH=
set PYTHONNOUSERSITE=1

set PATH=%ENV%;%ENV%\Library\bin;%ENV%\Scripts;%PATH%

REM =========================================================
REM OPENMP / MKL FIXES
REM =========================================================

set KMP_DUPLICATE_LIB_OK=TRUE
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1

REM =========================================================
REM OPTIONAL CUDA SETTINGS
REM =========================================================

set CUDA_MODULE_LOADING=LAZY

REM =========================================================
REM START SCRIPT
REM =========================================================

echo.
echo ============================================
echo Starting EMMA nuclei pipeline...
echo ============================================
echo.

"%ENV%\python.exe" -u "%ROOT%nuclei_detector.py"

echo.
echo ============================================
echo Pipeline finished.
echo ============================================
echo.

pause
```
