@echo off
setlocal
cd /d "%~dp0"
call "%~dp0SETTINGS_EDIT_ME_L128.bat"

set "DATASET_ROOT=%WORKDIR%\datasets\wind10_dt0p001667_scale16_L128_N5000_subpixel_periodic"
set "CACHE_OUT=%CACHE_DIR%\l128_wind10_scale16_N5000_compact.npz"

"%PYTHON%" build_l128_passive_longstream_cache_v1.py ^
  --dataset "%DATASET_ROOT%" ^
  --out-root "%OUT_BUILD%" ^
  --cache-out "%CACHE_OUT%" ^
  --sequence-length 128 ^
  --image-sizes 16 32 ^
  --device cuda

if errorlevel 1 exit /b %errorlevel%
endlocal

