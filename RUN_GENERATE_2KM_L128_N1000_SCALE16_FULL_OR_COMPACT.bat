@echo off
setlocal
cd /d "%~dp0"
call "%~dp0SETTINGS_EDIT_ME_L128.bat"

REM Edit OUT_DATASET for the standalone/offline workstation.
set "OUT_DATASET=%WORKDIR%\datasets\wind10_dt0p001667_scale16_L128_N1000_subpixel_periodic"

"%PYTHON%" "%GEN_SCRIPT%" ^
  --out-dir "%OUT_DATASET%" ^
  --num-sequences 1000 ^
  --sequence-length 128 ^
  --seed 61280 ^
  --dt-s 0.0016666666666666668 ^
  --wind-speed 10 ^
  --screen-canvas-scale 16 ^
  --extract-mode subpixel_periodic ^
  --device cuda ^
  --render-check-limit 80

if errorlevel 1 exit /b %errorlevel%
endlocal

