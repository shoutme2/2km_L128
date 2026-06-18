@echo off
setlocal
cd /d "%~dp0"
call "%~dp0SETTINGS_EDIT_ME_L128.bat"

"%PYTHON%" build_l128_passive_longstream_cache_v1.py ^
  --dataset "%LOCAL_DATASET%" ^
  --out-root "%OUT_BUILD%" ^
  --cache-out "%LOCAL_CACHE%" ^
  --sequence-length 128 ^
  --image-sizes 16 32 ^
  --device cpu ^
  --smoke

if errorlevel 1 exit /b %errorlevel%
endlocal

