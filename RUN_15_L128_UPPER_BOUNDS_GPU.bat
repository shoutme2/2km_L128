@echo off
setlocal
cd /d "%~dp0"
call "%~dp0SETTINGS_EDIT_ME_L128.bat"
set "CACHE=%CACHE_DIR%\l128_wind10_scale16_N1000_compact.npz"

"%PYTHON%" passive_l128_rawswir_zrange_longstream_v1.py ^
  --cache "%CACHE%" ^
  --out-root "%OUT_TRAIN%" ^
  --protocol upper_bounds ^
  --target-family j2j3 ^
  --target-kind wfs_label ^
  --sequence-length 128 ^
  --feature-groups raw_swir32_sensorfusion all_compact_runtime ^
  --models zrange_gru causal_transformer_small causal_transformer_medium ^
  --image-sizes 32 ^
  --epochs 12 ^
  --batch-size 32 ^
  --lr 3e-4 ^
  --device cuda ^
  --seeds 1234 4321 2026 777 999 ^
  --run-null-controls 1 ^
  --bootstrap-iters 300

if errorlevel 1 exit /b %errorlevel%
endlocal

