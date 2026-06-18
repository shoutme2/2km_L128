@echo off
setlocal
cd /d "%~dp0"
call "%~dp0SETTINGS_EDIT_ME_L128.bat"
set "CACHE=%CACHE_DIR%\l128_wind10_scale16_N1000_compact.npz"

"%PYTHON%" passive_l128_rawswir_zrange_longstream_v1.py ^
  --cache "%CACHE%" ^
  --out-root "%OUT_TRAIN%" ^
  --protocol zbase_anchored_context ^
  --target-family j2j3 ^
  --target-kind wfs_label ^
  --sequence-length 128 ^
  --feature-groups zbase_plus_raw_swir32 all_compact_runtime ^
  --models zrange_gru zbase_context_gru zbase_context_tcn zbase_context_transformer ^
  --image-sizes 32 ^
  --windows 16 32 64 ^
  --warmup-grid 0 8 16 32 64 96 ^
  --latencies zero_latency one_frame_latency ^
  --identity-safe 1 ^
  --beta-grid 0 0.05 0.1 0.2 0.5 1.0 ^
  --context-gamma-grid 0.5 0.7 0.9 1.0 1.1 1.3 1.5 ^
  --coverage-grid 1.0 0.9 0.8 0.7 0.5 0.3 0.2 0.1 ^
  --epochs 20 ^
  --batch-size 64 ^
  --lr 5e-4 ^
  --device cuda ^
  --seeds 1234 4321 2026 777 999 ^
  --gamma-grid 0 0.01 0.02 0.05 0.075 0.1 0.15 0.2 0.3 0.5 0.7 1.0 ^
  --run-null-controls 1 ^
  --bootstrap-iters 300

if errorlevel 1 exit /b %errorlevel%
endlocal

