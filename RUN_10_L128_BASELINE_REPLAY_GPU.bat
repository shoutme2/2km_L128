@echo off
setlocal
cd /d "%~dp0"
call "%~dp0SETTINGS_EDIT_ME_L128.bat"
set "CACHE=%CACHE_DIR%\l128_wind10_scale16_N1000_compact.npz"

"%PYTHON%" passive_l128_rawswir_zrange_longstream_v1.py ^
  --cache "%CACHE%" ^
  --out-root "%OUT_TRAIN%" ^
  --protocol baseline_replay_l128 ^
  --target-family j2j3 ^
  --target-kind wfs_label ^
  --sequence-length 128 ^
  --feature-groups qpd_full_swir_moments qpd_apd_env_swir_moments all_compact_runtime ^
  --models zrange_gru zrange_tcn zrange_tsmixer qpd_full_swir_moments_ridge ^
  --windows 8 12 16 20 32 ^
  --latencies zero_latency one_frame_latency ^
  --epochs 12 ^
  --batch-size 128 ^
  --lr 1e-3 ^
  --device cuda ^
  --seeds 1234 4321 2026 777 999 31415 2718 8675309 4242 10101 ^
  --gamma-grid 0 0.01 0.02 0.05 0.075 0.1 0.15 0.2 0.3 0.5 0.7 1.0 ^
  --run-null-controls 1 ^
  --bootstrap-iters 300

if errorlevel 1 exit /b %errorlevel%
endlocal

