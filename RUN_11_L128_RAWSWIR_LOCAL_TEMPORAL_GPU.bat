@echo off
setlocal
cd /d "%~dp0"
call "%~dp0SETTINGS_EDIT_ME_L128.bat"
set "CACHE=%CACHE_DIR%\l128_wind10_scale16_N1000_compact.npz"

"%PYTHON%" passive_l128_rawswir_zrange_longstream_v1.py ^
  --cache "%CACHE%" ^
  --out-root "%OUT_TRAIN%" ^
  --protocol rawswir_local_temporal ^
  --target-family j2j3 ^
  --target-kind wfs_label ^
  --sequence-length 128 ^
  --feature-groups raw_swir32 raw_swir32_sensorfusion ^
  --models zrange_gru wfnet16_tcn wfnet32_tcn swir32_sensor_tcn convgru32 ^
  --image-sizes 16 32 ^
  --windows 8 16 32 64 ^
  --latencies zero_latency one_frame_latency fixed_lag_4 fixed_lag_8 ^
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

