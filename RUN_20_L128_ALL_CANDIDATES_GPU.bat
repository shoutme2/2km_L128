@echo off
setlocal
cd /d "%~dp0"
call "%~dp0SETTINGS_EDIT_ME_L128.bat"
set "CACHE=%CACHE_DIR%\l128_wind10_scale16_N1000_compact.npz"

"%PYTHON%" passive_l128_rawswir_zrange_longstream_v1.py ^
  --cache "%CACHE%" ^
  --out-root "%OUT_TRAIN%" ^
  --protocol all ^
  --target-family j2j3 ^
  --target-kind wfs_label ^
  --sequence-length 128 ^
  --feature-groups qpd_full_swir_moments qpd_apd_env_swir_moments all_compact_runtime raw_swir32_sensorfusion zbase_plus_raw_swir32 ^
  --models zrange_gru zrange_tcn zrange_tsmixer qpd_full_swir_moments_ridge wfnet16_tcn wfnet32_tcn swir32_sensor_tcn convgru32 long_gru dilated_tcn128 causal_transformer_small zbase_context_gru zbase_context_tcn zbase_context_transformer ^
  --image-sizes 16 32 ^
  --windows 8 12 16 20 32 64 ^
  --latencies zero_latency one_frame_latency fixed_lag_4 fixed_lag_8 fixed_lag_16 ^
  --warmup-grid 0 8 16 32 64 96 ^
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

