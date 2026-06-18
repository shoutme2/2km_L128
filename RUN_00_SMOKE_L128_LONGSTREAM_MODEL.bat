@echo off
setlocal
cd /d "%~dp0"
call "%~dp0SETTINGS_EDIT_ME_L128.bat"

if not exist "%LOCAL_CACHE%" (
  call "%~dp0RUN_00_SMOKE_BUILD_L128_CACHE.bat"
  if errorlevel 1 exit /b %errorlevel%
)

"%PYTHON%" passive_l128_rawswir_zrange_longstream_v1.py ^
  --cache "%LOCAL_CACHE%" ^
  --dataset "%LOCAL_DATASET%" ^
  --out-root "%OUT_TRAIN%" ^
  --protocol all ^
  --target-family j2j3 ^
  --target-kind wfs_label ^
  --sequence-length 128 ^
  --feature-groups qpd_full_swir_moments all_compact_runtime raw_swir32_sensorfusion zbase_plus_raw_swir32 ^
  --models zrange_gru wfnet16_tcn long_gru zbase_context_gru ^
  --image-sizes 16 32 ^
  --windows 8 16 ^
  --warmup-grid 0 8 ^
  --latencies zero_latency ^
  --epochs 1 ^
  --batch-size 8 ^
  --lr 1e-3 ^
  --device cpu ^
  --seeds 1234 ^
  --gamma-grid 0 0.05 0.1 0.2 0.5 0.7 1.0 ^
  --run-null-controls 1 ^
  --bootstrap-iters 20 ^
  --smoke

if errorlevel 1 exit /b %errorlevel%
endlocal

