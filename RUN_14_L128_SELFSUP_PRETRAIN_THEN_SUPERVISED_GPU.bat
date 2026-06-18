@echo off
setlocal
cd /d "%~dp0"
call "%~dp0SETTINGS_EDIT_ME_L128.bat"
set "CACHE=%CACHE_DIR%\l128_wind10_scale16_N1000_compact.npz"

"%PYTHON%" passive_l128_rawswir_zrange_longstream_v1.py ^
  --cache "%CACHE%" ^
  --out-root "%OUT_TRAIN%" ^
  --protocol selfsup_then_supervised ^
  --target-family j2j3 ^
  --target-kind wfs_label ^
  --sequence-length 128 ^
  --feature-groups raw_swir32_sensorfusion zbase_plus_raw_swir32 ^
  --models zrange_gru causal_transformer_small dilated_tcn128 zbase_context_transformer ^
  --image-sizes 32 ^
  --selfsup 1 ^
  --selfsup-task next_feature masked_embedding cpc future_qpd_apd_swir ^
  --selfsup-epochs 20 ^
  --finetune-epochs 15 ^
  --batch-size 32 ^
  --lr 3e-4 ^
  --device cuda ^
  --seeds 1234 4321 2026 777 999 ^
  --gamma-grid 0 0.01 0.02 0.05 0.075 0.1 0.15 0.2 0.3 0.5 0.7 1.0 ^
  --run-null-controls 1 ^
  --bootstrap-iters 300

if errorlevel 1 exit /b %errorlevel%
endlocal

