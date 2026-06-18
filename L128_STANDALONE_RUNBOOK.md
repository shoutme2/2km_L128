# L128 Standalone Runbook

This runbook is for the standalone/offline machine after the L128 dataset exists.

Working directory:

```bat
cd /d C:\Users\yk\wavefront\2km\L128
```

Python:

```text
C:\ProgramData\anaconda3\envs\pointnet2_ver2\python.exe
```

Edit paths first in:

```text
SETTINGS_EDIT_ME_L128.bat
```

The batch files currently assume standalone datasets live under:

```text
C:\Users\yk\wavefront\2km\L128\datasets\
```

If your generated data is elsewhere, edit `DATASET_ROOT` inside the relevant `RUN_01/RUN_02/RUN_03` cache-build batch.

## 0. Optional Dataset Generation

If the N1000 L128 scale16 dataset is not generated yet:

```bat
RUN_GENERATE_2KM_L128_N1000_SCALE16_FULL_OR_COMPACT.bat
```

For official L128 claims, use:

```text
sequence_length = 128
screen_canvas_scale = 16
extract_mode = subpixel_periodic
max_wrap_touched_fraction = 0
```

After generation, check the generated summary. Do not use a primary L128 dataset if:

```text
current_buggy_count > 0
wrap_touched_fraction > 0
```

## 1. Build Compact Cache

First build N1000 compact cache:

```bat
RUN_01_BUILD_L128_N1000_COMPACT_CACHE.bat
```

Optional larger caches:

```bat
RUN_02_BUILD_L128_N3000_COMPACT_CACHE.bat
RUN_03_BUILD_L128_N5000_COMPACT_CACHE.bat
```

Expected cache output:

```text
cache_l128\l128_wind10_scale16_N1000_compact.npz
```

Check the newest report:

```text
results_build_l128_passive_longstream_cache_v1\YYYYMMDD_HHMMSS\cache_build_report.md
```

Required sanity:

```text
exact_j2j3_oracle > 0
wrong_sign_j2j3 < 0
current_buggy_count = 0
wrap_touched_fraction = 0
```

## 2. Baseline Replay First

Always run baseline replay before any new model claims:

```bat
RUN_10_L128_BASELINE_REPLAY_GPU.bat
```

Interpretation:

```text
selected test gain < +0.15 dB:
  Do not interpret longstream failures. Fix cache/replay first.

selected test gain >= +0.18 dB:
  Baseline replay passes.

target reference:
  latest RUN10A L32 replay ~= +0.1982 dB
```

Check:

```text
results_passive_l128_rawswir_zrange_longstream_v1\YYYYMMDD_HHMMSS\final_passive_l128_rawswir_zrange_longstream_report.md
selected_baseline_replay_metrics.csv
baseline_replay_metrics.csv
```

## 3. Run Model Families

Run these after baseline replay passes.

Raw SWIR local temporal models:

```bat
RUN_11_L128_RAWSWIR_LOCAL_TEMPORAL_GPU.bat
```

Longstream causal models:

```bat
RUN_12_L128_LONGSTREAM_CAUSAL_GPU.bat
```

Zbase anchored context models:

```bat
RUN_13_L128_ZBASE_ANCHORED_CONTEXT_GPU.bat
```

Self-supervised pretrain then supervised fine-tune:

```bat
RUN_14_L128_SELFSUP_PRETRAIN_THEN_SUPERVISED_GPU.bat
```

Diagnostic upper bounds:

```bat
RUN_15_L128_UPPER_BOUNDS_GPU.bat
```

All candidates in one run:

```bat
RUN_20_L128_ALL_CANDIDATES_GPU.bat
```

Recommended practical order:

```bat
RUN_10_L128_BASELINE_REPLAY_GPU.bat
RUN_13_L128_ZBASE_ANCHORED_CONTEXT_GPU.bat
RUN_11_L128_RAWSWIR_LOCAL_TEMPORAL_GPU.bat
RUN_12_L128_LONGSTREAM_CAUSAL_GPU.bat
RUN_14_L128_SELFSUP_PRETRAIN_THEN_SUPERVISED_GPU.bat
RUN_15_L128_UPPER_BOUNDS_GPU.bat
```

`RUN_20` is convenient but heavier. Prefer the stepwise order on an 8 GB GPU.

## 4. Direct Python Commands

Use direct commands if you do not want to edit batch files.

Build cache:

```bat
"C:\ProgramData\anaconda3\envs\pointnet2_ver2\python.exe" build_l128_passive_longstream_cache_v1.py ^
  --dataset "C:\Users\yk\wavefront\2km\L128\datasets\wind10_dt0p001667_scale16_L128_N1000_subpixel_periodic" ^
  --out-root "C:\Users\yk\wavefront\2km\L128\results_build_l128_passive_longstream_cache_v1" ^
  --cache-out "C:\Users\yk\wavefront\2km\L128\cache_l128\l128_wind10_scale16_N1000_compact.npz" ^
  --sequence-length 128 ^
  --image-sizes 16 32 ^
  --device cuda
```

Baseline replay:

```bat
"C:\ProgramData\anaconda3\envs\pointnet2_ver2\python.exe" passive_l128_rawswir_zrange_longstream_v1.py ^
  --cache "C:\Users\yk\wavefront\2km\L128\cache_l128\l128_wind10_scale16_N1000_compact.npz" ^
  --out-root "C:\Users\yk\wavefront\2km\L128\results_passive_l128_rawswir_zrange_longstream_v1" ^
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
```

All candidates:

```bat
RUN_20_L128_ALL_CANDIDATES_GPU.bat
```

## 5. Output Files To Read First

For every training run, open:

```text
final_passive_l128_rawswir_zrange_longstream_report.md
validation_selected_metrics.csv
test_metrics_by_protocol.csv
null_control_metrics.csv
```

Plots are under:

```text
plots\
```

## 6. Success Criteria

Primary comparator:

```text
in-run zrange baseline replay
```

Thresholds:

```text
> in-run zrange baseline:
  improvement over current baseline

>= +0.30 dB:
  simulation-significant passive result

>= +0.50 dB:
  strong passive long-stream result

>= +0.90 dB operational all-frame:
  near 10% RMS target region
```

Do not claim practical 10% unless operational all-frame gain approaches `+0.9 dB`.

## 7. Interpretation Rules

1. If `RUN_10` baseline replay fails, stop and fix cache/replay before interpreting other runs.
2. If raw SWIR beats baseline, raw SWIR has extra usable information beyond compact moments.
3. If longstream causal beats baseline, L128 causal context is useful.
4. If zbase anchored context beats baseline, L128 context helps refine the strong zrange correction.
5. If only fixed-lag improves, future/smoother context has information but real-time correction remains limited.
6. If upper bounds are high but causal models are low, the issue is model/latency/anchor rather than physical impossibility.
7. If all runtime-valid models stay near baseline and none exceed `+0.30 dB`, L128 alone is probably not enough under current sensors.

