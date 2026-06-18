# L128 Passive Long-Stream Wavefront Experiments

This folder contains code for WFS-less passive temporal wavefront correction on 2 km L128 sequences.

The repository should track code and runbooks only. Generated datasets, compact caches, plots, and result folders are intentionally ignored by Git.

## Main Scripts

- `build_l128_passive_longstream_cache_v1.py`
  - Builds compact sequence-major L128 caches from generated `sample_*.npz` files.
  - Stores runtime-valid noisy SWIR/QPD/APD/env/sensor arrays plus label/evaluation-only phase metrics.

- `passive_l128_rawswir_zrange_longstream_v1.py`
  - Runs zrange baseline replay first.
  - Evaluates raw-SWIR local temporal models, causal long-stream models, zbase-anchored context models, self-supervised pretraining, and diagnostic upper bounds.

## Local Smoke

Use the local 3-sequence L128 smoke dataset:

```bat
RUN_00_SMOKE_BUILD_L128_CACHE.bat
RUN_00_SMOKE_L128_LONGSTREAM_MODEL.bat
```

Smoke verifies code paths only. It is not performance evidence.

## Standalone Run Order

See:

```text
L128_STANDALONE_RUNBOOK.md
```

Recommended order:

```bat
RUN_01_BUILD_L128_N1000_COMPACT_CACHE.bat
RUN_10_L128_BASELINE_REPLAY_GPU.bat
RUN_13_L128_ZBASE_ANCHORED_CONTEXT_GPU.bat
RUN_11_L128_RAWSWIR_LOCAL_TEMPORAL_GPU.bat
RUN_12_L128_LONGSTREAM_CAUSAL_GPU.bat
RUN_14_L128_SELFSUP_PRETRAIN_THEN_SUPERVISED_GPU.bat
RUN_15_L128_UPPER_BOUNDS_GPU.bat
```

## Runtime Validity

Allowed model inputs:

- noisy focused SWIR crops/features
- QPD xy/quads/derived telemetry
- APD
- env/Cn2/sensor vectors
- causal past/current frames
- zbase predictions computed from runtime-valid inputs

Forbidden model inputs:

- WFS/Zernike labels
- true correction coefficients
- pupil phase/mask/amplitude
- clean SWIR
- actual gain/harm labels
- future frames for primary causal runs
- sequence/frame/sample IDs as features
- wind/shift/crop metadata as features

Labels and phase metric arrays may be used only for training targets and evaluation.

## Success Criteria

Primary comparator:

```text
in-run zrange baseline replay
```

Thresholds:

```text
> in-run zrange baseline: improvement over current baseline
>= +0.30 dB: simulation-significant passive result
>= +0.50 dB: strong passive long-stream result
>= +0.90 dB: near 10% RMS operational target region
```

Do not claim practical 10% unless operational all-frame gain approaches `+0.9 dB`.

## Data Policy

Do not commit generated data:

```text
cache_l128/
results_*/
datasets/
sample_*.npz
*.npz
*.zip
```

Use external storage, cloud drive, DVC, or Git LFS for large data if needed.

