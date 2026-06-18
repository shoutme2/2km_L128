---
name: l128-longstream-wavefront
description: Build and evaluate WFS-less passive L128 temporal wavefront correction experiments. Use when working on this repository's L128 long-stream cache builder, zrange baseline replay, raw-SWIR local temporal models, causal long-stream models, zbase-anchored context models, smoke runs, or standalone N1000/N3000/N5000 training batches.
---

# L128 Longstream Wavefront

Use this skill for the L128 passive wavefront workflow in `C:\Users\yk\wavefront\2km\L128`.

## Workflow

1. Build a compact cache first with `build_l128_passive_longstream_cache_v1.py`.
2. Run `passive_l128_rawswir_zrange_longstream_v1.py`; it always replays the zrange baseline before interpreting new model families.
3. For local verification, run only:
   - `RUN_00_SMOKE_BUILD_L128_CACHE.bat`
   - `RUN_00_SMOKE_L128_LONGSTREAM_MODEL.bat`
4. For standalone data, build the N1000 cache first, then run `RUN_10_L128_BASELINE_REPLAY_GPU.bat`.
5. Interpret raw-SWIR, longstream, zbase-context, or self-supervised results only after the in-run baseline replay passes.

## Runtime Validity

Model inputs may include noisy SWIR crops/features, QPD/APD/env/sensor telemetry, causal history, and zbase predictions computed from runtime-valid inputs.

Never use WFS/Zernike labels, true correction coefficients, pupil phase/mask/amplitude, clean SWIR, gain/harm labels, sequence/frame/sample IDs, wind/shift/crop metadata, or future frames as primary model inputs.

Use Zernike labels and phase metric packs only for training targets and evaluation. Splits must be sequence-disjoint.

## Decision Rules

- If baseline replay test gain is below `+0.15 dB`, do not interpret longstream failures; fix cache/replay first.
- If baseline replay is at least `+0.18 dB`, baseline replay passes.
- A useful zbase-context result must beat the in-run zrange baseline by validation-selected test gain.
- Treat fixed-lag rows as diagnostics, not real-time primary claims.
- Do not claim practical 10% RMS unless operational all-frame gain approaches `+0.9 dB`.

## Key Files

- `build_l128_passive_longstream_cache_v1.py`
- `passive_l128_rawswir_zrange_longstream_v1.py`
- `SETTINGS_EDIT_ME_L128.bat`
- `RUN_00_SMOKE_BUILD_L128_CACHE.bat`
- `RUN_00_SMOKE_L128_LONGSTREAM_MODEL.bat`
- `RUN_10_L128_BASELINE_REPLAY_GPU.bat`

Read `references/l128_workflow.md` for the full local/standalone run order.

