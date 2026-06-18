# L128 Workflow Reference

## Local Smoke

Run from `C:\Users\yk\wavefront\2km\L128`:

```bat
RUN_00_SMOKE_BUILD_L128_CACHE.bat
RUN_00_SMOKE_L128_LONGSTREAM_MODEL.bat
```

The local dataset is:

```text
C:\Users\yk\wavefront\2km\temp_data_gen\tmp_n1000_2000m_128L
```

It currently contains `3 x 128` frames and is only for code-path validation.

## Standalone First Runs

1. Generate or place a large L128 dataset under `datasets\...` or edit `SETTINGS_EDIT_ME_L128.bat`.
2. Run `RUN_01_BUILD_L128_N1000_COMPACT_CACHE.bat`.
3. Run `RUN_10_L128_BASELINE_REPLAY_GPU.bat`.
4. If baseline replay passes, run `RUN_11`, `RUN_12`, and `RUN_13`.
5. Scale to N3000/N5000 only if a model family shows stable validation-selected improvement over the in-run baseline.

## Output Locations

```text
results_build_l128_passive_longstream_cache_v1\YYYYMMDD_HHMMSS
results_passive_l128_rawswir_zrange_longstream_v1\YYYYMMDD_HHMMSS
cache_l128
```

## Interpretation

The report `final_passive_l128_rawswir_zrange_longstream_report.md` is the main artifact. It answers whether baseline replay passed, whether raw SWIR or longstream context beat compact features, whether zbase anchoring helped, and whether thresholds `+0.30`, `+0.50`, or `+0.90 dB` were reached.

