@echo off
REM Local project settings for L128 passive long-stream experiments.
set "WORKDIR=C:\Users\yk\wavefront\2km\L128"
set "PYTHON=C:\ProgramData\anaconda3\envs\pointnet2_ver2\python.exe"
set "LOCAL_DATASET=C:\Users\yk\wavefront\2km\temp_data_gen\tmp_n1000_2000m_128L"
set "OUT_BUILD=%WORKDIR%\results_build_l128_passive_longstream_cache_v1"
set "OUT_TRAIN=%WORKDIR%\results_passive_l128_rawswir_zrange_longstream_v1"
set "CACHE_DIR=%WORKDIR%\cache_l128"
set "LOCAL_CACHE=%CACHE_DIR%\l128_local_3seq_smoke_compact.npz"
set "GEN_SCRIPT=C:\Users\yk\wavefront\2km\temp_data_gen\generate_git_temporal_compact256_wfsless_v1.py"

