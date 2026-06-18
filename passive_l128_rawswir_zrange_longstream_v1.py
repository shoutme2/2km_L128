#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train/evaluate passive L128 raw-SWIR and zrange-anchored long-stream models.

The script is designed for local smoke tests on tiny L128 data and later
standalone runs on large 2 km L128 caches. Runtime inputs are noisy SWIR-derived
data, QPD/APD/env/sensor telemetry, causal history, and optional zrange baseline
predictions computed from those runtime inputs only. Labels and phase metric
packs are used only for training targets and evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except Exception:  # pragma: no cover
    torch = None
    nn = None
    F = None
    DataLoader = object
    Dataset = object


EPS = 1e-12
REF_OLD_DIRECT_DB = 0.0627
REF_DEEP_J2J3_DB = 0.145
REF_COMPACT_J2J3_DB = 0.1785
REF_RUN10A_DB = 0.1982


def now_stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def jsonable(v: Any) -> Any:
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        x = float(v)
        return x if math.isfinite(x) else str(x)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    return v


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    keys: List[str] = list(fieldnames or [])
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(str(key))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        if not keys:
            f.write("")
            return
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: jsonable(row.get(k, "")) for k in keys})


def parse_float_list(vals: Sequence[Any]) -> List[float]:
    out: List[float] = []
    for v in vals:
        for part in str(v).replace(",", " ").split():
            if part:
                out.append(float(part))
    return out


def set_seed(seed: int) -> None:
    np.random.seed(int(seed))
    if torch is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))


def resolve_device(name: str) -> str:
    if torch is None:
        return "cpu"
    if str(name).lower() == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def gain_db(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(before, EPS) / np.maximum(after, EPS))


def quad_form(c: np.ndarray, g: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...ij,...j->...", np.asarray(c, dtype=np.float64), np.asarray(g, dtype=np.float64), np.asarray(c, dtype=np.float64))


def corrcoef_safe(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return float("nan")
    x = x[m]
    y = y[m]
    if float(np.std(x)) <= EPS or float(np.std(y)) <= EPS:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def r2_safe(y: np.ndarray, p: np.ndarray) -> float:
    yy = np.asarray(y, dtype=np.float64)
    pp = np.asarray(p, dtype=np.float64)
    ss_res = float(np.sum((yy - pp) ** 2))
    ss_tot = float(np.sum((yy - np.mean(yy, axis=0, keepdims=True)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, EPS))


def summarize_gain(gain: np.ndarray, prefix: str = "") -> Dict[str, Any]:
    g = np.asarray(gain, dtype=np.float64).reshape(-1)
    p = f"{prefix}_" if prefix else ""
    return {
        f"{p}n_samples": int(g.size),
        f"{p}full_phase_gain_db_mean": float(np.nanmean(g)) if g.size else float("nan"),
        f"{p}full_phase_gain_db_median": float(np.nanmedian(g)) if g.size else float("nan"),
        f"{p}full_phase_gain_db_p10": float(np.nanpercentile(g, 10)) if g.size else float("nan"),
        f"{p}full_phase_gain_db_p90": float(np.nanpercentile(g, 90)) if g.size else float("nan"),
        f"{p}frac_gain_gt_0": float(np.mean(g > 0.0)) if g.size else float("nan"),
        f"{p}frac_gain_gt_0p05": float(np.mean(g > 0.05)) if g.size else float("nan"),
        f"{p}frac_gain_gt_0p10": float(np.mean(g > 0.10)) if g.size else float("nan"),
        f"{p}frac_worse": float(np.mean(g < 0.0)) if g.size else float("nan"),
        f"{p}harmful_fraction": float(np.mean(g < 0.0)) if g.size else float("nan"),
    }


@dataclass
class SplitSpec:
    seed: int
    train_seq_pos: Tuple[int, ...]
    val_seq_pos: Tuple[int, ...]
    test_seq_pos: Tuple[int, ...]


class L128Cache:
    def __init__(self, path: Path, target_kind: str = "wfs_label"):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=True) as d:
            self.arrays = {k: d[k] for k in d.files if k != "metadata_json"}
            meta_raw = str(np.asarray(d["metadata_json"]).item()) if "metadata_json" in d.files else "{}"
        try:
            self.metadata = json.loads(meta_raw)
        except Exception:
            self.metadata = {}
        self.sequence_id = np.asarray(self.arrays["sequence_id"], dtype=np.int32)
        self.frame_id = np.asarray(self.arrays["frame_id"], dtype=np.int32)
        self.Nseq = int(self.frame_id.shape[0])
        self.L = int(self.frame_id.shape[1])
        self.flat_count = self.Nseq * self.L
        z_all = np.asarray(self.arrays["zernike_coeffs_wfs"], dtype=np.float32)
        if z_all.shape[-1] < 3:
            raise ValueError("cache needs zernike_coeffs_wfs with at least j2/j3")
        self.z = z_all[..., 1:3].astype(np.float32)
        self.c_true = (-self.z).astype(np.float32)
        self.dot = np.asarray(self.arrays["phase_dot_all"], dtype=np.float64)[..., 1:3]
        self.gram = np.asarray(self.arrays["phase_gram_all"], dtype=np.float64)[..., 1:3, 1:3]
        self.ss = np.asarray(self.arrays["phase_ss_before"], dtype=np.float64)
        self.nvalid = np.maximum(np.asarray(self.arrays["phase_nvalid"], dtype=np.float64), 1.0)
        if target_kind != "wfs_label":
            # Keep CLI compatibility. phase_ls j2/j3 target is not rebuilt here,
            # but phase metrics still use the stored metric pack.
            self.metadata["target_kind_note"] = "phase_ls requested; v1 smoke uses wfs_label coefficients with phase metric evaluation"

    def flat(self, seq_pos: int, t: int) -> int:
        return int(seq_pos) * self.L + int(t)

    def seq_t_from_flat(self, idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ii = np.asarray(idx, dtype=np.int64)
        return ii // self.L, ii % self.L

    def flat_indices_for_seq_pos(self, seq_pos: Sequence[int], warmup: int = 0) -> np.ndarray:
        inds: List[int] = []
        for s in seq_pos:
            for t in range(int(warmup), self.L):
                inds.append(self.flat(int(s), t))
        return np.asarray(inds, dtype=np.int64)

    def phase_gain_flat(self, flat_idx: np.ndarray, c_apply: np.ndarray) -> np.ndarray:
        idx = np.asarray(flat_idx, dtype=np.int64)
        s, t = self.seq_t_from_flat(idx)
        c = np.asarray(c_apply, dtype=np.float64).reshape(len(idx), 2)
        before = np.sqrt(np.maximum(self.ss[s, t], 0.0) / self.nvalid[s, t])
        after_ss = self.ss[s, t] + 2.0 * np.einsum("ni,ni->n", c, self.dot[s, t]) + quad_form(c, self.gram[s, t])
        after = np.sqrt(np.maximum(after_ss, 0.0) / self.nvalid[s, t])
        return gain_db(before, after)

    def target_flat(self, flat_idx: np.ndarray) -> np.ndarray:
        s, t = self.seq_t_from_flat(np.asarray(flat_idx, dtype=np.int64))
        return self.z[s, t].astype(np.float32)

    def feature_matrix(self, feature_group: str, image_size: int = 32, include_zbase: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[str]]:
        qpd = np.concatenate(
            [
                np.asarray(self.arrays["qpd_xy"], dtype=np.float32),
                np.asarray(self.arrays["qpd_quads"], dtype=np.float32),
                np.asarray(self.arrays["qpd_derived"], dtype=np.float32),
            ],
            axis=-1,
        )
        qpd_names = ["qpd_x", "qpd_y"] + [f"qpd_quad_{i}" for i in range(4)] + [
            "qpd_lr_balance",
            "qpd_tb_balance",
            "qpd_diag_tl_br",
            "qpd_diag_tr_bl",
        ]
        apd = np.asarray(self.arrays["apd_meas"], dtype=np.float32)
        env = np.asarray(self.arrays["env"], dtype=np.float32)
        sensor = np.asarray(self.arrays["sensor_vec"], dtype=np.float32)
        moments = np.asarray(self.arrays["swir_moments_crop"], dtype=np.float32)
        radial = np.asarray(self.arrays.get("swir_radial", moments[..., 17:25]), dtype=np.float32)
        quad = np.asarray(self.arrays.get("swir_quadrant", moments[..., 25:29]), dtype=np.float32)
        lowfreq = np.asarray(self.arrays.get("swir_lowfreq", moments[..., 29:37]), dtype=np.float32)
        pieces: List[np.ndarray] = []
        names: List[str] = []
        group = str(feature_group)
        if group in {"qpd_full_swir_moments", "qpd_apd_env_swir_moments", "all_compact_runtime", "raw_swir32_sensorfusion", "zbase_plus_raw_swir32"}:
            pieces += [qpd, moments]
            names += qpd_names + [f"swir_moment_{i}" for i in range(moments.shape[-1])]
        if group in {"qpd_apd_env_swir_moments", "all_compact_runtime", "raw_swir32_sensorfusion", "zbase_plus_raw_swir32"}:
            pieces += [apd, env]
            names += ["apd_meas"] + [f"env_{i}" for i in range(env.shape[-1])]
        if group in {"all_compact_runtime", "raw_swir32_sensorfusion", "zbase_plus_raw_swir32"}:
            pieces += [sensor, radial, quad, lowfreq]
            names += [f"sensor_{i}" for i in range(sensor.shape[-1])]
            names += [f"swir_radial_{i}" for i in range(radial.shape[-1])]
            names += [f"swir_quad_{i}" for i in range(quad.shape[-1])]
            names += [f"swir_lowfreq_{i}" for i in range(lowfreq.shape[-1])]
        if group in {"raw_swir32", "raw_swir32_sensorfusion", "zbase_plus_raw_swir32"}:
            key = "swir_16" if "swir_16" in self.arrays else f"swir_{int(image_size)}"
            img = np.asarray(self.arrays[key], dtype=np.float32)
            img = np.log1p(np.maximum(img, 0.0))
            flat = img.reshape(self.Nseq, self.L, -1)
            pieces.append(flat)
            names += [f"{key}_pix_{i}" for i in range(flat.shape[-1])]
        if include_zbase is not None and group in {"zbase_plus_raw_swir32"}:
            zb = np.asarray(include_zbase, dtype=np.float32).reshape(self.Nseq, self.L, 2)
            pieces.append(zb)
            names += ["zbase_j2", "zbase_j3"]
        if not pieces:
            pieces = [qpd, moments]
            names = qpd_names + [f"swir_moment_{i}" for i in range(moments.shape[-1])]
        x = np.concatenate(pieces, axis=-1).astype(np.float32)
        return x, names

    def images(self, image_size: int) -> np.ndarray:
        key = f"swir_{int(image_size)}"
        if key not in self.arrays:
            key = "swir_32" if "swir_32" in self.arrays else "swir_16"
        x = np.asarray(self.arrays[key], dtype=np.float32)
        x = np.log1p(np.maximum(x, 0.0))
        return x.astype(np.float32)


def make_split(data: L128Cache, seed: int) -> SplitSpec:
    seq_pos = np.arange(data.Nseq, dtype=np.int32)
    rng = np.random.default_rng(int(seed))
    sh = seq_pos.copy()
    rng.shuffle(sh)
    n = len(sh)
    if n < 3:
        raise RuntimeError(f"need at least 3 sequences for sequence-disjoint split, got {n}")
    n_val = max(1, int(round(0.15 * n)))
    n_test = max(1, int(round(0.15 * n)))
    n_train = max(1, n - n_val - n_test)
    if n_train + n_val + n_test > n:
        n_train = n - n_val - n_test
    tr = tuple(int(x) for x in sorted(sh[:n_train]))
    va = tuple(int(x) for x in sorted(sh[n_train : n_train + n_val]))
    te = tuple(int(x) for x in sorted(sh[n_train + n_val :]))
    return SplitSpec(int(seed), tr, va, te)


def latency_to_lag(latency: str) -> int:
    if latency == "zero_latency":
        return 0
    if latency == "one_frame_latency":
        return 1
    if latency.startswith("fixed_lag_"):
        return int(latency.split("_")[-1])
    return 0


class WindowDataset(Dataset):
    def __init__(
        self,
        data: L128Cache,
        seq_pos: Sequence[int],
        features: np.ndarray,
        target_norm: np.ndarray,
        window: int,
        latency: str,
    ):
        self.x = np.asarray(features, dtype=np.float32)
        self.y = np.asarray(target_norm, dtype=np.float32)
        self.window = int(window)
        self.lag = latency_to_lag(str(latency))
        self.examples: List[Tuple[int, int]] = []
        for s in seq_pos:
            for t in range(data.L):
                end = t - self.lag
                start = end - self.window + 1
                if start < 0:
                    continue
                self.examples.append((int(s), int(t)))
        self.flat_idx = np.asarray([data.flat(s, t) for s, t in self.examples], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> Tuple[Any, Any, Any]:
        s, t = self.examples[int(i)]
        end = t - self.lag
        start = end - self.window + 1
        return self.x[s, start : end + 1], self.y[s, t], np.int64(s * self.x.shape[1] + t)


class RawWindowDataset(Dataset):
    def __init__(
        self,
        data: L128Cache,
        seq_pos: Sequence[int],
        images: np.ndarray,
        sensor_features: np.ndarray,
        target_norm: np.ndarray,
        window: int,
        latency: str,
    ):
        self.img = np.asarray(images, dtype=np.float32)
        self.sensor = np.asarray(sensor_features, dtype=np.float32)
        self.y = np.asarray(target_norm, dtype=np.float32)
        self.window = int(window)
        self.lag = latency_to_lag(str(latency))
        self.examples: List[Tuple[int, int]] = []
        for s in seq_pos:
            for t in range(data.L):
                end = t - self.lag
                start = end - self.window + 1
                if start < 0:
                    continue
                self.examples.append((int(s), int(t)))
        self.flat_idx = np.asarray([data.flat(s, t) for s, t in self.examples], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> Tuple[Any, Any, Any, Any]:
        s, t = self.examples[int(i)]
        end = t - self.lag
        start = end - self.window + 1
        return self.img[s, start : end + 1, None, :, :], self.sensor[s, start : end + 1], self.y[s, t], np.int64(s * self.img.shape[1] + t)


class SeqDataset(Dataset):
    def __init__(self, data: L128Cache, seq_pos: Sequence[int], features: np.ndarray, target_norm: np.ndarray):
        self.seq_pos = list(map(int, seq_pos))
        self.x = np.asarray(features, dtype=np.float32)
        self.y = np.asarray(target_norm, dtype=np.float32)
        self.L = data.L

    def __len__(self) -> int:
        return len(self.seq_pos)

    def __getitem__(self, i: int) -> Tuple[Any, Any, Any]:
        s = self.seq_pos[int(i)]
        return self.x[s], self.y[s], np.int64(s)


class FeatureGRU(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, hidden: int = 96):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.gru(x)
        return self.head(y[:, -1])


class FeatureTCN(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, hidden: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, hidden, 3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, 3, padding=4, dilation=4),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, 3, padding=8, dilation=8),
            nn.GELU(),
        )
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x.transpose(1, 2))[..., : x.shape[1]]
        return self.head(y[:, :, -1])


class TSMixerSmall(nn.Module):
    def __init__(self, window: int, in_dim: int, out_dim: int = 2, hidden: int = 96):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.time = nn.Sequential(nn.LayerNorm(window), nn.Linear(window, window), nn.GELU(), nn.Linear(window, window))
        self.chan = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Linear(hidden * 2, hidden))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.in_proj(x)
        y = y + self.time(y.transpose(1, 2)).transpose(1, 2)
        y = y + self.chan(y)
        return self.head(y[:, -1])


class RawTemporalNet(nn.Module):
    def __init__(self, image_size: int, sensor_dim: int, out_dim: int = 2, hidden: int = 96, kind: str = "tcn"):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, hidden),
            nn.GELU(),
        )
        self.kind = kind
        in_dim = hidden + sensor_dim
        if kind == "gru":
            self.temporal = nn.GRU(in_dim, hidden, batch_first=True)
        else:
            self.temporal = nn.Sequential(
                nn.Conv1d(in_dim, hidden, 3, padding=2, dilation=2),
                nn.GELU(),
                nn.Conv1d(hidden, hidden, 3, padding=4, dilation=4),
                nn.GELU(),
            )
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, out_dim))

    def forward(self, img: torch.Tensor, sensor: torch.Tensor) -> torch.Tensor:
        b, w, c, h, ww = img.shape
        emb = self.encoder(img.reshape(b * w, c, h, ww)).reshape(b, w, -1)
        x = torch.cat([emb, sensor], dim=-1)
        if self.kind == "gru":
            y, _ = self.temporal(x)
            return self.head(y[:, -1])
        y = self.temporal(x.transpose(1, 2))[..., :w]
        return self.head(y[:, :, -1])


class SeqGRU(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.gru(x)
        return self.head(y)


class CausalConv1d(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, kernel: int, dilation: int):
        super().__init__()
        self.pad = (int(kernel) - 1) * int(dilation)
        self.conv = nn.Conv1d(in_dim, out_dim, kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class SeqTCN(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, hidden: int = 128):
        super().__init__()
        layers = []
        d = in_dim
        for dil in [1, 2, 4, 8, 16]:
            layers += [CausalConv1d(d, hidden, 3, dil), nn.GELU()]
            d = hidden
        self.net = nn.Sequential(*layers)
        self.head = nn.Conv1d(hidden, out_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x.transpose(1, 2))
        return self.head(y).transpose(1, 2)


class SeqTransformer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2, hidden: int = 128, layers: int = 2, heads: int = 4):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        enc_layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=heads, dim_feedforward=hidden * 4, dropout=0.05, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        mask = torch.triu(torch.ones((n, n), device=x.device, dtype=torch.bool), diagonal=1)
        y = self.enc(self.proj(x), mask=mask)
        return self.head(y)


class RidgePredictor:
    def __init__(self, w: np.ndarray, y_mean: np.ndarray, y_std: np.ndarray):
        self.w = np.asarray(w, dtype=np.float64)
        self.y_mean = np.asarray(y_mean, dtype=np.float64)
        self.y_std = np.asarray(y_std, dtype=np.float64)

    def predict(self, x: np.ndarray) -> np.ndarray:
        xx = np.asarray(x, dtype=np.float64)
        x_aug = np.concatenate([xx, np.ones((xx.shape[0], 1), dtype=np.float64)], axis=1)
        y_norm = x_aug @ self.w
        return (y_norm * self.y_std.reshape(1, -1) + self.y_mean.reshape(1, -1)).astype(np.float32)


def make_window_model(kind: str, window: int, in_dim: int, hidden: int) -> nn.Module:
    if kind in {"zrange_gru", "feature_gru"}:
        return FeatureGRU(in_dim, 2, hidden)
    if kind in {"zrange_tcn", "feature_tcn"}:
        return FeatureTCN(in_dim, 2, hidden)
    if kind in {"zrange_tsmixer", "tsmixer"}:
        return TSMixerSmall(int(window), in_dim, 2, hidden)
    return FeatureGRU(in_dim, 2, hidden)


def make_seq_model(kind: str, in_dim: int, hidden: int) -> nn.Module:
    if kind in {"long_gru", "zbase_context_gru"}:
        return SeqGRU(in_dim, 2, hidden)
    if kind in {"dilated_tcn128", "temporalconvnext1d", "zbase_context_tcn"}:
        return SeqTCN(in_dim, 2, hidden)
    if kind in {"causal_transformer_medium"}:
        return SeqTransformer(in_dim, 2, hidden=max(hidden, 160), layers=3, heads=4)
    if kind in {"causal_transformer_small", "zbase_context_transformer"}:
        return SeqTransformer(in_dim, 2, hidden=hidden, layers=2, heads=4)
    return SeqGRU(in_dim, 2, hidden)


def normalize_train(x: np.ndarray, train_seq: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tr = np.asarray(x[list(train_seq)], dtype=np.float32).reshape(-1, x.shape[-1])
    mean = tr.mean(axis=0)
    std = tr.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return ((x - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def normalize_target(data: L128Cache, train_seq: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tr = data.z[list(train_seq)].reshape(-1, 2)
    mean = tr.mean(axis=0)
    std = tr.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return ((data.z - mean.reshape(1, 1, 2)) / std.reshape(1, 1, 2)).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def denorm(y_norm: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (np.asarray(y_norm, dtype=np.float32) * std.reshape(1, -1) + mean.reshape(1, -1)).astype(np.float32)


def train_ridge_window(data: L128Cache, ds_train: WindowDataset, ds_eval: WindowDataset, y_mean: np.ndarray, y_std: np.ndarray, alpha: float = 1.0) -> Tuple[RidgePredictor, np.ndarray, np.ndarray]:
    def collect(ds: WindowDataset) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        idx: List[int] = []
        for i in range(len(ds)):
            x, y, flat = ds[i]
            xs.append(np.asarray(x, dtype=np.float32).reshape(-1))
            ys.append(np.asarray(y, dtype=np.float32).reshape(-1))
            idx.append(int(flat))
        return np.stack(xs), np.stack(ys), np.asarray(idx, dtype=np.int64)
    xtr, ytr, _ = collect(ds_train)
    xev, _yev, iev = collect(ds_eval)
    x_aug = np.concatenate([xtr, np.ones((xtr.shape[0], 1), dtype=np.float32)], axis=1).astype(np.float64)
    reg = float(alpha) * np.eye(x_aug.shape[1], dtype=np.float64)
    reg[-1, -1] = 1e-8
    w = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ ytr.astype(np.float64))
    model = RidgePredictor(w, y_mean, y_std)
    pred = model.predict(xev)
    return model, iev, pred


def train_window_torch(
    model: nn.Module,
    ds_train: Dataset,
    ds_val: Dataset,
    ds_test: Dataset,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    args: argparse.Namespace,
    raw: bool = False,
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]], Dict[str, Any]]:
    device = torch.device(resolve_device(str(args.device)))
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    bs = max(1, int(args.batch_size))
    train_loader = DataLoader(ds_train, batch_size=bs, shuffle=True)
    val_loader = DataLoader(ds_val, batch_size=bs, shuffle=False)
    test_loader = DataLoader(ds_test, batch_size=bs, shuffle=False)
    history: List[Dict[str, Any]] = []
    max_batches = int(args.max_train_batches)
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        losses: List[float] = []
        for bi, batch in enumerate(train_loader):
            if max_batches > 0 and bi >= max_batches:
                break
            if raw:
                img, sensor, y, _flat = batch
                pred = model(img.to(device).float(), sensor.to(device).float())
            else:
                x, y, _flat = batch
                pred = model(x.to(device).float())
            loss = F.smooth_l1_loss(pred, y.to(device).float())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach().cpu().item()))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else float("nan")})

    def predict(loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        model.eval()
        preds: List[np.ndarray] = []
        idxs: List[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                if raw:
                    img, sensor, _y, flat = batch
                    p = model(img.to(device).float(), sensor.to(device).float())
                else:
                    x, _y, flat = batch
                    p = model(x.to(device).float())
                preds.append(p.detach().cpu().numpy().astype(np.float32))
                idxs.append(np.asarray(flat, dtype=np.int64))
        if not preds:
            return np.zeros((0,), dtype=np.int64), np.zeros((0, 2), dtype=np.float32)
        pred_norm = np.concatenate(preds, axis=0)
        return np.concatenate(idxs, axis=0), denorm(pred_norm, y_mean, y_std)

    pred = {
        "train_idx": predict(DataLoader(ds_train, batch_size=bs, shuffle=False))[0],
        "train_pred": predict(DataLoader(ds_train, batch_size=bs, shuffle=False))[1],
        "val_idx": predict(val_loader)[0],
        "val_pred": predict(val_loader)[1],
        "test_idx": predict(test_loader)[0],
        "test_pred": predict(test_loader)[1],
    }
    stats = {"n_parameters": int(sum(p.numel() for p in model.parameters()))}
    return pred, history, stats


def train_seq_torch(
    model: nn.Module,
    ds_train: SeqDataset,
    ds_val: SeqDataset,
    ds_test: SeqDataset,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]], Dict[str, Any]]:
    device = torch.device(resolve_device(str(args.device)))
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    bs = max(1, int(args.batch_size))
    train_loader = DataLoader(ds_train, batch_size=min(bs, len(ds_train)), shuffle=True)
    max_batches = int(args.max_train_batches)
    history: List[Dict[str, Any]] = []
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        losses: List[float] = []
        for bi, (x, y, _seq) in enumerate(train_loader):
            if max_batches > 0 and bi >= max_batches:
                break
            pred = model(x.to(device).float())
            loss = F.smooth_l1_loss(pred, y.to(device).float())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach().cpu().item()))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else float("nan")})

    def predict(ds: SeqDataset) -> Tuple[np.ndarray, np.ndarray]:
        loader = DataLoader(ds, batch_size=min(bs, max(1, len(ds))), shuffle=False)
        model.eval()
        idxs: List[int] = []
        preds: List[np.ndarray] = []
        with torch.no_grad():
            for x, _y, seq in loader:
                p = model(x.to(device).float()).detach().cpu().numpy().astype(np.float32)
                seq_np = np.asarray(seq, dtype=np.int64)
                for bi, s in enumerate(seq_np):
                    for t in range(p.shape[1]):
                        idxs.append(int(s) * ds.L + t)
                    preds.append(p[bi])
        if not preds:
            return np.zeros((0,), dtype=np.int64), np.zeros((0, 2), dtype=np.float32)
        pred_norm = np.concatenate(preds, axis=0)
        return np.asarray(idxs, dtype=np.int64), denorm(pred_norm, y_mean, y_std)

    pred = {
        "train_idx": predict(ds_train)[0],
        "train_pred": predict(ds_train)[1],
        "val_idx": predict(ds_val)[0],
        "val_pred": predict(ds_val)[1],
        "test_idx": predict(ds_test)[0],
        "test_pred": predict(ds_test)[1],
    }
    stats = {"n_parameters": int(sum(p.numel() for p in model.parameters()))}
    return pred, history, stats


def select_gamma_for_split(data: L128Cache, split_idx: np.ndarray, pred_idx: np.ndarray, z_pred: np.ndarray, gamma_grid: Sequence[float]) -> Tuple[float, Dict[str, Any]]:
    pred_map = {int(i): np.asarray(p, dtype=np.float32) for i, p in zip(pred_idx.tolist(), z_pred)}
    best_g = 0.0
    best_metrics: Dict[str, Any] = {}
    best_mean = -1e30
    for gamma in gamma_grid:
        c = np.zeros((len(split_idx), 2), dtype=np.float32)
        for j, flat in enumerate(split_idx.tolist()):
            if int(flat) in pred_map:
                c[j] = -float(gamma) * pred_map[int(flat)]
        gain = data.phase_gain_flat(split_idx, c)
        m = float(np.nanmean(gain)) if gain.size else float("nan")
        if m > best_mean:
            best_mean = m
            best_g = float(gamma)
            best_metrics = summarize_gain(gain)
    return best_g, best_metrics


def evaluate_predictions(
    data: L128Cache,
    split_name: str,
    split_seq: Sequence[int],
    pred_idx: np.ndarray,
    z_pred: np.ndarray,
    gamma: float,
    common: Mapping[str, Any],
    warmup: int = 0,
) -> Dict[str, Any]:
    all_idx = data.flat_indices_for_seq_pos(split_seq, warmup=0)
    pred_idx = np.asarray(pred_idx, dtype=np.int64)
    z_pred = np.asarray(z_pred, dtype=np.float32).reshape(len(pred_idx), 2)
    pred_map = {int(i): z_pred[j] for j, i in enumerate(pred_idx.tolist())}
    c_all = np.zeros((len(all_idx), 2), dtype=np.float32)
    active_mask = np.zeros(len(all_idx), dtype=bool)
    for j, flat in enumerate(all_idx.tolist()):
        if int(flat) in pred_map:
            s, t = data.seq_t_from_flat(np.asarray([flat], dtype=np.int64))
            if int(t[0]) >= int(warmup):
                c_all[j] = -float(gamma) * pred_map[int(flat)]
                active_mask[j] = True
    gain_all = data.phase_gain_flat(all_idx, c_all)
    active_idx = all_idx[active_mask]
    active_c = c_all[active_mask]
    gain_active = data.phase_gain_flat(active_idx, active_c) if len(active_idx) else np.zeros((0,), dtype=np.float32)
    exact_c = data.c_true.reshape(-1, 2)[all_idx]
    exact_gain = data.phase_gain_flat(all_idx, exact_c)
    row: Dict[str, Any] = {
        **common,
        "split": split_name,
        "eval_split": split_name,
        "selected_gamma": float(gamma),
        "coverage": float(np.mean(active_mask)) if len(active_mask) else 0.0,
        "active_frame_count": int(np.sum(active_mask)),
        "total_frame_count": int(len(all_idx)),
        "warmup": int(warmup),
        "oracle_j2j3_gain_db_mean": float(np.nanmean(exact_gain)) if exact_gain.size else float("nan"),
        "oracle_recovery_fraction": float(np.nanmean(gain_all) / max(float(np.nanmean(exact_gain)), EPS)) if exact_gain.size else float("nan"),
        **summarize_gain(gain_all),
        **summarize_gain(gain_active, prefix="corrected_only"),
    }
    if len(pred_idx):
        z_true = data.target_flat(pred_idx)
        row.update(
            {
                "coeff_rmse": float(np.sqrt(np.mean((z_true - z_pred) ** 2))),
                "coeff_r2": r2_safe(z_true, z_pred),
                "coeff_pearson": corrcoef_safe(z_true, z_pred),
                "j2_pearson": corrcoef_safe(z_true[:, 0], z_pred[:, 0]),
                "j3_pearson": corrcoef_safe(z_true[:, 1], z_pred[:, 1]),
                "sign_accuracy": float(np.mean(np.sign(z_true) == np.sign(z_pred))),
                "quadrant_accuracy": float(np.mean((np.sign(z_true[:, 0]) == np.sign(z_pred[:, 0])) & (np.sign(z_true[:, 1]) == np.sign(z_pred[:, 1])))),
            }
        )
    else:
        row.update({"coeff_rmse": float("nan"), "coeff_r2": float("nan"), "coeff_pearson": float("nan")})
    return row


def append_history(rows: List[Dict[str, Any]], history: Sequence[Mapping[str, Any]], common: Mapping[str, Any]) -> None:
    for h in history:
        rows.append({**common, **dict(h)})


def run_baseline_replay(data: L128Cache, split: SplitSpec, args: argparse.Namespace, out_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], np.ndarray, Dict[str, Any], List[Dict[str, Any]]]:
    gamma_grid = parse_float_list(args.gamma_grid)
    y_norm, y_mean, y_std = normalize_target(data, split.train_seq_pos)
    rows_all: List[Dict[str, Any]] = []
    selected_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    history_rows: List[Dict[str, Any]] = []
    zbase_pred_all = np.zeros((data.Nseq, data.L, 2), dtype=np.float32)
    best_val = -1e30
    best_pack: Dict[str, Any] = {}

    models = list(args.models)
    if bool(args.smoke):
        models = [m for m in models if m in {"zrange_gru", "qpd_full_swir_moments_ridge"}][:2] or ["zrange_gru"]
    baseline_models = [m for m in models if m.startswith("zrange_") or m in {"qpd_full_swir_moments_ridge", "qpd_full_swir_moments_pls"}]
    if not baseline_models:
        baseline_models = ["zrange_gru"]
    feature_groups = [g for g in args.feature_groups if g in {"qpd_full_swir_moments", "qpd_apd_env_swir_moments", "all_compact_runtime"}] or ["qpd_full_swir_moments"]
    windows = [int(w) for w in args.windows]
    latencies = list(args.latencies)
    if bool(args.smoke):
        feature_groups = feature_groups[:1]
        windows = [windows[0]]
        latencies = latencies[:1]

    for seed in args.seeds:
        set_seed(int(seed))
        for fg in feature_groups:
            x_raw, feature_names = data.feature_matrix(fg, image_size=int(args.image_sizes[0]))
            x, x_mean, x_std = normalize_train(x_raw, split.train_seq_pos)
            for model_name in baseline_models:
                for window in windows:
                    for latency in latencies:
                        train_ds = WindowDataset(data, split.train_seq_pos, x, y_norm, int(window), latency)
                        val_ds = WindowDataset(data, split.val_seq_pos, x, y_norm, int(window), latency)
                        test_ds = WindowDataset(data, split.test_seq_pos, x, y_norm, int(window), latency)
                        if len(train_ds) == 0 or len(val_ds) == 0 or len(test_ds) == 0:
                            continue
                        common = {
                            "protocol": "baseline_replay_l128",
                            "model": model_name,
                            "feature_group": fg,
                            "window": int(window),
                            "latency": latency,
                            "seed": int(seed),
                            "runtime_valid_input": True,
                            "latency_not_realtime_if_applicable": latency.startswith("fixed_lag_"),
                        }
                        if model_name in {"qpd_full_swir_moments_ridge", "qpd_full_swir_moments_pls"}:
                            ridge, val_idx, val_pred = train_ridge_window(data, train_ds, val_ds, y_mean, y_std, alpha=1.0)
                            _ridge2, test_idx, test_pred = train_ridge_window(data, train_ds, test_ds, y_mean, y_std, alpha=1.0)
                            _ridge3, train_idx, train_pred = train_ridge_window(data, train_ds, train_ds, y_mean, y_std, alpha=1.0)
                            pred_pack = {"train_idx": train_idx, "train_pred": train_pred, "val_idx": val_idx, "val_pred": val_pred, "test_idx": test_idx, "test_pred": test_pred}
                            stats = {"n_parameters": int(ridge.w.size), "model_note": "closed_form_ridge_window_flattened"}
                            hist = [{"epoch": 0, "train_loss": float("nan"), "note": "closed_form_ridge"}]
                        else:
                            model = make_window_model(model_name, int(window), x.shape[-1], int(args.hidden))
                            pred_pack, hist, stats = train_window_torch(model, train_ds, val_ds, test_ds, y_mean, y_std, args, raw=False)
                        append_history(history_rows, hist, {**common, **stats})
                        val_split_idx = data.flat_indices_for_seq_pos(split.val_seq_pos)
                        gamma, val_metrics = select_gamma_for_split(data, val_split_idx, pred_pack["val_idx"], pred_pack["val_pred"], gamma_grid)
                        row_val = evaluate_predictions(data, "val", split.val_seq_pos, pred_pack["val_idx"], pred_pack["val_pred"], gamma, {**common, **stats, "selector": "validation_selected_gamma"})
                        row_test = evaluate_predictions(data, "test", split.test_seq_pos, pred_pack["test_idx"], pred_pack["test_pred"], gamma, {**common, **stats, "selector": "validation_selected_gamma"})
                        row_val["selected_by_val_full_phase_gain_db_mean"] = float(row_val["full_phase_gain_db_mean"])
                        row_test["selected_by_val_full_phase_gain_db_mean"] = float(row_val["full_phase_gain_db_mean"])
                        rows_all += [row_val, row_test]
                        selected_rows += [row_val, row_test]
                        test_rows.append(row_test)
                        if float(row_val["full_phase_gain_db_mean"]) > best_val:
                            best_val = float(row_val["full_phase_gain_db_mean"])
                            best_pack = {
                                "common": {**common, **stats},
                                "gamma": gamma,
                                "row_val": row_val,
                                "row_test": row_test,
                                "pred_pack": pred_pack,
                                "feature_names": feature_names,
                                "x_mean": x_mean,
                                "x_std": x_std,
                            }
                        if bool(args.smoke) and len(test_rows) >= 1:
                            break
                    if bool(args.smoke) and len(test_rows) >= 1:
                        break
                if bool(args.smoke) and len(test_rows) >= 1:
                    break
            if bool(args.smoke) and len(test_rows) >= 1:
                break
        if bool(args.smoke) and len(test_rows) >= 1:
            break

    if best_pack:
        pred_pack = best_pack["pred_pack"]
        for key_idx, key_pred in [("train_idx", "train_pred"), ("val_idx", "val_pred"), ("test_idx", "test_pred")]:
            idx = pred_pack[key_idx]
            pred = pred_pack[key_pred]
            for flat, z in zip(idx.tolist(), pred):
                s = int(flat) // data.L
                t = int(flat) % data.L
                zbase_pred_all[s, t] = z
        np.savez_compressed(
            out_dir / "zbase_predictions_best.npz",
            z_base=zbase_pred_all.astype(np.float32),
            selected_gamma=np.asarray(float(best_pack["gamma"]), dtype=np.float32),
            selected_common_json=np.asarray(json.dumps(jsonable(best_pack["common"]))),
        )
    return rows_all, selected_rows, test_rows, zbase_pred_all, best_pack, history_rows


def run_rawswir_local(data: L128Cache, split: SplitSpec, args: argparse.Namespace, zbase_pred: np.ndarray) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    if torch is None:
        return [], [], [{"protocol": "rawswir_local_temporal", "status": "skipped", "reason": "torch unavailable"}]
    gamma_grid = parse_float_list(args.gamma_grid)
    y_norm, y_mean, y_std = normalize_target(data, split.train_seq_pos)
    rows: List[Dict[str, Any]] = []
    history_rows: List[Dict[str, Any]] = []
    collapse_rows: List[Dict[str, Any]] = []
    models = [m for m in args.models if m in {"wfnet16_tcn", "wfnet32_tcn", "wfnet32_gru", "swir32_sensor_tcn", "swir16_32_multiscale_tcn", "convgru32", "tinyvideoresnet32", "tinytemporalunet1d"}]
    if not models:
        models = ["wfnet16_tcn"] if bool(args.smoke) else ["wfnet32_tcn"]
    if bool(args.smoke):
        models = models[:1]
    windows = [int(w) for w in args.windows if int(w) in {8, 16, 32, 64}] or [8]
    if bool(args.smoke):
        windows = [min(windows)]
    latencies = list(args.latencies)
    if bool(args.smoke):
        latencies = latencies[:1]
    for model_name in models:
        image_size = 16 if "16" in model_name else 32
        if image_size not in [int(x) for x in args.image_sizes] and f"swir_{image_size}" not in data.arrays:
            image_size = int(args.image_sizes[0])
        images = data.images(image_size)
        sensor_raw, _names = data.feature_matrix("all_compact_runtime", image_size=image_size)
        sensor, _m, _s = normalize_train(sensor_raw, split.train_seq_pos)
        for window in windows:
            for latency in latencies:
                train_ds = RawWindowDataset(data, split.train_seq_pos, images, sensor, y_norm, window, latency)
                val_ds = RawWindowDataset(data, split.val_seq_pos, images, sensor, y_norm, window, latency)
                test_ds = RawWindowDataset(data, split.test_seq_pos, images, sensor, y_norm, window, latency)
                if len(train_ds) == 0 or len(val_ds) == 0 or len(test_ds) == 0:
                    continue
                kind = "gru" if "gru" in model_name else "tcn"
                model = RawTemporalNet(image_size, sensor.shape[-1], 2, int(args.hidden), kind=kind)
                pred_pack, hist, stats = train_window_torch(model, train_ds, val_ds, test_ds, y_mean, y_std, args, raw=True)
                common = {
                    "protocol": "rawswir_local_temporal",
                    "model": model_name,
                    "feature_group": "raw_swir32_sensorfusion" if image_size >= 32 else "raw_swir16_sensorfusion",
                    "window": int(window),
                    "latency": latency,
                    "seed": int(args.seeds[0]),
                    "runtime_valid_input": True,
                    "latency_not_realtime_if_applicable": latency.startswith("fixed_lag_"),
                    **stats,
                    "selector": "validation_selected_gamma",
                }
                append_history(history_rows, hist, common)
                gamma, _ = select_gamma_for_split(data, data.flat_indices_for_seq_pos(split.val_seq_pos), pred_pack["val_idx"], pred_pack["val_pred"], gamma_grid)
                val_row = evaluate_predictions(data, "val", split.val_seq_pos, pred_pack["val_idx"], pred_pack["val_pred"], gamma, common)
                test_row = evaluate_predictions(data, "test", split.test_seq_pos, pred_pack["test_idx"], pred_pack["test_pred"], gamma, common)
                val_row["selected_by_val_full_phase_gain_db_mean"] = float(val_row["full_phase_gain_db_mean"])
                test_row["selected_by_val_full_phase_gain_db_mean"] = float(val_row["full_phase_gain_db_mean"])
                rows += [val_row, test_row]
                collapse_rows.append({"protocol": "rawswir_local_temporal", "model": model_name, "latent_pred_std": float(np.std(pred_pack["val_pred"])), "selected_gamma": gamma})
                if bool(args.smoke):
                    return rows, history_rows, collapse_rows
    return rows, history_rows, collapse_rows


def run_seq_family(data: L128Cache, split: SplitSpec, args: argparse.Namespace, protocol: str, zbase_pred: np.ndarray) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    if torch is None:
        return [], [], [{"protocol": protocol, "status": "skipped", "reason": "torch unavailable"}]
    gamma_grid = parse_float_list(args.gamma_grid)
    y_norm, y_mean, y_std = normalize_target(data, split.train_seq_pos)
    rows: List[Dict[str, Any]] = []
    history_rows: List[Dict[str, Any]] = []
    collapse_rows: List[Dict[str, Any]] = []
    if protocol == "zbase_anchored_context":
        allowed_models = {"zbase_context_gru", "zbase_context_tcn", "zbase_context_transformer"}
        fg_default = "zbase_plus_raw_swir32"
    else:
        allowed_models = {"long_gru", "dilated_tcn128", "causal_transformer_small", "causal_transformer_medium", "temporalconvnext1d", "perceiver_temporal_lite"}
        fg_default = "all_compact_runtime"
    models = [m for m in args.models if m in allowed_models] or ([next(iter(allowed_models))])
    if bool(args.smoke):
        models = models[:1]
    feature_groups = [g for g in args.feature_groups if g in {"all_compact_runtime", "raw_swir32_sensorfusion", "zbase_plus_raw_swir32"}] or [fg_default]
    if protocol == "zbase_anchored_context":
        priority = {"zbase_plus_raw_swir32": 0, "all_compact_runtime": 1, "raw_swir32_sensorfusion": 2}
        feature_groups = sorted(feature_groups, key=lambda g: priority.get(g, 99))
    if bool(args.smoke):
        feature_groups = [feature_groups[0]]
    warmups = [int(w) for w in args.warmup_grid]
    if bool(args.smoke):
        warmups = [0, 8]
    for fg in feature_groups:
        x_raw, _names = data.feature_matrix(fg, image_size=int(args.image_sizes[0]), include_zbase=zbase_pred)
        x, _mean, _std = normalize_train(x_raw, split.train_seq_pos)
        for model_name in models:
            model = make_seq_model(model_name, x.shape[-1], int(args.hidden))
            train_ds = SeqDataset(data, split.train_seq_pos, x, y_norm)
            val_ds = SeqDataset(data, split.val_seq_pos, x, y_norm)
            test_ds = SeqDataset(data, split.test_seq_pos, x, y_norm)
            pred_pack, hist, stats = train_seq_torch(model, train_ds, val_ds, test_ds, y_mean, y_std, args)
            common_base = {
                "protocol": protocol,
                "model": model_name,
                "feature_group": fg,
                "window": data.L,
                "latency": "zero_latency",
                "seed": int(args.seeds[0]),
                "runtime_valid_input": True,
                "latency_not_realtime_if_applicable": False,
                **stats,
            }
            append_history(history_rows, hist, common_base)
            for warmup in warmups:
                if protocol == "zbase_anchored_context":
                    beta_grid = parse_float_list(args.beta_grid)
                    gamma_context_grid = parse_float_list(args.context_gamma_grid)
                    # Identity-safe validation: candidate includes beta=0, gamma=1.
                    best_val = -1e30
                    best_beta = 0.0
                    best_cgamma = 1.0
                    best_gamma = 1.0
                    best_pred_val = pred_pack["val_pred"]
                    for beta in beta_grid:
                        for cg in gamma_context_grid:
                            z_val = []
                            for flat, dz in zip(pred_pack["val_idx"].tolist(), pred_pack["val_pred"]):
                                s, t = divmod(int(flat), data.L)
                                z_val.append(float(cg) * zbase_pred[s, t] + float(beta) * dz)
                            z_val = np.asarray(z_val, dtype=np.float32)
                            gsel, met = select_gamma_for_split(data, data.flat_indices_for_seq_pos(split.val_seq_pos), pred_pack["val_idx"], z_val, gamma_grid)
                            val_mean = float(met.get("full_phase_gain_db_mean", -1e30))
                            if val_mean > best_val:
                                best_val = val_mean
                                best_beta = float(beta)
                                best_cgamma = float(cg)
                                best_gamma = float(gsel)
                                best_pred_val = z_val
                    z_test = []
                    for flat, dz in zip(pred_pack["test_idx"].tolist(), pred_pack["test_pred"]):
                        s, t = divmod(int(flat), data.L)
                        z_test.append(best_cgamma * zbase_pred[s, t] + best_beta * dz)
                    z_test = np.asarray(z_test, dtype=np.float32)
                    z_val = best_pred_val
                    common = {**common_base, "selector": "identity_safe_context_grid", "context_beta": best_beta, "context_gamma": best_cgamma}
                    gamma = best_gamma
                else:
                    gamma, _ = select_gamma_for_split(data, data.flat_indices_for_seq_pos(split.val_seq_pos), pred_pack["val_idx"], pred_pack["val_pred"], gamma_grid)
                    z_val = pred_pack["val_pred"]
                    z_test = pred_pack["test_pred"]
                    common = {**common_base, "selector": "validation_selected_gamma"}
                val_row = evaluate_predictions(data, "val", split.val_seq_pos, pred_pack["val_idx"], z_val, gamma, common, warmup=warmup)
                test_row = evaluate_predictions(data, "test", split.test_seq_pos, pred_pack["test_idx"], z_test, gamma, common, warmup=warmup)
                val_row["selected_by_val_full_phase_gain_db_mean"] = float(val_row["full_phase_gain_db_mean"])
                test_row["selected_by_val_full_phase_gain_db_mean"] = float(val_row["full_phase_gain_db_mean"])
                rows += [val_row, test_row]
            collapse_rows.append({"protocol": protocol, "model": model_name, "pred_std": float(np.std(pred_pack["val_pred"])), "feature_group": fg})
            if bool(args.smoke):
                return rows, history_rows, collapse_rows
    return rows, history_rows, collapse_rows


def run_upper_bounds(data: L128Cache, split: SplitSpec) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for split_name, seqs in [("val", split.val_seq_pos), ("test", split.test_seq_pos)]:
        idx = data.flat_indices_for_seq_pos(seqs)
        s, t = data.seq_t_from_flat(idx)
        z_prev = np.zeros((len(idx), 2), dtype=np.float32)
        for i, (ss, tt) in enumerate(zip(s, t)):
            z_prev[i] = data.z[ss, max(int(tt) - 1, 0)]
        gain_prev = data.phase_gain_flat(idx, -z_prev)
        z_anchor = np.zeros((len(idx), 2), dtype=np.float32)
        for i, (ss, _tt) in enumerate(zip(s, t)):
            z_anchor[i] = np.mean(data.z[ss, : min(3, data.L)], axis=0)
        gain_anchor = data.phase_gain_flat(idx, -z_anchor)
        rows.append({"protocol": "upper_bounds", "model": "label_history_oracle_prev_z", "split": split_name, "runtime_valid_input": False, "reason": "true previous z labels used", **summarize_gain(gain_prev)})
        rows.append({"protocol": "upper_bounds", "model": "one_label_anchor_upper", "split": split_name, "runtime_valid_input": False, "reason": "true z at sequence start used", **summarize_gain(gain_anchor)})
        rows.append({"protocol": "upper_bounds", "model": "bidirectional_sensor_upper", "split": split_name, "runtime_valid_input": False, "status": "placeholder", "reason": "future-frame model intentionally not trained in lightweight v1 smoke"})
    return rows


def run_selfsup_pretrain_metrics(data: L128Cache, split: SplitSpec, args: argparse.Namespace) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if torch is None:
        return [{"protocol": "selfsup_then_supervised", "stage": "selfsup_pretrain", "status": "skipped", "reason": "torch unavailable"}]
    x_raw, _names = data.feature_matrix("all_compact_runtime", image_size=int(args.image_sizes[0]))
    x, _mean, _std = normalize_train(x_raw, split.train_seq_pos)
    train_ds = SeqDataset(data, split.train_seq_pos, x, x[..., :2])
    val_ds = SeqDataset(data, split.val_seq_pos, x, x[..., :2])
    in_dim = x.shape[-1]
    device = torch.device(resolve_device(str(args.device)))
    model = SeqGRU(in_dim, out_dim=in_dim, hidden=int(args.hidden)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    train_loader = DataLoader(train_ds, batch_size=min(max(1, int(args.batch_size)), max(1, len(train_ds))), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(max(1, int(args.batch_size)), max(1, len(val_ds))), shuffle=False)
    max_batches = int(args.max_train_batches)
    for epoch in range(1, int(args.selfsup_epochs) + 1):
        model.train()
        losses: List[float] = []
        for bi, (xb, _yb, _seq) in enumerate(train_loader):
            if max_batches > 0 and bi >= max_batches:
                break
            xb = xb.to(device).float()
            pred = model(xb)
            loss = F.smooth_l1_loss(pred[:, :-1], xb[:, 1:])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach().cpu().item()))
        model.eval()
        val_losses: List[float] = []
        with torch.no_grad():
            for xb, _yb, _seq in val_loader:
                xb = xb.to(device).float()
                pred = model(xb)
                val_losses.append(float(F.smooth_l1_loss(pred[:, :-1], xb[:, 1:]).detach().cpu().item()))
        rows.append(
            {
                "protocol": "selfsup_then_supervised",
                "stage": "selfsup_pretrain",
                "selfsup_task": "next_feature",
                "epoch": int(epoch),
                "train_loss": float(np.mean(losses)) if losses else float("nan"),
                "val_loss": float(np.mean(val_losses)) if val_losses else float("nan"),
                "runtime_valid_input": True,
                "n_parameters": int(sum(p.numel() for p in model.parameters())),
                "note": "next-frame runtime feature prediction; weights are not transferred in this lightweight v1",
            }
        )
    return rows


def run_selfsup_then_supervised(
    data: L128Cache,
    split: SplitSpec,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    if torch is None:
        return [], [], [{"protocol": "selfsup_then_supervised", "status": "skipped", "reason": "torch unavailable"}], []
    gamma_grid = parse_float_list(args.gamma_grid)
    x_raw, _names = data.feature_matrix("all_compact_runtime", image_size=int(args.image_sizes[0]))
    x, _mean, _std = normalize_train(x_raw, split.train_seq_pos)
    y_norm, y_mean, y_std = normalize_target(data, split.train_seq_pos)
    train_ds_x = SeqDataset(data, split.train_seq_pos, x, x[..., :2])
    val_ds_x = SeqDataset(data, split.val_seq_pos, x, x[..., :2])
    train_ds = SeqDataset(data, split.train_seq_pos, x, y_norm)
    val_ds = SeqDataset(data, split.val_seq_pos, x, y_norm)
    test_ds = SeqDataset(data, split.test_seq_pos, x, y_norm)
    in_dim = x.shape[-1]
    device = torch.device(resolve_device(str(args.device)))
    pre_model = SeqGRU(in_dim, out_dim=in_dim, hidden=int(args.hidden)).to(device)
    opt = torch.optim.AdamW(pre_model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    train_loader = DataLoader(train_ds_x, batch_size=min(max(1, int(args.batch_size)), max(1, len(train_ds_x))), shuffle=True)
    val_loader = DataLoader(val_ds_x, batch_size=min(max(1, int(args.batch_size)), max(1, len(val_ds_x))), shuffle=False)
    max_batches = int(args.max_train_batches)
    pretrain_rows: List[Dict[str, Any]] = []
    for epoch in range(1, int(args.selfsup_epochs) + 1):
        pre_model.train()
        losses: List[float] = []
        for bi, (xb, _yb, _seq) in enumerate(train_loader):
            if max_batches > 0 and bi >= max_batches:
                break
            xb = xb.to(device).float()
            pred = pre_model(xb)
            loss = F.smooth_l1_loss(pred[:, :-1], xb[:, 1:])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pre_model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach().cpu().item()))
        pre_model.eval()
        val_losses: List[float] = []
        with torch.no_grad():
            for xb, _yb, _seq in val_loader:
                xb = xb.to(device).float()
                pred = pre_model(xb)
                val_losses.append(float(F.smooth_l1_loss(pred[:, :-1], xb[:, 1:]).detach().cpu().item()))
        pretrain_rows.append(
            {
                "protocol": "selfsup_then_supervised",
                "stage": "selfsup_pretrain",
                "selfsup_task": "next_feature",
                "epoch": int(epoch),
                "train_loss": float(np.mean(losses)) if losses else float("nan"),
                "val_loss": float(np.mean(val_losses)) if val_losses else float("nan"),
                "runtime_valid_input": True,
                "n_parameters": int(sum(p.numel() for p in pre_model.parameters())),
                "note": "next-frame runtime feature prediction; GRU weights transferred to supervised head",
            }
        )

    sup_model = SeqGRU(in_dim, out_dim=2, hidden=int(args.hidden))
    sup_model.gru.load_state_dict(pre_model.gru.state_dict())
    pred_pack, hist, stats = train_seq_torch(sup_model, train_ds, val_ds, test_ds, y_mean, y_std, args)
    rows: List[Dict[str, Any]] = []
    collapse: List[Dict[str, Any]] = []
    common_base = {
        "protocol": "selfsup_then_supervised",
        "model": "long_gru_selfsup_next_feature",
        "feature_group": "all_compact_runtime",
        "window": data.L,
        "latency": "zero_latency",
        "seed": int(args.seeds[0]),
        "runtime_valid_input": True,
        "pretrained_from_selfsup": True,
        "latency_not_realtime_if_applicable": False,
        **stats,
    }
    for warmup in ([0, 8] if bool(args.smoke) else [int(w) for w in args.warmup_grid]):
        gamma, _ = select_gamma_for_split(data, data.flat_indices_for_seq_pos(split.val_seq_pos), pred_pack["val_idx"], pred_pack["val_pred"], gamma_grid)
        common = {**common_base, "selector": "selfsup_pretrain_then_val_gamma"}
        val_row = evaluate_predictions(data, "val", split.val_seq_pos, pred_pack["val_idx"], pred_pack["val_pred"], gamma, common, warmup=warmup)
        test_row = evaluate_predictions(data, "test", split.test_seq_pos, pred_pack["test_idx"], pred_pack["test_pred"], gamma, common, warmup=warmup)
        val_row["selected_by_val_full_phase_gain_db_mean"] = float(val_row["full_phase_gain_db_mean"])
        test_row["selected_by_val_full_phase_gain_db_mean"] = float(val_row["full_phase_gain_db_mean"])
        rows += [val_row, test_row]
    collapse.append({"protocol": "selfsup_then_supervised", "model": "long_gru_selfsup_next_feature", "pred_std": float(np.std(pred_pack["val_pred"])), "feature_group": "all_compact_runtime"})
    hist_rows = [{**common_base, **h} for h in hist]
    return rows, hist_rows, collapse, pretrain_rows


def run_null_controls(data: L128Cache, split: SplitSpec, gamma_grid: Sequence[float], zbase_pred: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(int(split.seed) + 5501)
    train_idx = data.flat_indices_for_seq_pos(split.train_seq_pos)
    train_z_mean = np.mean(data.target_flat(train_idx), axis=0)
    for split_name, seqs in [("val", split.val_seq_pos), ("test", split.test_seq_pos)]:
        idx = data.flat_indices_for_seq_pos(seqs)
        z_true = data.target_flat(idx)
        controls = {
            "zero_correction": np.zeros_like(z_true),
            "train_mean_z": np.tile(train_z_mean.reshape(1, 2), (len(idx), 1)),
            "exact_j2j3_oracle": z_true,
            "wrong_sign": -z_true,
            "label_shuffle": z_true[rng.permutation(len(z_true))] if len(z_true) else z_true,
            "random_features_placeholder": rng.normal(0.0, np.std(z_true, axis=0, keepdims=True) + 1e-6, size=z_true.shape).astype(np.float32),
        }
        if zbase_pred is not None:
            zb = []
            for flat in idx.tolist():
                s, t = divmod(int(flat), data.L)
                zb.append(zbase_pred[s, t])
            controls["z_base_replay"] = np.asarray(zb, dtype=np.float32)
            controls["z_base_sequence_shuffle"] = np.asarray(zb, dtype=np.float32)[rng.permutation(len(zb))]
        for name, zpred in controls.items():
            best_g = 0.0
            best_mean = -1e30
            best_row: Dict[str, Any] = {}
            for g in gamma_grid:
                gain = data.phase_gain_flat(idx, -float(g) * np.asarray(zpred, dtype=np.float32))
                m = float(np.nanmean(gain)) if gain.size else float("nan")
                if m > best_mean:
                    best_mean = m
                    best_g = float(g)
                    best_row = {"control_name": name, "split": split_name, "selected_gamma": best_g, **summarize_gain(gain)}
            rows.append(best_row)
    return rows


def bootstrap_ci(data: L128Cache, split: SplitSpec, selected_rows: Sequence[Mapping[str, Any]], seed: int, iters: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = np.random.default_rng(int(seed) + 8123)
    boot_rows: List[Dict[str, Any]] = []
    per_seq_rows: List[Dict[str, Any]] = []
    # Recompute only baseline-style aggregate from selected rows is impossible
    # without stored per-frame predictions. Provide per-sequence oracle baseline
    # and selected-row CI placeholders with explicit note.
    for split_name, seqs in [("val", split.val_seq_pos), ("test", split.test_seq_pos)]:
        seq_means = []
        for s in seqs:
            idx = data.flat_indices_for_seq_pos([s])
            g = data.phase_gain_flat(idx, data.c_true.reshape(-1, 2)[idx])
            m = float(np.nanmean(g))
            seq_means.append(m)
            per_seq_rows.append({"split": split_name, "sequence_id": int(data.sequence_id[int(s)]), "metric": "exact_j2j3_oracle_gain", "gain_db_mean": m})
        if seq_means:
            boots = []
            for _ in range(max(1, int(iters))):
                sample = rng.choice(seq_means, size=len(seq_means), replace=True)
                boots.append(float(np.mean(sample)))
            boot_rows.append({"split": split_name, "metric": "exact_j2j3_oracle_gain", "mean": float(np.mean(seq_means)), "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5)), "note": "CI by sequence for oracle reference; selected prediction CIs require persisted per-frame predictions"})
    return boot_rows, per_seq_rows


def write_input_feature_manifest(path: Path, data: L128Cache) -> None:
    rows: List[Dict[str, Any]] = []
    runtime = data.metadata.get("runtime_valid_input_keys", [])
    label = data.metadata.get("label_eval_only_keys", [])
    for k in runtime:
        rows.append({"feature_or_array": k, "runtime_valid": True, "used_as_model_input": True, "label_only": False, "eval_only": False, "forbidden_reason": ""})
    for k in label:
        rows.append({"feature_or_array": k, "runtime_valid": False, "used_as_model_input": False, "label_only": True, "eval_only": True, "forbidden_reason": "label/evaluation/split only"})
    for k, reason in [
        ("clean_swir", "clean SWIR forbidden"),
        ("pupil_phase_fit", "phase map forbidden as input"),
        ("pupil_phase_valid_mask", "mask forbidden as input"),
        ("pupil_amp", "pupil amplitude forbidden as input"),
        ("wind_shift_crop_metadata", "simulation metadata forbidden as input"),
        ("actual_gain_harm", "derived labels forbidden as input"),
    ]:
        rows.append({"feature_or_array": k, "runtime_valid": False, "used_as_model_input": False, "label_only": False, "eval_only": True, "forbidden_reason": reason})
    write_csv(path, rows)


def plot_outputs(out_dir: Path, baseline_rows: Sequence[Mapping[str, Any]], selected_rows: Sequence[Mapping[str, Any]], null_rows: Sequence[Mapping[str, Any]]) -> None:
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    required = [
        "baseline_replay_gain.png",
        "model_gain_vs_baseline.png",
        "gain_by_model_family.png",
        "longstream_warmup_vs_gain.png",
        "window_length_vs_gain.png",
        "latency_vs_gain.png",
        "selfsup_vs_scratch.png",
        "zbase_context_delta.png",
        "gate_coverage_vs_operational_gain.png",
        "gate_coverage_vs_corrected_only_gain.png",
        "gate_coverage_vs_harm.png",
        "val_vs_test_gain.png",
        "per_sequence_gain_boxplot.png",
    ]
    if plt is None:
        for name in required:
            (plot_dir / name).write_text("matplotlib unavailable\n", encoding="utf-8")
        return

    def placeholder(name: str, text: str) -> None:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, text, ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(plot_dir / name, dpi=140)
        plt.close(fig)

    test_rows = [r for r in selected_rows if str(r.get("eval_split", r.get("split", ""))) == "test"]
    base_test = [r for r in test_rows if str(r.get("protocol", "")) == "baseline_replay_l128"]
    if base_test:
        fig, ax = plt.subplots(figsize=(7, 4))
        vals = [float(r.get("full_phase_gain_db_mean", np.nan)) for r in base_test]
        labels = [str(r.get("model", ""))[:18] for r in base_test]
        ax.bar(np.arange(len(vals)), vals)
        ax.axhline(REF_RUN10A_DB, color="k", linestyle="--", linewidth=1, label="RUN10A +0.1982")
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("test gain dB")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_dir / "baseline_replay_gain.png", dpi=140)
        plt.close(fig)
    else:
        placeholder("baseline_replay_gain.png", "no baseline rows")

    if test_rows:
        base_best = max([float(r.get("full_phase_gain_db_mean", -1e30)) for r in base_test], default=0.0)
        fig, ax = plt.subplots(figsize=(7, 4))
        xs = np.arange(len(test_rows))
        vals = [float(r.get("full_phase_gain_db_mean", np.nan)) for r in test_rows]
        colors = ["#4C78A8" if str(r.get("protocol", "")) == "baseline_replay_l128" else "#F58518" for r in test_rows]
        ax.bar(xs, vals, color=colors)
        ax.axhline(base_best, color="k", linestyle="--", linewidth=1, label="in-run baseline best")
        ax.axhline(0.30, color="g", linestyle=":", linewidth=1, label="+0.30")
        ax.set_ylabel("test gain dB")
        ax.set_xticks([])
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(plot_dir / "model_gain_vs_baseline.png", dpi=140)
        plt.close(fig)

        fam: Dict[str, List[float]] = {}
        for r in test_rows:
            fam.setdefault(str(r.get("protocol", "")), []).append(float(r.get("full_phase_gain_db_mean", np.nan)))
        fig, ax = plt.subplots(figsize=(7, 4))
        labs = list(fam.keys())
        ax.bar(np.arange(len(labs)), [np.nanmax(fam[k]) for k in labs])
        ax.set_xticks(np.arange(len(labs)))
        ax.set_xticklabels(labs, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("best test gain dB")
        fig.tight_layout()
        fig.savefig(plot_dir / "gain_by_model_family.png", dpi=140)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        for proto in sorted(set(str(r.get("protocol", "")) for r in test_rows)):
            rr = [r for r in test_rows if str(r.get("protocol", "")) == proto]
            ax.scatter([float(r.get("selected_by_val_full_phase_gain_db_mean", np.nan)) for r in rr], [float(r.get("full_phase_gain_db_mean", np.nan)) for r in rr], label=proto)
        ax.set_xlabel("selected val gain dB")
        ax.set_ylabel("test gain dB")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(plot_dir / "val_vs_test_gain.png", dpi=140)
        plt.close(fig)
    else:
        for n in ["model_gain_vs_baseline.png", "gain_by_model_family.png", "val_vs_test_gain.png"]:
            placeholder(n, "no selected rows")

    for name, xkey in [("window_length_vs_gain.png", "window"), ("latency_vs_gain.png", "latency"), ("longstream_warmup_vs_gain.png", "warmup")]:
        if test_rows:
            fig, ax = plt.subplots(figsize=(6, 4))
            if xkey == "latency":
                labels = sorted(set(str(r.get(xkey, "")) for r in test_rows))
                xs = [labels.index(str(r.get(xkey, ""))) for r in test_rows]
                ax.set_xticks(np.arange(len(labels)))
                ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
            else:
                xs = [float(r.get(xkey, 0)) for r in test_rows]
            ax.scatter(xs, [float(r.get("full_phase_gain_db_mean", np.nan)) for r in test_rows])
            ax.set_ylabel("test gain dB")
            ax.set_xlabel(xkey)
            fig.tight_layout()
            fig.savefig(plot_dir / name, dpi=140)
            plt.close(fig)
        else:
            placeholder(name, "no rows")

    # Gate/self-supervised plots are placeholders unless those protocols write rows.
    placeholder("selfsup_vs_scratch.png", "self-supervised comparison rows in CSV")
    placeholder("zbase_context_delta.png", "zbase context rows in CSV")
    for n in ["gate_coverage_vs_operational_gain.png", "gate_coverage_vs_corrected_only_gain.png", "gate_coverage_vs_harm.png"]:
        if test_rows:
            fig, ax = plt.subplots(figsize=(6, 4))
            ykey = "full_phase_gain_db_mean" if "operational" in n else ("corrected_only_full_phase_gain_db_mean" if "corrected" in n else "harmful_fraction")
            ax.scatter([float(r.get("coverage", 1.0)) for r in test_rows], [float(r.get(ykey, np.nan)) for r in test_rows])
            ax.set_xlabel("coverage")
            ax.set_ylabel(ykey)
            fig.tight_layout()
            fig.savefig(plot_dir / n, dpi=140)
            plt.close(fig)
        else:
            placeholder(n, "no coverage rows")
    placeholder("per_sequence_gain_boxplot.png", "per-sequence rows are in per_sequence_gain.csv")


def write_report(out_dir: Path, args: argparse.Namespace, baseline_selected: Sequence[Mapping[str, Any]], selected_rows: Sequence[Mapping[str, Any]], null_rows: Sequence[Mapping[str, Any]], warnings_out: Sequence[str]) -> None:
    test_rows = [r for r in selected_rows if str(r.get("eval_split", r.get("split", ""))) == "test"]
    base_test = [r for r in test_rows if str(r.get("protocol", "")) == "baseline_replay_l128"]
    raw_test = [r for r in test_rows if str(r.get("protocol", "")) == "rawswir_local_temporal"]
    long_test = [r for r in test_rows if str(r.get("protocol", "")) == "longstream_causal"]
    zctx_test = [r for r in test_rows if str(r.get("protocol", "")) == "zbase_anchored_context"]
    best_base = max(base_test, key=lambda r: float(r.get("full_phase_gain_db_mean", -1e30)), default=None)
    best_any = max(test_rows, key=lambda r: float(r.get("full_phase_gain_db_mean", -1e30)), default=None)
    best_raw = max(raw_test, key=lambda r: float(r.get("full_phase_gain_db_mean", -1e30)), default=None)
    best_long = max(long_test, key=lambda r: float(r.get("full_phase_gain_db_mean", -1e30)), default=None)
    best_zctx = max(zctx_test, key=lambda r: float(r.get("full_phase_gain_db_mean", -1e30)), default=None)
    base_gain = float(best_base.get("full_phase_gain_db_mean", float("nan"))) if best_base else float("nan")
    any_gain = float(best_any.get("full_phase_gain_db_mean", float("nan"))) if best_any else float("nan")
    warnings_list = list(warnings_out)
    if best_base and base_gain < 0.15:
        warnings_list.append("FAILED_TO_REPLAY_ZRANGE_BASELINE_DO_NOT_INTERPRET_LONGSTREAM_RESULTS")
    elif best_base and base_gain >= 0.18:
        warnings_list.append("baseline replay passes >= +0.18 dB")

    def gain_text(row: Optional[Mapping[str, Any]]) -> str:
        if not row:
            return "not run"
        return f"{float(row.get('full_phase_gain_db_mean', np.nan)):+.4f} dB ({row.get('protocol')}/{row.get('model')})"

    lines = [
        "# Passive L128 Raw-SWIR ZRange Long-Stream Report",
        "",
        f"- Output: `{out_dir}`",
        f"- Cache: `{args.cache}`",
        f"- Dataset: `{args.dataset}`",
        f"- Protocol request: `{args.protocol}`",
        f"- Smoke: `{bool(args.smoke)}`",
        "",
        "## Required Answers",
        "",
        f"1. L128 baseline replay vs L32 zrange baseline: best in-run baseline is `{gain_text(best_base)}`; RUN10A reference is `{REF_RUN10A_DB:+.4f} dB`.",
        f"2. Raw SWIR image modeling beats compact zrange features: `{best_raw and float(best_raw.get('full_phase_gain_db_mean', -1e30)) > base_gain}`; best raw `{gain_text(best_raw)}`.",
        f"3. Long-stream causal beats sliding-window zrange baseline: `{best_long and float(best_long.get('full_phase_gain_db_mean', -1e30)) > base_gain}`; best long `{gain_text(best_long)}`.",
        f"4. z_base anchored context improves over identity baseline: `{best_zctx and float(best_zctx.get('full_phase_gain_db_mean', -1e30)) > base_gain}`; best zbase-context `{gain_text(best_zctx)}`.",
        "5. Self-supervised pretraining help: not established unless `selfsup_pretrain_metrics.csv` has matching from-scratch and pretrained rows.",
        f"6. Thresholds: best any `{gain_text(best_any)}`; reaches +0.30 `{any_gain >= 0.30}`, +0.50 `{any_gain >= 0.50}`, +0.90 operational all-frame `{any_gain >= 0.90}`.",
        "7. Fixed-lag latency improvement is diagnostic only; rows with `latency_not_realtime_if_applicable=True` are not real-time primary claims.",
        "8. Primary improvements use validation-selected rows. Test-best diagnostics are not used as primary evidence in this v1.",
        "9. Null controls are in `null_control_metrics.csv`.",
        "10. Next data scale: use N3000/N5000 only if RUN_10 baseline replay passes and at least one family shows stable positive delta over baseline.",
        "11. L128 usefulness: smoke cannot decide; full N1000+ run should compare against in-run baseline and the +0.30/+0.50 thresholds.",
        "",
        "## Baseline References",
        "",
        f"- old direct passive: `{REF_OLD_DIRECT_DB:+.4f}` dB",
        f"- repeatable deep j2/j3: `{REF_DEEP_J2J3_DB:+.4f}` dB",
        f"- compact/mode-family j2/j3: `{REF_COMPACT_J2J3_DB:+.4f}` dB",
        f"- latest replay RUN10A: `{REF_RUN10A_DB:+.4f}` dB",
        "",
        "## Runtime Validity",
        "",
        "- Model inputs are runtime-valid noisy SWIR-derived arrays, QPD/APD/env/sensor telemetry, causal history, and zbase predictions computed from runtime-valid features.",
        "- WFS/Zernike labels, phase maps, masks, clean SWIR, gain/harm labels, sequence/frame/sample IDs, and wind/shift/crop metadata are not model inputs.",
    ]
    if warnings_list:
        lines.extend(["", "## Warnings", ""])
        lines.extend([f"- {w}" for w in sorted(set(str(w) for w in warnings_list))])
    (out_dir / "final_passive_l128_rawswir_zrange_longstream_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def apply_smoke_limits(args: argparse.Namespace) -> None:
    if not bool(args.smoke):
        return
    args.epochs = min(int(args.epochs), 1)
    args.batch_size = min(int(args.batch_size), 16)
    args.max_train_batches = max(1, int(args.max_train_batches) if int(args.max_train_batches) > 0 else 2)
    args.bootstrap_iters = min(int(args.bootstrap_iters), 20)
    args.seeds = args.seeds[:1]
    args.windows = [args.windows[0]] if args.windows else [8]
    args.latencies = [args.latencies[0]] if args.latencies else ["zero_latency"]
    args.image_sizes = [16 if 16 in args.image_sizes else args.image_sizes[0]]
    args.hidden = min(int(args.hidden), 48)
    args.selfsup_epochs = min(int(args.selfsup_epochs), 1)
    args.finetune_epochs = min(int(args.finetune_epochs), 1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=Path(""))
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--protocol", nargs="+", default=["baseline_replay_l128"], choices=["baseline_replay_l128", "rawswir_local_temporal", "longstream_causal", "zbase_anchored_context", "selfsup_then_supervised", "upper_bounds", "all"])
    p.add_argument("--target-family", default="j2j3")
    p.add_argument("--target-kind", choices=["wfs_label", "phase_ls"], default="wfs_label")
    p.add_argument("--sequence-length", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", nargs="+", type=int, default=[1234, 4321, 2026, 777, 999, 31415, 2718, 8675309, 4242, 10101])
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--max-sequences", type=int, default=0)
    p.add_argument("--max-train-batches", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--image-sizes", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--feature-groups", nargs="+", default=["qpd_full_swir_moments", "qpd_apd_env_swir_moments", "all_compact_runtime"])
    p.add_argument("--windows", nargs="+", type=int, default=[8, 12, 16, 20, 32, 64])
    p.add_argument("--latencies", nargs="+", default=["zero_latency", "one_frame_latency"])
    p.add_argument("--warmup-grid", nargs="+", type=int, default=[0, 8, 16, 32, 64, 96])
    p.add_argument("--models", nargs="+", default=["zrange_gru", "zrange_tcn", "zrange_tsmixer"])
    p.add_argument("--selfsup", type=int, choices=[0, 1], default=0)
    p.add_argument("--selfsup-epochs", type=int, default=20)
    p.add_argument("--selfsup-task", nargs="+", default=["next_feature"])
    p.add_argument("--finetune-epochs", type=int, default=15)
    p.add_argument("--load-zbase-predictions", type=Path, default=Path(""))
    p.add_argument("--save-zbase-predictions", type=int, choices=[0, 1], default=1)
    p.add_argument("--identity-safe", type=int, choices=[0, 1], default=1)
    p.add_argument("--beta-grid", nargs="+", default=[0, 0.05, 0.1, 0.2, 0.5, 1.0])
    p.add_argument("--context-gamma-grid", nargs="+", default=[0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5])
    p.add_argument("--coverage-grid", nargs="+", default=[1.0, 0.9, 0.8, 0.7, 0.5, 0.3, 0.2, 0.1])
    p.add_argument("--gamma-grid", nargs="+", default=[0, 0.01, 0.02, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0])
    p.add_argument("--postprocess", nargs="+", default=["global_gamma"], choices=["global_gamma", "group_gamma", "per_mode_gamma", "confidence_gate", "coverage_gate"])
    p.add_argument("--run-null-controls", type=int, choices=[0, 1], default=1)
    p.add_argument("--bootstrap-iters", type=int, default=300)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    apply_smoke_limits(args)
    set_seed(int(args.seeds[0]))
    out_dir = Path(args.out_root) / now_stamp()
    out_dir.mkdir(parents=True, exist_ok=True)
    data = L128Cache(Path(args.cache), target_kind=str(args.target_kind))
    if data.L != int(args.sequence_length):
        raise RuntimeError(f"cache L={data.L}, requested sequence_length={args.sequence_length}")
    if int(args.max_sequences) > 0 and int(args.max_sequences) < data.Nseq:
        raise RuntimeError("max-sequences subset is not implemented for loaded compact cache v1; build a smaller cache instead")
    split = make_split(data, int(args.seeds[0]))
    protocols = list(args.protocol)
    if "all" in protocols:
        protocols = ["baseline_replay_l128", "rawswir_local_temporal", "longstream_causal", "zbase_anchored_context", "selfsup_then_supervised", "upper_bounds"]
    if "baseline_replay_l128" not in protocols:
        protocols = ["baseline_replay_l128"] + protocols

    config = vars(args).copy()
    config.update({"out_dir": str(out_dir), "effective_protocols": protocols})
    write_json(out_dir / "config.json", config)
    write_json(out_dir / "cache_manifest_used.json", data.metadata)
    write_csv(
        out_dir / "split_manifest.csv",
        [
            {
                "seed": split.seed,
                "split_kind": "sequence_disjoint",
                "train_sequence_count": len(split.train_seq_pos),
                "val_sequence_count": len(split.val_seq_pos),
                "test_sequence_count": len(split.test_seq_pos),
                "train_sequence_ids": " ".join(str(int(data.sequence_id[s])) for s in split.train_seq_pos),
                "val_sequence_ids": " ".join(str(int(data.sequence_id[s])) for s in split.val_seq_pos),
                "test_sequence_ids": " ".join(str(int(data.sequence_id[s])) for s in split.test_seq_pos),
                "L": data.L,
            }
        ],
    )
    write_input_feature_manifest(out_dir / "input_feature_manifest.csv", data)

    warnings_out: List[str] = []
    baseline_rows, baseline_selected, baseline_test, zbase_pred, best_base, training_history = run_baseline_replay(data, split, args, out_dir)
    selected_rows: List[Dict[str, Any]] = list(baseline_selected)
    raw_rows: List[Dict[str, Any]] = []
    long_rows: List[Dict[str, Any]] = []
    zctx_rows: List[Dict[str, Any]] = []
    selfsup_rows: List[Dict[str, Any]] = []
    upper_rows: List[Dict[str, Any]] = []
    collapse_rows: List[Dict[str, Any]] = []

    if "rawswir_local_temporal" in protocols:
        raw_rows, hist, coll = run_rawswir_local(data, split, args, zbase_pred)
        selected_rows.extend(raw_rows)
        training_history.extend(hist)
        collapse_rows.extend(coll)
    if "longstream_causal" in protocols:
        long_rows, hist, coll = run_seq_family(data, split, args, "longstream_causal", zbase_pred)
        selected_rows.extend(long_rows)
        training_history.extend(hist)
        collapse_rows.extend(coll)
    if "zbase_anchored_context" in protocols:
        zctx_rows, hist, coll = run_seq_family(data, split, args, "zbase_anchored_context", zbase_pred)
        selected_rows.extend(zctx_rows)
        training_history.extend(hist)
        collapse_rows.extend(coll)
    if "selfsup_then_supervised" in protocols:
        ss_rows, hist, coll, pre_rows = run_selfsup_then_supervised(data, split, args)
        selfsup_rows.extend(pre_rows)
        selected_rows.extend(ss_rows)
        training_history.extend(hist)
        collapse_rows.extend(coll)
    if "upper_bounds" in protocols:
        upper_rows = run_upper_bounds(data, split)

    gamma_grid = parse_float_list(args.gamma_grid)
    null_rows = run_null_controls(data, split, gamma_grid, zbase_pred if int(args.run_null_controls) else None) if int(args.run_null_controls) else []
    boot_rows, per_seq_rows = bootstrap_ci(data, split, selected_rows, int(args.seeds[0]), int(args.bootstrap_iters))

    write_csv(out_dir / "baseline_replay_metrics.csv", baseline_rows)
    write_csv(out_dir / "selected_baseline_replay_metrics.csv", baseline_selected)
    write_csv(out_dir / "zbase_predictions_manifest.csv", [{"file": "zbase_predictions_best.npz", "status": "written" if (out_dir / "zbase_predictions_best.npz").exists() else "not_written", "identity_safe": True}])
    write_csv(out_dir / "training_history.csv", training_history)
    write_csv(out_dir / "checkpoint_selection_metrics.csv", selected_rows)
    write_csv(out_dir / "rawswir_model_metrics.csv", raw_rows)
    write_csv(out_dir / "longstream_model_metrics.csv", long_rows)
    write_csv(out_dir / "zbase_context_metrics.csv", zctx_rows)
    write_csv(out_dir / "selfsup_pretrain_metrics.csv", selfsup_rows)
    write_csv(out_dir / "diagnostic_upper_bound_metrics.csv", upper_rows)
    write_csv(out_dir / "validation_selected_metrics.csv", selected_rows)
    write_csv(out_dir / "test_metrics_by_protocol.csv", [r for r in selected_rows if str(r.get("eval_split", r.get("split", ""))) == "test"] + upper_rows)
    write_csv(out_dir / "null_control_metrics.csv", null_rows)
    write_csv(out_dir / "bootstrap_ci.csv", boot_rows)
    write_csv(out_dir / "per_sequence_gain.csv", per_seq_rows)
    write_csv(out_dir / "collapse_diagnostics.csv", collapse_rows)

    manifest = {
        "script": "passive_l128_rawswir_zrange_longstream_v1.py",
        "out_dir": str(out_dir),
        "cache": str(args.cache),
        "Nseq": data.Nseq,
        "L": data.L,
        "protocols": protocols,
        "runtime_validity": "strict runtime-valid input manifest written; labels/eval arrays not used as model inputs",
        "baseline_replay_row_count": len(baseline_rows),
        "selected_row_count": len(selected_rows),
    }
    write_json(out_dir / "manifest.json", manifest)
    plot_outputs(out_dir, baseline_rows, selected_rows, null_rows)
    write_report(out_dir, args, baseline_selected, selected_rows, null_rows, warnings_out)
    print(f"[done] output={out_dir}", flush=True)


if __name__ == "__main__":
    main()
