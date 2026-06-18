#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a compact runtime-valid L128 cache for passive long-stream training.

This script reads generated `sample_*.npz` files and writes a single compact
cache with sequence-major arrays. Runtime model inputs are limited to noisy
SWIR-derived data, QPD/APD/env/sensor telemetry, and causal metadata-free
features. Zernike and phase metric arrays are stored only for training and
evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


EPS = 1e-12


def now_stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def scalar(v: Any) -> Any:
    a = np.asarray(v)
    return a.item() if a.shape == () else a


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


def read_json_if_present(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def sort_sample_files(files: Sequence[Path]) -> List[Path]:
    keys: List[Tuple[int, int, int, Path]] = []
    for i, path in enumerate(files):
        with np.load(path, allow_pickle=True) as d:
            seq = int(scalar(d["sequence_id"])) if "sequence_id" in d.files else 0
            frame = int(scalar(d["frame_id"])) if "frame_id" in d.files else i
        keys.append((seq, frame, i, path))
    return [x[3] for x in sorted(keys)]


def group_complete_sequences(files: Sequence[Path], sequence_length: int) -> Tuple[List[Tuple[int, List[Path]]], List[Dict[str, Any]]]:
    by_seq: Dict[int, List[Tuple[int, Path]]] = {}
    for path in files:
        with np.load(path, allow_pickle=True) as d:
            seq = int(scalar(d["sequence_id"]))
            frame = int(scalar(d["frame_id"]))
        by_seq.setdefault(seq, []).append((frame, path))
    complete: List[Tuple[int, List[Path]]] = []
    rows: List[Dict[str, Any]] = []
    for seq in sorted(by_seq):
        items = sorted(by_seq[seq], key=lambda x: x[0])
        frames = [int(x[0]) for x in items]
        is_complete = len(items) == int(sequence_length) and frames == list(range(int(sequence_length)))
        rows.append(
            {
                "sequence_id": seq,
                "frame_count": len(items),
                "frame_min": min(frames) if frames else "",
                "frame_max": max(frames) if frames else "",
                "complete_L": bool(is_complete),
            }
        )
        if is_complete:
            complete.append((seq, [p for _f, p in items]))
    return complete, rows


def resize_bilinear(img: np.ndarray, size: int) -> np.ndarray:
    x = np.asarray(img, dtype=np.float32)
    h, w = x.shape
    if h == int(size) and w == int(size):
        return x.astype(np.float32)
    ys = np.linspace(0.0, h - 1.0, int(size), dtype=np.float32)
    xs = np.linspace(0.0, w - 1.0, int(size), dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    wy = (ys - y0).astype(np.float32)
    wx = (xs - x0).astype(np.float32)
    top = (1.0 - wx)[None, :] * x[y0[:, None], x0[None, :]] + wx[None, :] * x[y0[:, None], x1[None, :]]
    bot = (1.0 - wx)[None, :] * x[y1[:, None], x0[None, :]] + wx[None, :] * x[y1[:, None], x1[None, :]]
    return ((1.0 - wy)[:, None] * top + wy[:, None] * bot).astype(np.float32)


def crop_center_from_bbox(full: np.ndarray, bbox: np.ndarray, crop_size: int) -> np.ndarray:
    img = np.asarray(full, dtype=np.float32)
    h, w = img.shape
    b = np.asarray(bbox, dtype=np.float64).reshape(-1)
    if b.size >= 4:
        cx = 0.5 * (float(b[0]) + float(b[2]))
        cy = 0.5 * (float(b[1]) + float(b[3]))
    else:
        cx = 0.5 * (w - 1)
        cy = 0.5 * (h - 1)
    half = int(crop_size) // 2
    x0 = int(round(cx)) - half
    y0 = int(round(cy)) - half
    x1 = x0 + int(crop_size)
    y1 = y0 + int(crop_size)
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - w)
    pad_b = max(0, y1 - h)
    if pad_l or pad_t or pad_r or pad_b:
        img = np.pad(img, ((pad_t, pad_b), (pad_l, pad_r)), mode="constant")
        x0 += pad_l
        x1 += pad_l
        y0 += pad_t
        y1 += pad_t
    return img[y0:y1, x0:x1].astype(np.float32)


def preprocess_image(img: np.ndarray) -> np.ndarray:
    x = np.asarray(img, dtype=np.float32)
    bg = float(np.percentile(x, 5.0))
    return np.clip(x - bg, 0.0, None).astype(np.float32)


def moment_names() -> List[str]:
    return (
        [
            "swir_total_flux",
            "swir_peak",
            "swir_mean",
            "swir_std",
            "swir_cx",
            "swir_cy",
            "swir_mu20",
            "swir_mu02",
            "swir_mu11",
            "swir_radius2",
            "swir_ellipticity",
            "swir_angle_sin",
            "swir_angle_cos",
            "swir_skew_x",
            "swir_skew_y",
            "swir_kurt_x",
            "swir_kurt_y",
        ]
        + [f"swir_radial_{i}" for i in range(8)]
        + [f"swir_quad_{i}" for i in range(4)]
        + [f"swir_dct_like_{i}" for i in range(8)]
    )


def image_moments(img: np.ndarray) -> np.ndarray:
    x = np.asarray(img, dtype=np.float32)
    h, w = x.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    total = float(x.sum())
    peak = float(x.max()) if x.size else 0.0
    mean = float(x.mean()) if x.size else 0.0
    std = float(x.std()) if x.size else 0.0
    if total <= EPS:
        return np.zeros(len(moment_names()), dtype=np.float32)
    cx = float((x * xx).sum() / total)
    cy = float((x * yy).sum() / total)
    nx = (cx / max(w - 1, 1)) * 2.0 - 1.0
    ny = (cy / max(h - 1, 1)) * 2.0 - 1.0
    dx = (xx - cx) / max(w, 1)
    dy = (yy - cy) / max(h, 1)
    mu20 = float((x * dx * dx).sum() / total)
    mu02 = float((x * dy * dy).sum() / total)
    mu11 = float((x * dx * dy).sum() / total)
    radius2 = mu20 + mu02
    ellipticity = float((mu20 - mu02) / max(radius2, EPS))
    angle = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02 + EPS)
    sx = float((x * dx**3).sum() / total / max(mu20 ** 1.5, EPS))
    sy = float((x * dy**3).sum() / total / max(mu02 ** 1.5, EPS))
    kx = float((x * dx**4).sum() / total / max(mu20 * mu20, EPS))
    ky = float((x * dy**4).sum() / total / max(mu02 * mu02, EPS))
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    bins = np.linspace(0.0, float(rr.max()) + EPS, 9)
    radial = []
    for i in range(8):
        m = (rr >= bins[i]) & (rr < bins[i + 1])
        radial.append(float(x[m].sum() / total) if np.any(m) else 0.0)
    quads = [
        float(x[: h // 2, : w // 2].sum() / total),
        float(x[: h // 2, w // 2 :].sum() / total),
        float(x[h // 2 :, : w // 2].sum() / total),
        float(x[h // 2 :, w // 2 :].sum() / total),
    ]
    small = resize_bilinear(x, 16)
    small = small / max(float(small.sum()), EPS)
    yg = np.linspace(0.0, math.pi, 16)
    xg = np.linspace(0.0, math.pi, 16)
    cyy = [np.cos(i * yg) for i in range(4)]
    cxx = [np.cos(i * xg) for i in range(4)]
    dct = []
    for a, b in [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1), (2, 2)]:
        dct.append(float((small * cyy[a][:, None] * cxx[b][None, :]).sum()))
    vals = [
        total,
        peak,
        mean,
        std,
        nx,
        ny,
        mu20,
        mu02,
        mu11,
        radius2,
        ellipticity,
        math.sin(angle),
        math.cos(angle),
        sx,
        sy,
        kx,
        ky,
    ] + radial + quads + dct
    return np.asarray(vals, dtype=np.float32)


def qpd_derived_features(qpd_quads: np.ndarray) -> np.ndarray:
    q = np.asarray(qpd_quads, dtype=np.float32).reshape(-1, 4)
    qn = q / np.maximum(q.sum(axis=1, keepdims=True), 1e-12)
    return np.stack(
        [
            qn[:, 1] + qn[:, 3] - qn[:, 0] - qn[:, 2],
            qn[:, 2] + qn[:, 3] - qn[:, 0] - qn[:, 1],
            qn[:, 0] - qn[:, 3],
            qn[:, 1] - qn[:, 2],
        ],
        axis=1,
    ).astype(np.float32)


def radial_poly(n: int, m: int, rho: np.ndarray) -> np.ndarray:
    m = abs(int(m))
    out = np.zeros_like(rho, dtype=np.float64)
    for k in range((int(n) - m) // 2 + 1):
        c = ((-1.0) ** k) * math.comb(int(n) - k, k) * math.comb(int(n) - 2 * k, (int(n) - m) // 2 - k)
        out += c * np.power(rho, int(n) - 2 * k)
    return out


def zernike_mode(n: int, m: int, tag: int, rho: np.ndarray, theta: np.ndarray) -> np.ndarray:
    r = radial_poly(int(n), int(m), rho)
    if int(m) == 0:
        z = math.sqrt(int(n) + 1.0) * r
    elif int(tag) == 1:
        z = math.sqrt(2.0 * (int(n) + 1.0)) * r * np.sin(int(m) * theta)
    else:
        z = math.sqrt(2.0 * (int(n) + 1.0)) * r * np.cos(int(m) * theta)
    return z.astype(np.float32)


def build_zernike_basis_from_sample(first_file: Path, max_mode: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    with np.load(first_file, allow_pickle=True) as d:
        phase_shape = tuple(np.asarray(d["pupil_phase_fit"]).shape)
        order = np.asarray(d["zernike_order"], dtype=np.int32)
        opt = np.asarray(d["optics"], dtype=np.float32).reshape(-1)
    if len(order) < int(max_mode):
        raise ValueError(f"zernike_order has {len(order)} modes, need j{max_mode}")
    n = int(round(float(opt[2]))) if opt.size > 4 else int(phase_shape[0])
    dx = float(opt[4]) if opt.size > 4 else 1.0 / float(phase_shape[0])
    radius = 0.5 * float(opt[3]) if opt.size > 4 else 0.5
    if n != int(phase_shape[0]):
        n = int(phase_shape[0])
        dx = 1.0 / float(n)
        radius = 0.5
        layout = "normalized fallback because optics N differed from phase shape"
    else:
        layout = "sample optics [2]=N [3]=D_internal [4]=dx_internal"
    coords = (np.arange(n, dtype=np.float32) - (n // 2)) * float(dx)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)
    theta = np.arctan2(yy, xx)
    rho = np.clip(rr / max(float(radius), 1e-12), 0.0, 1.0)
    disk = (rho <= 1.0).astype(np.float32)
    basis = []
    for _j, zn, zm, tag in order[: int(max_mode)]:
        basis.append((zernike_mode(int(zn), int(zm), int(tag), rho, theta) * disk).astype(np.float32))
    return np.stack(basis, axis=0).astype(np.float32), disk, order[: int(max_mode)].copy(), layout


def quad_form(c: np.ndarray, g: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...ij,...j->...", np.asarray(c, dtype=np.float64), np.asarray(g, dtype=np.float64), np.asarray(c, dtype=np.float64))


def gain_db(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(before, EPS) / np.maximum(after, EPS))


def summarize_gain(name: str, gain: np.ndarray) -> Dict[str, Any]:
    g = np.asarray(gain, dtype=np.float64).reshape(-1)
    return {
        "name": name,
        "n": int(g.size),
        "gain_db_mean": float(np.nanmean(g)) if g.size else float("nan"),
        "gain_db_median": float(np.nanmedian(g)) if g.size else float("nan"),
        "gain_db_p10": float(np.nanpercentile(g, 10)) if g.size else float("nan"),
        "gain_db_p90": float(np.nanpercentile(g, 90)) if g.size else float("nan"),
        "frac_gain_gt_0": float(np.mean(g > 0.0)) if g.size else float("nan"),
        "frac_worse": float(np.mean(g < 0.0)) if g.size else float("nan"),
    }


def phase_metric_j23(cache: Mapping[str, np.ndarray], c_apply: np.ndarray) -> np.ndarray:
    c = np.asarray(c_apply, dtype=np.float64)
    dot = np.asarray(cache["phase_dot_all"], dtype=np.float64)[..., 1:3]
    gram = np.asarray(cache["phase_gram_all"], dtype=np.float64)[..., 1:3, 1:3]
    ss = np.asarray(cache["phase_ss_before"], dtype=np.float64)
    nvalid = np.maximum(np.asarray(cache["phase_nvalid"], dtype=np.float64), 1.0)
    before = np.sqrt(np.maximum(ss, 0.0) / nvalid)
    after_ss = ss + 2.0 * np.einsum("...i,...i->...", c, dot) + quad_form(c, gram)
    after = np.sqrt(np.maximum(after_ss, 0.0) / nvalid)
    return gain_db(before, after)


def lag1_autocorr(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        return float("nan")
    a = arr[:-1]
    b = arr[1:]
    if float(np.std(a)) <= EPS or float(np.std(b)) <= EPS:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def write_input_feature_manifest(path: Path, image_sizes: Sequence[int]) -> None:
    rows: List[Dict[str, Any]] = []
    runtime = [
        ("qpd_xy", "QPD centroid xy"),
        ("qpd_quads", "QPD quadrant powers"),
        ("qpd_derived", "QPD balances from qpd_quads"),
        ("apd_meas", "APD scalar"),
        ("env", "environment/Cn2 vector"),
        ("sensor_vec", "runtime sensor vector"),
        ("swir_moments_crop", "noisy focused SWIR crop moments"),
        ("swir_radial", "noisy SWIR radial flux features"),
        ("swir_quadrant", "noisy SWIR quadrant flux features"),
        ("swir_lowfreq", "noisy SWIR low-frequency cosine features"),
    ]
    for size in image_sizes:
        runtime.append((f"swir_{int(size)}", f"noisy focused SWIR crop resized to {int(size)}x{int(size)}"))
    for name, source in runtime:
        rows.append({"array": name, "runtime_valid": True, "model_input_allowed": True, "label_only": False, "eval_only": False, "reason": source})
    forbidden = [
        ("zernike_coeffs_wfs", "training target/evaluation only"),
        ("phase_dot_all", "phase metric evaluation only"),
        ("phase_gram_all", "phase metric evaluation only"),
        ("phase_ss_before", "phase metric evaluation only"),
        ("phase_nvalid", "phase metric evaluation only"),
        ("sequence_id", "split/report only, never feature"),
        ("frame_id", "split/report only, never feature"),
        ("clean SWIR arrays", "not stored in compact cache and forbidden as model input"),
        ("pupil_phase_fit/mask/amplitude", "not stored in compact cache and forbidden as model input"),
        ("wind/shift/crop metadata", "not stored as model input"),
    ]
    for name, reason in forbidden:
        rows.append({"array": name, "runtime_valid": False, "model_input_allowed": False, "label_only": True, "eval_only": True, "reason": reason})
    write_csv(path, rows)


def build_cache(args: argparse.Namespace) -> Tuple[Path, Path, Dict[str, Any]]:
    dataset = Path(args.dataset)
    out_dir = Path(args.out_root) / now_stamp()
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sort_sample_files(sorted(dataset.glob("sample_*.npz")))
    if not files:
        raise FileNotFoundError(f"no sample_*.npz found in {dataset}")
    complete, seq_rows = group_complete_sequences(files, int(args.sequence_length))
    if int(args.max_sequences) > 0:
        complete = complete[: int(args.max_sequences)]
    if bool(args.smoke):
        complete = complete[: min(len(complete), 3)]
    if not complete:
        raise RuntimeError(f"no complete L={args.sequence_length} sequences found in {dataset}")
    write_csv(out_dir / "sequence_inventory.csv", seq_rows)

    image_sizes = sorted({int(x) for x in args.image_sizes})
    max_mode = int(args.max_zernike_mode)
    basis, disk, order, basis_layout = build_zernike_basis_from_sample(complete[0][1][0], max_mode)
    with np.load(complete[0][1][0], allow_pickle=True) as d0:
        env_dim = int(np.asarray(d0["env"]).reshape(-1).shape[0])
        sensor_dim = int(np.asarray(d0["sensor_vec"]).reshape(-1).shape[0])
        z_dim = int(np.asarray(d0["zernike_coeffs_wfs"]).reshape(-1).shape[0])

    nseq = len(complete)
    L = int(args.sequence_length)
    arrays: Dict[str, np.ndarray] = {
        "sequence_id": np.zeros((nseq,), dtype=np.int32),
        "frame_id": np.zeros((nseq, L), dtype=np.int32),
        "sample_index": np.zeros((nseq, L), dtype=np.int32),
        "qpd_xy": np.zeros((nseq, L, 2), dtype=np.float32),
        "qpd_quads": np.zeros((nseq, L, 4), dtype=np.float32),
        "qpd_derived": np.zeros((nseq, L, 4), dtype=np.float32),
        "apd_meas": np.zeros((nseq, L, 1), dtype=np.float32),
        "env": np.zeros((nseq, L, env_dim), dtype=np.float32),
        "sensor_vec": np.zeros((nseq, L, sensor_dim), dtype=np.float32),
        "swir_moments_crop": np.zeros((nseq, L, len(moment_names())), dtype=np.float32),
        "swir_radial": np.zeros((nseq, L, 8), dtype=np.float32),
        "swir_quadrant": np.zeros((nseq, L, 4), dtype=np.float32),
        "swir_lowfreq": np.zeros((nseq, L, 8), dtype=np.float32),
        "zernike_coeffs_wfs": np.zeros((nseq, L, z_dim), dtype=np.float32),
        "phase_dot_all": np.zeros((nseq, L, max_mode), dtype=np.float32),
        "phase_gram_all": np.zeros((nseq, L, max_mode, max_mode), dtype=np.float32),
        "phase_ss_before": np.zeros((nseq, L), dtype=np.float32),
        "phase_nvalid": np.zeros((nseq, L), dtype=np.float32),
        "wrap_touched": np.zeros((nseq, L), dtype=np.bool_),
        "extract_mode": np.empty((nseq, L), dtype="<U64"),
        "dt_s": np.zeros((nseq, L), dtype=np.float32),
        "wind_speed_mps": np.zeros((nseq, L), dtype=np.float32),
        "screen_canvas_scale": np.zeros((nseq, L), dtype=np.float32),
        "log10_cn2": np.zeros((nseq, L), dtype=np.float32),
    }
    for size in image_sizes:
        arrays[f"swir_{size}"] = np.zeros((nseq, L, size, size), dtype=np.float16)

    for si, (seq_id, seq_files) in enumerate(complete):
        arrays["sequence_id"][si] = int(seq_id)
        for ti, path in enumerate(seq_files):
            with np.load(path, allow_pickle=True) as d:
                arrays["frame_id"][si, ti] = int(scalar(d["frame_id"]))
                arrays["sample_index"][si, ti] = int(scalar(d["sample_index"])) if "sample_index" in d.files else si * L + ti
                qxy = np.asarray(d["qpd_xy"], dtype=np.float32).reshape(2)
                qquads = np.asarray(d["qpd_quads"], dtype=np.float32).reshape(4)
                arrays["qpd_xy"][si, ti] = qxy
                arrays["qpd_quads"][si, ti] = qquads
                arrays["qpd_derived"][si, ti] = qpd_derived_features(qquads.reshape(1, 4))[0]
                arrays["apd_meas"][si, ti, 0] = float(scalar(d["apd_meas"]))
                arrays["env"][si, ti] = np.asarray(d["env"], dtype=np.float32).reshape(-1)
                arrays["sensor_vec"][si, ti] = np.asarray(d["sensor_vec"], dtype=np.float32).reshape(-1)
                crop = crop_center_from_bbox(np.asarray(d["swir_full"], dtype=np.float32), np.asarray(d["roi_bbox"]), int(args.crop_size))
                crop = preprocess_image(crop)
                moments = image_moments(crop)
                arrays["swir_moments_crop"][si, ti] = moments
                arrays["swir_radial"][si, ti] = moments[17:25]
                arrays["swir_quadrant"][si, ti] = moments[25:29]
                arrays["swir_lowfreq"][si, ti] = moments[29:37]
                for size in image_sizes:
                    arrays[f"swir_{size}"][si, ti] = resize_bilinear(crop, int(size)).astype(np.float16)
                z = np.asarray(d["zernike_coeffs_wfs"], dtype=np.float32).reshape(-1)
                arrays["zernike_coeffs_wfs"][si, ti, : z.size] = z
                phase = np.asarray(d["pupil_phase_fit"], dtype=np.float32)
                valid = (np.asarray(d["pupil_phase_valid_mask"]) > 0) & (disk > 0.5)
                a = basis[:, valid].T.astype(np.float64)
                y = phase[valid].astype(np.float64)
                y = y - float(np.mean(y))
                arrays["phase_dot_all"][si, ti] = (a.T @ y).astype(np.float32)
                arrays["phase_gram_all"][si, ti] = (a.T @ a).astype(np.float32)
                arrays["phase_ss_before"][si, ti] = float(np.dot(y, y))
                arrays["phase_nvalid"][si, ti] = float(valid.sum())
                arrays["wrap_touched"][si, ti] = bool(scalar(d["wrap_touched"])) if "wrap_touched" in d.files else False
                arrays["extract_mode"][si, ti] = str(scalar(d["extract_mode"])) if "extract_mode" in d.files else "unknown"
                arrays["dt_s"][si, ti] = float(scalar(d["dt_s"])) if "dt_s" in d.files else float("nan")
                arrays["wind_speed_mps"][si, ti] = float(scalar(d["wind_speed_mps"])) if "wind_speed_mps" in d.files else float("nan")
                arrays["screen_canvas_scale"][si, ti] = float(scalar(d["screen_canvas_scale"])) if "screen_canvas_scale" in d.files else float("nan")
                arrays["log10_cn2"][si, ti] = float(scalar(d["log10_cn2"])) if "log10_cn2" in d.files else float("nan")
        print(f"[cache] sequence {si + 1}/{nseq} seq_id={seq_id}", flush=True)

    cache_out = Path(args.cache_out) if str(args.cache_out).strip() else out_dir / f"l128_passive_longstream_cache_N{nseq}_L{L}.npz"
    cache_out.parent.mkdir(parents=True, exist_ok=True)
    meta_args = read_json_if_present(dataset / "resolved_git_temporal_args.json")
    summary = read_json_if_present(dataset / "dataset_generation_summary.json")
    metadata = {
        "script": "build_l128_passive_longstream_cache_v1.py",
        "source_dataset": str(dataset),
        "created_out_dir": str(out_dir),
        "Nseq": int(nseq),
        "L": int(L),
        "image_sizes": image_sizes,
        "max_zernike_mode": max_mode,
        "moment_names": moment_names(),
        "zernike_order": order.tolist(),
        "zernike_basis_layout": basis_layout,
        "runtime_valid_input_keys": [
            "swir_16",
            "swir_32",
            "swir_64",
            "swir_moments_crop",
            "swir_radial",
            "swir_quadrant",
            "swir_lowfreq",
            "qpd_xy",
            "qpd_quads",
            "qpd_derived",
            "apd_meas",
            "env",
            "sensor_vec",
        ],
        "label_eval_only_keys": [
            "zernike_coeffs_wfs",
            "phase_dot_all",
            "phase_gram_all",
            "phase_ss_before",
            "phase_nvalid",
            "sequence_id",
            "frame_id",
        ],
        "resolved_generation_args": meta_args,
        "dataset_generation_summary": summary,
    }
    np.savez_compressed(cache_out, **arrays, metadata_json=np.asarray(json.dumps(jsonable(metadata))))

    runtime_keys = [k for k in arrays if k.startswith("swir_") or k in {"qpd_xy", "qpd_quads", "qpd_derived", "apd_meas", "env", "sensor_vec"}]
    dtype_map = {k: str(v.dtype) for k, v in arrays.items()}
    shape_map = {k: list(v.shape) for k, v in arrays.items()}
    current_buggy_count = int(np.sum(arrays["extract_mode"] == "current_buggy"))
    wrap_frac = float(np.mean(arrays["wrap_touched"]))
    scale_med = float(np.nanmedian(arrays["screen_canvas_scale"]))
    manifest = {
        "cache_path": str(cache_out),
        "source_dataset": str(dataset),
        "Nseq": int(nseq),
        "L": int(L),
        "distance_m": meta_args.get("z_total", summary.get("z_total", "")),
        "wind_mps_median": float(np.nanmedian(arrays["wind_speed_mps"])),
        "dt_s_median": float(np.nanmedian(arrays["dt_s"])),
        "screen_canvas_scale_median": scale_med,
        "extract_modes": sorted(set(str(x) for x in arrays["extract_mode"].reshape(-1).tolist())),
        "current_buggy_count": current_buggy_count,
        "wrap_touched_fraction": wrap_frac,
        "keys": sorted(arrays.keys()),
        "runtime_valid_input_keys": runtime_keys,
        "dtype": dtype_map,
        "shape": shape_map,
        "cache_size_bytes": int(cache_out.stat().st_size),
        "warnings": [],
    }
    if current_buggy_count:
        manifest["warnings"].append("current_buggy extraction found; do not use this cache for primary claims")
    if wrap_frac > 0.0:
        manifest["warnings"].append("wrap_touched frames found; primary L128 claims should use wrap_touched_fraction=0")
    if L >= 128 and scale_med < 16:
        manifest["warnings"].append("screen_canvas_scale < 16 for L128; report wrap/screen-size risk explicitly")
    write_json(out_dir / "cache_manifest.json", manifest)
    write_input_feature_manifest(out_dir / "input_feature_manifest.csv", image_sizes)

    z23 = arrays["zernike_coeffs_wfs"][..., 1:3]
    cache_view = {
        "phase_dot_all": arrays["phase_dot_all"],
        "phase_gram_all": arrays["phase_gram_all"],
        "phase_ss_before": arrays["phase_ss_before"],
        "phase_nvalid": arrays["phase_nvalid"],
    }
    sanity = [
        summarize_gain("zero_correction", phase_metric_j23(cache_view, np.zeros_like(z23))),
        summarize_gain("exact_j2j3_oracle", phase_metric_j23(cache_view, -z23)),
        summarize_gain("wrong_sign_j2j3", phase_metric_j23(cache_view, z23)),
        summarize_gain("train_mean_placeholder_all_sequences", phase_metric_j23(cache_view, -np.tile(np.mean(z23, axis=(0, 1), keepdims=True), (nseq, L, 1)))),
    ]
    write_csv(out_dir / "oracle_sanity_metrics.csv", sanity)
    autocorr_rows: List[Dict[str, Any]] = []
    for name, vals in [
        ("z_j2", arrays["zernike_coeffs_wfs"][..., 1]),
        ("z_j3", arrays["zernike_coeffs_wfs"][..., 2]),
        ("qpd_x", arrays["qpd_xy"][..., 0]),
        ("qpd_y", arrays["qpd_xy"][..., 1]),
        ("apd_meas", arrays["apd_meas"][..., 0]),
        ("swir_total_flux", arrays["swir_moments_crop"][..., 0]),
    ]:
        per_seq = [lag1_autocorr(vals[i]) for i in range(nseq)]
        autocorr_rows.append(
            {
                "signal": name,
                "lag": 1,
                "mean_autocorr": float(np.nanmean(per_seq)),
                "median_autocorr": float(np.nanmedian(per_seq)),
                "per_sequence": " ".join(f"{x:.6g}" for x in per_seq),
            }
        )
    write_csv(out_dir / "temporal_autocorr_metrics.csv", autocorr_rows)
    nan_rows: List[Dict[str, Any]] = []
    for key, arr in arrays.items():
        if np.issubdtype(arr.dtype, np.number):
            nan_rows.append({"array": key, "nan_count": int(np.isnan(arr).sum()), "finite_fraction": float(np.isfinite(arr).mean())})
    write_csv(out_dir / "missing_nan_stats.csv", nan_rows)

    report = [
        "# L128 Passive Long-Stream Cache Build Report",
        "",
        f"- Source dataset: `{dataset}`",
        f"- Cache: `{cache_out}`",
        f"- Output directory: `{out_dir}`",
        f"- Complete sequences: `{nseq}`",
        f"- Sequence length: `{L}`",
        f"- Image sizes: `{image_sizes}`",
        f"- Extract modes: `{manifest['extract_modes']}`",
        f"- current_buggy_count: `{current_buggy_count}`",
        f"- wrap_touched_fraction: `{wrap_frac:.6f}`",
        f"- screen_canvas_scale_median: `{scale_med:.3f}`",
        "",
        "## Sanity",
        "",
    ]
    for row in sanity:
        report.append(f"- {row['name']}: mean `{row['gain_db_mean']:+.4f}` dB, frac_gt_0 `{row['frac_gain_gt_0']:.3f}`")
    if manifest["warnings"]:
        report.extend(["", "## Warnings", ""])
        report.extend([f"- {w}" for w in manifest["warnings"]])
    report.extend(
        [
            "",
            "## Runtime Validity",
            "",
            "- Runtime inputs are noisy SWIR crops/features, QPD/APD/env, and sensor_vec only.",
            "- Clean SWIR, pupil phase, pupil mask, pupil amplitude, wind/shift/crop metadata, and true labels are not model inputs.",
            "- Zernike and phase metric arrays are present only for target/evaluation.",
        ]
    )
    (out_dir / "cache_build_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return cache_out, out_dir, manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--cache-out", type=Path, default=Path(""))
    p.add_argument("--sequence-length", type=int, default=128)
    p.add_argument("--image-sizes", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--max-sequences", type=int, default=0)
    p.add_argument("--shard-size", type=int, default=0, help="Accepted for compatibility; v1 writes one compact cache.")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu", help="Compatibility flag; cache build is NumPy CPU.")
    p.add_argument("--crop-size", type=int, default=100)
    p.add_argument("--max-zernike-mode", type=int, default=10)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cache, out_dir, manifest = build_cache(args)
    if int(args.shard_size) > 0:
        print("[warn] --shard-size is accepted but this v1 smoke implementation writes a single compact cache.", flush=True)
    print(f"[done] cache={cache}", flush=True)
    print(f"[done] output={out_dir}", flush=True)
    if manifest.get("warnings"):
        for w in manifest["warnings"]:
            print(f"[warn] {w}", flush=True)


if __name__ == "__main__":
    main()
