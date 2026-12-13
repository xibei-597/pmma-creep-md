#!/usr/bin/env python3
"""Detect OPLS-AA creep stages and joint mechanical instability.

The detector deliberately does not use a fixed strain-to-failure cutoff.  It
combines a smooth rate/acceleration change, a density/volume-rate change and a
spatial void/localization change measured from atomistic dump frames.
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "experiments" / "md_only_run_025_locked_B_final_test_alpha240" / "data_manifest.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results"
EPS = np.finfo(float).eps
SPATIAL_METRICS = [
    ("voxel_occupancy_cv", "Voxel occupancy CV"),
    ("low_occupancy_fraction", "Low-occupancy voxel fraction"),
    ("empty_voxel_fraction", "Empty-voxel fraction"),
    ("axial_slice_cv", "Axial-slice density CV"),
    ("max_axial_density_drop", "Maximum axial density drop"),
]


@dataclass
class ThermoAnalysis:
    condition: str
    temperature_k: float
    stress_mpa: float
    source_file: Path
    trajectory_file: Path | None
    frame: pd.DataFrame
    load_index: int
    load_time_fs: float
    load_step: float
    dt_fs: float
    timestep_fs: float
    smoothing_points: int
    t12_index: int
    t23_index: int
    thermo_tc_index: int
    thermo_tc_bic_gain: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--conditions", default="", help="Comma-separated condition labels; blank selects all included conditions.")
    parser.add_argument("--stress-smoothing-ps", type=float, default=5.0)
    parser.add_argument("--derivative-smoothing-ps", type=float, default=25.0)
    parser.add_argument(
        "--max-trajectory-frames",
        type=int,
        default=0,
        help="Maximum trajectory frames per condition; 0 reads every available frame.",
    )
    parser.add_argument("--voxel-size-a", type=float, default=15.0)
    parser.add_argument("--atom-sample-stride", type=int, default=10, help="Use every Nth dump row for spatial histograms; 1 uses all atoms.")
    parser.add_argument("--skip-trajectory", action="store_true", help="Thermodynamic provisional result only; tc is not a final joint decision.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def odd_window(points: float, n: int, minimum: int = 7) -> int:
    value = max(minimum, int(round(points)))
    if value % 2 == 0:
        value += 1
    maximum = n if n % 2 == 1 else n - 1
    return max(3, min(value, maximum))


def robust_scale(values: np.ndarray) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    center = float(np.median(finite))
    mad = float(np.median(np.abs(finite - center)))
    q25, q75 = np.percentile(finite, [25.0, 75.0]) if finite.size >= 4 else (center, center)
    scale = max(1.4826 * mad, float(q75 - q25) / 1.349, abs(center) * 1.0e-6, 1.0e-12)
    return center, scale


def safe_savgol(values: np.ndarray, window: int, polyorder: int = 3, deriv: int = 0, delta: float = 1.0) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) < 5:
        return np.gradient(values, delta) if deriv else values.copy()
    window = odd_window(window, len(values), minimum=polyorder + 2)
    polyorder = min(polyorder, window - 2)
    return savgol_filter(values, window_length=window, polyorder=polyorder, deriv=deriv, delta=delta, mode="interp")


def read_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        header = handle.readline().strip()
    if not header.startswith("#"):
        raise ValueError(f"Missing column header: {path}")
    return header.lstrip("#").strip().split()


def locate_trajectory(source_file: Path) -> Path | None:
    candidates = sorted(source_file.parent.glob("*.lammpstrj"), key=lambda p: ("dump2000" not in p.name.lower(), p.name.lower()))
    if not candidates:
        return None
    stem_tokens = set(re.findall(r"\d+(?:\.\d+)?|[a-z]+", source_file.stem.lower()))
    return max(candidates, key=lambda p: (len(stem_tokens.intersection(set(re.findall(r"\d+(?:\.\d+)?|[a-z]+", p.stem.lower())))), -len(p.name)))


def load_thermo(row: pd.Series, derivative_smoothing_ps: float, stress_smoothing_ps: float) -> ThermoAnalysis:
    path = Path(str(row["source_file"])).resolve()
    columns = read_header(path)
    raw = pd.read_csv(path, sep=r"\s+", comment="#", names=columns, engine="c")
    numeric = ["step", "time_fs", "axial_strain", "axial_stress_GPa", "temp_K", "lx_A", "ly_A", "lz_A", "density_g_cm3", "lat1_strain", "lat2_strain"]
    missing = sorted(set(numeric) - set(raw.columns))
    if missing:
        raise ValueError(f"Missing columns {missing}: {path}")
    for name in numeric:
        raw[name] = pd.to_numeric(raw[name], errors="coerce")
    raw = raw.replace([np.inf, -np.inf], np.nan).dropna(subset=numeric).sort_values("time_fs", kind="stable").drop_duplicates("time_fs")
    if len(raw) < 100:
        raise ValueError(f"Too few finite rows: {path}")

    temperature_k = float(row["T_K"])
    stress_mpa = float(row["sigma_MPa"])
    condition = str(row["condition"])
    time_fs = raw["time_fs"].to_numpy(float)
    dt_fs = float(np.median(np.diff(time_fs)))
    steps = raw["step"].to_numpy(float)
    timestep_fs = float(np.median(np.diff(time_fs) / np.maximum(np.diff(steps), EPS)))
    stress = raw["axial_stress_GPa"].to_numpy(float) * 1000.0
    stress_window = odd_window(stress_smoothing_ps * 1000.0 / dt_fs, len(raw), 5)
    stress_smooth = pd.Series(stress).rolling(stress_window, center=True, min_periods=max(3, stress_window // 5)).median().to_numpy(float)
    candidates = np.flatnonzero(np.isfinite(stress_smooth) & (stress_smooth >= 0.95 * stress_mpa))
    if candidates.size == 0:
        raise ValueError(f"Stress never reaches 95% target: {path}")
    load_index = int(candidates[0])
    post = raw.iloc[load_index:].copy().reset_index(drop=True)
    load_time_fs = float(time_fs[load_index])
    load_step = float(raw.iloc[load_index]["step"])
    t_ns = (post["time_fs"].to_numpy(float) - load_time_fs) / 1.0e6
    strain = post["axial_strain"].to_numpy(float) - float(post.iloc[0]["axial_strain"])
    strain[0] = 0.0
    n = len(post)
    smooth_points = odd_window(derivative_smoothing_ps * 1000.0 / dt_fs, n,  nine_or_seven(n))

    # Median filtering prevents a single virial/box spike from creating a false derivative peak.
    med_points = odd_window(max(5.0, 0.4 * smooth_points), n, 5)
    strain_med = median_filter(strain, size=med_points, mode="nearest")
    strain_smooth = safe_savgol(strain_med, smooth_points, 3)
    rate_raw = np.gradient(strain_smooth, t_ns)
    positive = rate_raw[np.isfinite(rate_raw) & (rate_raw > 0)]
    floor = max(float(np.percentile(positive, 2.0)) * 0.1 if positive.size else 1.0e-10, 1.0e-10)
    log_rate = np.log(np.maximum(rate_raw, floor))
    log_rate_smooth = safe_savgol(median_filter(log_rate, size=med_points, mode="nearest"), smooth_points, 3)
    rate = np.exp(np.clip(log_rate_smooth, -50.0, 50.0))
    log_rate_accel = safe_savgol(log_rate_smooth, smooth_points, 3, deriv=1, delta=float(np.median(np.diff(t_ns))))

    volume = post["lx_A"].to_numpy(float) * post["ly_A"].to_numpy(float) * post["lz_A"].to_numpy(float)
    density = post["density_g_cm3"].to_numpy(float)
    log_volume = np.log(np.maximum(volume / volume[0], EPS))
    log_density = np.log(np.maximum(density / density[0], EPS))
    dt_ns = float(np.median(np.diff(t_ns)))
    volume_rate = safe_savgol(median_filter(log_volume, size=med_points, mode="nearest"), smooth_points, 3, deriv=1, delta=dt_ns)
    density_drop_rate = -safe_savgol(median_filter(log_density, size=med_points, mode="nearest"), smooth_points, 3, deriv=1, delta=dt_ns)
    lateral_mean = 0.5 * (post["lat1_strain"].to_numpy(float) + post["lat2_strain"].to_numpy(float))
    lateral_rate = safe_savgol(median_filter(lateral_mean, size=med_points, mode="nearest"), smooth_points, 3, deriv=1, delta=dt_ns)

    joint_signals = {
        "log_rate_z": log_rate_smooth,
        "log_rate_accel_z": log_rate_accel,
        "volume_rate_z": volume_rate,
        "density_drop_rate_z": density_drop_rate,
        "lateral_rate_z": lateral_rate,
    }
    # Seed from the broad rate basin, then replace that noise-sensitive point
    # with a sustained hinge and repeat once so tc and the stage boundaries are
    # mutually consistent.
    t23_index = find_t23(log_rate_smooth, smooth_points)
    # Use only the early half of the broad rate basin as the t12 reference.
    # The later half may contain slow secondary drift and must not move the
    # primary-stage knee downstream.
    t12_reference = max(3, int(round(0.50 * t23_index)))
    t12_index = find_t12_curve_knee(
        t_ns, strain_smooth, t12_reference, smooth_points
    )
    for _ in range(2):
        baseline = np.arange(max(0, t12_index), max(t12_index + 5, t23_index + 1))
        if baseline.size < 12:
            baseline = np.arange(max(0, int(0.05 * n)), max(12, t23_index + 1))
        standardized, joint_matrix = standardized_joint_signals(joint_signals, baseline)
        thermo_tc_index, bic_gain = multivariate_change_point(joint_matrix, t23_index, smooth_points)
        hinge_t23 = find_t23_sustained(
            t_ns, log_rate_smooth, t12_index, thermo_tc_index, smooth_points
        )
        new_t23 = find_t23_curve_knee(
            t_ns,
            strain_smooth,
            t12_index,
            hinge_t23,
            thermo_tc_index,
            smooth_points,
        )
        # t12 comes from the early concave curve knee.  Re-fitting it after
        # moving t23 can drag t12 deep into a long secondary interval.
        t23_index = new_t23

    baseline = np.arange(max(0, t12_index), max(t12_index + 5, t23_index + 1))
    if baseline.size < 12:
        baseline = np.arange(max(0, int(0.05 * n)), max(12, t23_index + 1))
    standardized, joint_matrix = standardized_joint_signals(joint_signals, baseline)
    density_volume_z = 0.5 * (
        standardized["volume_rate_z"] + standardized["density_drop_rate_z"]
    )
    thermo_tc_index, bic_gain = multivariate_change_point(
        joint_matrix, t23_index, smooth_points
    )

    frame = post.copy()
    frame.insert(0, "condition", condition)
    frame["time_after_loading_ns"] = t_ns
    frame["corrected_creep_strain"] = strain
    frame["strain_smooth"] = strain_smooth
    frame["strain_rate_per_ns"] = rate
    frame["log_strain_rate"] = log_rate_smooth
    frame["log_rate_acceleration_per_ns"] = log_rate_accel
    frame["relative_volume_log"] = log_volume
    frame["relative_density_log"] = log_density
    frame["volume_log_rate_per_ns"] = volume_rate
    frame["density_drop_log_rate_per_ns"] = density_drop_rate
    frame["lateral_strain_rate_per_ns"] = lateral_rate
    for name, values in standardized.items():
        frame[name] = values
    frame["density_volume_z"] = density_volume_z
    frame["thermo_joint_score"] = np.mean(np.maximum(joint_matrix, 0.0), axis=1)
    return ThermoAnalysis(
        condition=condition,
        temperature_k=temperature_k,
        stress_mpa=stress_mpa,
        source_file=path,
        trajectory_file=locate_trajectory(path),
        frame=frame,
        load_index=load_index,
        load_time_fs=load_time_fs,
        load_step=load_step,
        dt_fs=dt_fs,
        timestep_fs=timestep_fs,
        smoothing_points=smooth_points,
        t12_index=t12_index,
        t23_index=t23_index,
        thermo_tc_index=thermo_tc_index,
        thermo_tc_bic_gain=bic_gain,
    )


def nine_or_seven(n: int) -> int:
    return 9 if n >= 15 else 7


def line_fit_sse(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 2:
        return float("inf"), 0.0
    x0 = x - x.mean()
    denom = float(np.dot(x0, x0))
    slope = float(np.dot(x0, y - y.mean()) / max(denom, EPS))
    residual = y - (y.mean() + slope * x0)
    return float(np.dot(residual, residual)), slope


def find_t23(log_rate: np.ndarray, smoothing_points: int) -> int:
    n = len(log_rate)
    margin = max(smoothing_points, int(0.025 * n), 5)
    lo = min(margin, max(1, n // 4))
    hi = max(lo + 2, n - margin)
    # The primary-to-tertiary rate minimum is the curvature sign change d2e/dt2 = 0.
    candidate = int(lo + np.argmin(log_rate[lo:hi]))
    return min(max(candidate, lo), hi - 1)


def find_t12(t: np.ndarray, log_rate: np.ndarray, t23: int, smoothing_points: int) -> int:
    min_seg = max(5, smoothing_points // 2, int(0.04 * max(t23, 1)))
    if t23 < 2 * min_seg + 2:
        return max(1, t23 // 2)
    x = (t[: t23 + 1] - t[0]) / max(t[t23] - t[0], EPS)
    y = log_rate[: t23 + 1]
    best = (float("inf"), min_seg)
    scale = max(robust_scale(y)[1], 1.0e-6)
    # Keep a resolvable secondary interval: without this constraint a noisy
    # low-rate plateau can collapse t12 onto t23 and falsely erase stage II.
    latest_split = min(t23 - min_seg, max(min_seg, int(0.50 * t23)))
    for split in range(min_seg, latest_split + 1):
        sse1, slope1 = line_fit_sse(x[: split + 1], y[: split + 1])
        sse2, slope2 = line_fit_sse(x[split : t23 + 1], y[split : t23 + 1])
        penalty = 0.0
        if slope1 >= 0.0:
            penalty += 20.0 * (1.0 + slope1 / scale) ** 2
        if abs(slope2) > abs(slope1):
            penalty += 5.0 * ((abs(slope2) - abs(slope1)) / scale) ** 2
        # The secondary segment is expected to be the flatter of the two.
        penalty += 0.15 * (slope2 / scale) ** 2
        score = (sse1 + sse2) / max(len(y), 1) / (scale * scale) + penalty
        if score < best[0]:
            best = (score, split)
    return int(best[1])


def find_t12_curve_knee(
    t: np.ndarray,
    strain_smooth: np.ndarray,
    reference: int,
    smoothing_points: int,
) -> int:
    """Locate the visible knee at the end of primary creep.

    The primary branch is concave: its early fast strain increase places it
    above the secant joining loading completion to the broad pre-tertiary rate
    basin.  The maximum normalized distance above that secant is a geometric
    knee and avoids allowing a long, slowly drifting secondary branch to pull
    t12 toward an arbitrary piecewise-fit search bound.
    """
    n = len(t)
    stop = min(max(int(reference), 3), n - 1)
    time_segment = np.asarray(t[: stop + 1], float)
    strain_segment = np.asarray(strain_smooth[: stop + 1], float)
    time_norm = (time_segment - time_segment[0]) / max(
        time_segment[-1] - time_segment[0], EPS
    )
    strain_span = float(strain_segment[-1] - strain_segment[0])
    if strain_span <= EPS:
        return max(1, stop // 4)
    strain_norm = (strain_segment - strain_segment[0]) / strain_span
    distance = strain_norm - time_norm
    distance = safe_savgol(
        distance, odd_window(smoothing_points, len(distance), 7), 2
    )
    margin = max(5, min(smoothing_points // 4, int(0.10 * stop)))
    lo = min(margin, max(1, stop // 4))
    hi = max(lo + 1, stop - margin)
    candidate = int(lo + np.argmax(distance[lo : hi + 1]))
    if distance[candidate] <= 0.0:
        return max(1, stop // 4)
    return min(max(candidate, 1), stop - 1)


def find_t23_sustained(
    t: np.ndarray,
    log_rate: np.ndarray,
    t12: int,
    tc: int,
    smoothing_points: int,
) -> int:
    """Locate the sustained secondary-to-tertiary transition.

    A single rate minimum is not sufficient: residual MD oscillations can
    create isolated low points.  This fit searches for a continuous hinge in
    log(rate), with a comparatively flat pre-hinge branch and a persistently
    rising post-hinge branch all the way toward tc.
    """
    n = len(log_rate)
    start = min(max(int(t12), 1), n - 3)
    stop = min(max(int(tc), start + 3), n - 1)
    span = stop - start + 1
    min_seg = max(12, smoothing_points, int(0.08 * span))
    if span < 2 * min_seg + 3:
        min_seg = max(8, span // 5)
    if span < 2 * min_seg + 3:
        return min(max(start + span // 2, start + 1), stop - 1)

    x = (t[start : stop + 1] - t[start]) / max(t[stop] - t[start], EPS)
    y = np.asarray(log_rate[start : stop + 1], float)
    center, scale = robust_scale(y)
    y_fit = np.clip(y, center - 6.0 * scale, center + 6.0 * scale)
    best_score = float("inf")
    best_split = start + span // 2
    candidate_count = min(240, max(2, span - 2 * min_seg + 1))
    candidates = np.unique(
        np.rint(np.linspace(min_seg, span - min_seg, candidate_count)).astype(int)
    )
    for local_split in candidates:
        knot = float(x[local_split])
        design = np.column_stack([np.ones(span), x, np.maximum(x - knot, 0.0)])
        beta, *_ = np.linalg.lstsq(design, y_fit, rcond=None)
        pre_slope = float(beta[1])
        post_slope = float(beta[1] + beta[2])
        if post_slope <= 0.0 or post_slope <= pre_slope:
            continue
        residual = y_fit - design @ beta
        normalized_sse = float(np.mean(residual * residual)) / max(scale * scale, EPS)
        # A secondary branch may drift slowly, but it must be much flatter than
        # the sustained tertiary rise.  The penalty is continuous rather than
        # a hard slope threshold.
        flatness_penalty = 0.12 * (pre_slope / max(post_slope, scale)) ** 2
        contrast_penalty = 0.0
        if abs(pre_slope) > 0.65 * post_slope:
            contrast_penalty = 2.0 * ((abs(pre_slope) / max(post_slope, EPS)) - 0.65) ** 2
        score = normalized_sse + flatness_penalty + contrast_penalty
        if score < best_score:
            best_score = score
            best_split = start + local_split
    return int(best_split)


def find_t23_curve_knee(
    t: np.ndarray,
    strain_smooth: np.ndarray,
    t12: int,
    hinge: int,
    tc: int,
    smoothing_points: int,
) -> int:
    """Find the visually resolvable knee between the steady line and runaway.

    After normalizing the t12--tc segment, the maximum distance below its
    endpoint secant is the point where a near-linear secondary curve most
    clearly turns into the convex tertiary branch.  Restricting the search to
    positions after the sustained log-rate hinge preserves the rate criterion.
    """
    n = len(t)
    start = min(max(int(t12), 0), n - 3)
    stop = min(max(int(tc), start + 2), n - 1)
    margin = max(8, smoothing_points // 2)
    lo = max(int(hinge), start + margin)
    hi = stop - margin
    if hi <= lo:
        return min(max(int(hinge), start + 1), stop - 1)
    time_segment = np.asarray(t[start : stop + 1], float)
    strain_segment = np.asarray(strain_smooth[start : stop + 1], float)
    time_norm = (time_segment - time_segment[0]) / max(
        time_segment[-1] - time_segment[0], EPS
    )
    strain_norm = (strain_segment - strain_segment[0]) / max(
        strain_segment[-1] - strain_segment[0], EPS
    )
    distance = time_norm - strain_norm
    distance = safe_savgol(distance, odd_window(smoothing_points, len(distance), 7), 2)
    local_lo = lo - start
    local_hi = hi - start
    candidate = int(local_lo + np.argmax(distance[local_lo : local_hi + 1]))
    return int(start + candidate)


def standardized_joint_signals(
    signals: dict[str, np.ndarray], baseline: np.ndarray
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    standardized: dict[str, np.ndarray] = {}
    for name, values in signals.items():
        center, scale = robust_scale(values[baseline])
        standardized[name] = np.clip((values - center) / scale, -10.0, 15.0)
    density_volume_z = 0.5 * (
        standardized["volume_rate_z"] + standardized["density_drop_rate_z"]
    )
    joint_matrix = np.column_stack(
        [
            standardized["log_rate_z"],
            standardized["log_rate_accel_z"],
            density_volume_z,
            standardized["lateral_rate_z"],
        ]
    )
    return standardized, joint_matrix


def segment_sse(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    centered = values - values.mean(axis=0, keepdims=True)
    return float(np.sum(centered * centered))


def multivariate_change_point(matrix: np.ndarray, start: int, smoothing_points: int) -> tuple[int, float]:
    matrix = np.asarray(matrix, float)
    n, p = matrix.shape
    min_seg = max(8, smoothing_points // 2, int(0.0125 * n))
    lo = min(max(start + min_seg, min_seg), n - min_seg - 1)
    hi = n - min_seg
    if hi <= lo:
        return min(max(start, 0), n - 1), 0.0
    baseline_start = max(0, start - max(2 * min_seg, smoothing_points))
    working = matrix[baseline_start:]
    local_lo = lo - baseline_start
    local_hi = hi - baseline_start
    null_sse = max(segment_sse(working), EPS)
    best_sse = null_sse
    best = local_lo
    for split in range(local_lo, local_hi + 1):
        before = working[:split]
        after = working[split:]
        if len(before) < min_seg or len(after) < min_seg:
            continue
        delta = after.mean(axis=0) - before.mean(axis=0)
        # Require rate acceleration and density/volume response to move upward jointly.
        if delta[0] <= 0.0 or delta[2] <= 0.0:
            continue
        sse = segment_sse(before) + segment_sse(after)
        if sse < best_sse:
            best_sse = sse
            best = split
    sample_count = max(len(working), 2)
    bic0 = sample_count * p * math.log(null_sse / max(sample_count * p, 1)) + p * math.log(sample_count)
    bic1 = sample_count * p * math.log(max(best_sse, EPS) / max(sample_count * p, 1)) + (2 * p + 1) * math.log(sample_count)
    return int(best + baseline_start), float(max(0.0, bic0 - bic1))


def mmap_line(mm: mmap.mmap, start: int) -> tuple[bytes, int]:
    end = mm.find(b"\n", start)
    if end < 0:
        end = len(mm)
    return bytes(mm[start:end]).strip(), end + 1


def trajectory_headers(path: Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    marker = b"ITEM: TIMESTEP"
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        offset = mm.find(marker)
        while offset >= 0:
            pos = offset
            _, pos = mmap_line(mm, pos)
            timestep_line, pos = mmap_line(mm, pos)
            _, pos = mmap_line(mm, pos)
            atoms_line, pos = mmap_line(mm, pos)
            box_header, pos = mmap_line(mm, pos)
            bounds: list[tuple[float, float]] = []
            for _ in range(3):
                line, pos = mmap_line(mm, pos)
                values = [float(v) for v in line.split()[:2]]
                bounds.append((values[0], values[1]))
            atom_header, pos = mmap_line(mm, pos)
            if not box_header.startswith(b"ITEM: BOX BOUNDS") or not atom_header.startswith(b"ITEM: ATOMS"):
                raise ValueError(f"Unsupported dump header near byte {offset}: {path}")
            next_offset = mm.find(marker, pos)
            frame_end = len(mm) if next_offset < 0 else next_offset
            result.append({
                "offset": int(offset),
                "data_start": int(pos),
                "frame_end": int(frame_end),
                "timestep": int(timestep_line),
                "n_atoms": int(atoms_line),
                "bounds": bounds,
                "columns": atom_header.decode("ascii", errors="strict").split()[2:],
            })
            offset = next_offset
    return result


def select_frame_indices(headers: list[dict[str, Any]], analysis: ThermoAnalysis, maximum: int) -> list[int]:
    n = len(headers)
    if maximum <= 0 or n <= maximum:
        return list(range(n))
    times = np.array([(h["timestep"] - analysis.load_step) * analysis.timestep_fs / 1.0e6 for h in headers])
    keys = [
        float(analysis.frame.iloc[analysis.t12_index]["time_after_loading_ns"]),
        float(analysis.frame.iloc[analysis.t23_index]["time_after_loading_ns"]),
        float(analysis.frame.iloc[analysis.thermo_tc_index]["time_after_loading_ns"]),
    ]
    centers = [int(np.argmin(np.abs(times - key))) for key in keys]
    priorities = [0, n - 1, centers[0], centers[1], centers[2]]
    priorities.extend(centers[2] + delta for delta in (-2, -1, 1, 2))
    priorities.extend(centers[1] + delta for delta in (-1, 1))
    priorities.extend(np.rint(np.linspace(0, n - 1, maximum)).astype(int).tolist())
    selected: list[int] = []
    for index in priorities:
        index = min(max(int(index), 0), n - 1)
        if index not in selected:
            selected.append(index)
        if len(selected) >= maximum:
            break
    return sorted(selected)


def frame_spatial_metrics(mm: mmap.mmap, header: dict[str, Any], voxel_size_a: float, atom_sample_stride: int) -> dict[str, float]:
    payload = mm[header["data_start"] : header["frame_end"]]
    atom_sample_stride = max(1, int(atom_sample_stride))
    if atom_sample_stride > 1:
        payload = b"\n".join(payload.splitlines()[::atom_sample_stride])
    values = np.fromstring(payload, dtype=float, sep=" ")
    n_columns = len(header["columns"])
    complete_rows = values.size // n_columns
    if complete_rows < max(1000, header["n_atoms"] // atom_sample_stride - 2):
        raise ValueError(f"Incomplete atom sample at timestep {header['timestep']}: got {complete_rows} rows")
    values = values[: complete_rows * n_columns].reshape(complete_rows, n_columns)
    try:
        xyz_columns = [header["columns"].index(axis) for axis in ("x", "y", "z")]
    except ValueError as exc:
        raise ValueError("Dump must contain wrapped x y z coordinates") from exc
    coords = values[:, xyz_columns]
    bounds = np.asarray(header["bounds"], dtype=float)
    lengths = bounds[:, 1] - bounds[:, 0]
    fractional = np.mod((coords - bounds[:, 0]) / lengths, 1.0)
    bins = np.clip(np.rint(lengths / voxel_size_a).astype(int), 8, 64)
    indices = np.minimum((fractional * bins).astype(np.int64), bins - 1)
    flat = (indices[:, 0] * bins[1] + indices[:, 1]) * bins[2] + indices[:, 2]
    counts = np.bincount(flat, minlength=int(np.prod(bins))).astype(float)
    mean = float(counts.mean())
    axial = np.bincount(indices[:, 2], minlength=int(bins[2])).astype(float)
    axial_mean = float(axial.mean())
    return {
        "box_volume_A3": float(np.prod(lengths)),
        "number_density_per_A3": float(header["n_atoms"] / np.prod(lengths)),
        "sampled_atoms": int(complete_rows),
        "atom_sample_stride": int(atom_sample_stride),
        "voxel_count": int(len(counts)),
        "voxel_occupancy_cv": float(counts.std() / max(mean, EPS)),
        "low_occupancy_fraction": float(np.mean(counts < 0.25 * mean)),
        "empty_voxel_fraction": float(np.mean(counts == 0.0)),
        "axial_slice_cv": float(axial.std() / max(axial_mean, EPS)),
        "max_axial_density_drop": float(max(0.0, 1.0 - axial.min() / max(axial_mean, EPS))),
    }


def analyze_trajectory(analysis: ThermoAnalysis, maximum_frames: int, voxel_size_a: float, atom_sample_stride: int) -> pd.DataFrame:
    path = analysis.trajectory_file
    if path is None:
        return pd.DataFrame()
    headers = trajectory_headers(path)
    selected = select_frame_indices(headers, analysis, maximum_frames)
    records: list[dict[str, Any]] = []
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for index in selected:
            header = headers[index]
            metrics = frame_spatial_metrics(mm, header, voxel_size_a, atom_sample_stride)
            records.append({
                "condition": analysis.condition,
                "trajectory_file": str(path),
                "frame_index": index,
                "timestep": header["timestep"],
                "time_after_loading_ns": (header["timestep"] - analysis.load_step) * analysis.timestep_fs / 1.0e6,
                **metrics,
            })
    return pd.DataFrame(records).sort_values("time_after_loading_ns").drop_duplicates("time_after_loading_ns").reset_index(drop=True)


def structural_change_point(metrics: pd.DataFrame, t12: float, t23: float) -> dict[str, float | bool]:
    if len(metrics) < 5:
        return {"detected": False, "time": float("nan"), "lower": float("nan"), "upper": float("nan"), "bic_gain": 0.0}
    times = metrics["time_after_loading_ns"].to_numpy(float)
    metric_names = [name for name, _ in SPATIAL_METRICS]
    features = metrics[metric_names].to_numpy(float)
    baseline_mask = (times >= min(0.0, t12)) & (times <= t23)
    baseline_indices = np.flatnonzero(baseline_mask)
    if baseline_indices.size < 3:
        baseline_indices = np.arange(min(3, len(metrics)))
    z_columns = []
    for j in range(features.shape[1]):
        center, scale = robust_scale(features[baseline_indices, j])
        z_value = np.clip((features[:, j] - center) / scale, -8.0, 20.0)
        z_columns.append(z_value)
        metrics[f"z_{metric_names[j]}"] = z_value
    z = np.column_stack(z_columns)
    score = np.mean(np.maximum(z, 0.0), axis=1)
    metrics["void_localization_score"] = score
    start = max(int(np.searchsorted(times, t23, side="right")), 2)
    min_seg = 2
    lo = min(max(start, min_seg), len(metrics) - min_seg)
    null_sse = max(float(np.sum((score - score.mean()) ** 2)), EPS)
    best_sse = null_sse
    best = lo
    for split in range(lo, len(metrics) - min_seg + 1):
        before, after = score[:split], score[split:]
        if after.mean() <= before.mean():
            continue
        sse = float(np.sum((before - before.mean()) ** 2) + np.sum((after - after.mean()) ** 2))
        if sse < best_sse:
            best_sse, best = sse, split
    n = len(score)
    bic0 = n * math.log(null_sse / n) + math.log(n)
    bic1 = n * math.log(max(best_sse, EPS) / n) + 3.0 * math.log(n)
    gain = float(max(0.0, bic0 - bic1))
    detected = bool(gain > 0.0 and best < len(times) and score[best:].mean() > score[:best].mean())
    if not detected:
        return {"detected": False, "time": float("nan"), "lower": float("nan"), "upper": float("nan"), "bic_gain": gain}
    lower = float(times[max(0, best - 1)])
    upper = float(times[best])
    return {"detected": True, "time": upper, "lower": lower, "upper": upper, "bic_gain": gain}


def final_joint_tc(analysis: ThermoAnalysis, trajectory: pd.DataFrame) -> dict[str, Any]:
    frame = analysis.frame
    t12 = float(frame.iloc[analysis.t12_index]["time_after_loading_ns"])
    t23 = float(frame.iloc[analysis.t23_index]["time_after_loading_ns"])
    thermo_tc = float(frame.iloc[analysis.thermo_tc_index]["time_after_loading_ns"])
    structural = structural_change_point(trajectory, t12, t23) if len(trajectory) else {"detected": False, "time": math.nan, "lower": math.nan, "upper": math.nan, "bic_gain": 0.0}
    if structural["detected"]:
        # tc is an onset time.  The dump frames only bracket the spatial
        # transition, whereas thermo output has much finer time resolution.
        # Use the first high-resolution thermo change not earlier than the
        # last spatially normal frame; retain the next abnormal dump as the
        # uncertainty upper bound instead of shifting tc to the bracket midpoint.
        lower = max(t23, thermo_tc, float(structural["lower"]))
        upper = max(lower, thermo_tc, float(structural["upper"]))
        tc = lower
        status = "joint_confirmed"
    else:
        lower = thermo_tc
        upper = thermo_tc
        tc = thermo_tc
        status = "thermo_provisional_no_spatial_change"
    tc = min(max(tc, t23), float(frame["time_after_loading_ns"].iloc[-1]))
    index = int(np.argmin(np.abs(frame["time_after_loading_ns"].to_numpy(float) - tc)))
    return {
        "t12_ns": t12,
        "t23_ns": t23,
        "thermo_tc_ns": thermo_tc,
        "tc_ns": float(frame.iloc[index]["time_after_loading_ns"]),
        "tc_lower_ns": float(lower),
        "tc_upper_ns": float(upper),
        "tc_index": index,
        "status": status,
        "thermo_bic_gain": analysis.thermo_tc_bic_gain,
        "structural_bic_gain": float(structural["bic_gain"]),
        "structural_change_ns": float(structural["time"]),
        "structural_lower_ns": float(structural["lower"]),
        "structural_upper_ns": float(structural["upper"]),
    }


def interpolation(frame: pd.DataFrame, time: float) -> float:
    return float(np.interp(time, frame["time_after_loading_ns"], frame["corrected_creep_strain"]))


def plot_marked_curve(analysis: ThermoAnalysis, decision: dict[str, Any], output: Path) -> None:
    frame = analysis.frame
    t = frame["time_after_loading_ns"].to_numpy(float)
    e = frame["corrected_creep_strain"].to_numpy(float)
    t12, t23, tc = decision["t12_ns"], decision["t23_ns"], decision["tc_ns"]
    tc_index = int(decision["tc_index"])
    span = max(tc - t23, 0.05 * max(tc, EPS), 5.0 * np.median(np.diff(t)))
    plot_end = min(float(t[-1]), tc + 0.12 * span)
    end_index = int(np.searchsorted(t, plot_end, side="right"))
    end_index = max(end_index, tc_index + 2)
    y_visible = e[:end_index]
    y_upper = max(0.02, float(np.nanpercentile(y_visible, 99.5)) * 1.12)

    fig, ax = plt.subplots(figsize=(9.4, 5.8), dpi=170)
    ax.axvspan(0.0, t12, color="#3b82f6", alpha=0.08, label="Primary")
    ax.axvspan(t12, t23, color="#10b981", alpha=0.08, label="Secondary")
    ax.axvspan(t23, tc, color="#f59e0b", alpha=0.10, label="Tertiary")
    ax.plot(t[: tc_index + 1], e[: tc_index + 1], color="#111827", lw=1.65, label="Original MD (valid to tc)")
    if tc_index + 1 < end_index:
        ax.plot(t[tc_index:end_index], e[tc_index:end_index], color="#94a3b8", lw=1.2, ls="--", label="Post-instability tail (excluded)")
    points = [
        (t12, interpolation(frame, t12), "t12", "#2563eb", "o"),
        (t23, interpolation(frame, t23), "t23", "#d97706", "s"),
        (tc, interpolation(frame, tc), "tc", "#dc2626", "D"),
    ]
    for x, y, label, color, marker in points:
        ax.axvline(x, color=color, lw=1.0, ls=":" if label != "tc" else "--", alpha=0.9)
        ax.scatter([x], [y], s=58 if label != "tc" else 72, color=color, marker=marker, zorder=5, edgecolor="white", linewidth=0.8)
        ax.annotate(f"{label} = {x:.4g} ns\nε = {y:.4g}", (x, y), xytext=(8, 10), textcoords="offset points", color=color, fontsize=9, fontweight="bold")
    ax.set_xlim(0.0, max(plot_end, t[min(len(t) - 1, 2)]))
    ax.set_ylim(min(-0.005, float(np.min(y_visible)) * 1.05), y_upper)
    ax.set_xlabel("Creep time after loading (ns)")
    ax.set_ylabel("Corrected creep strain")
    ax.set_title(f"{analysis.condition}: OPLS-AA creep stages and joint mechanical instability")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    ax.text(0.99, 0.98, "tc: rate acceleration + density/volume change + void/localization\n0.30 strain is not used as the failure rule", transform=ax.transAxes, ha="right", va="top", fontsize=8.2, color="#475569")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics(analysis: ThermoAnalysis, trajectory: pd.DataFrame, decision: dict[str, Any], output: Path) -> None:
    frame = analysis.frame
    t = frame["time_after_loading_ns"].to_numpy(float)
    tc = decision["tc_ns"]
    t12, t23 = decision["t12_ns"], decision["t23_ns"]
    end = min(float(t[-1]), tc + max(0.25 * max(tc - t23, 0.0), 5 * np.median(np.diff(t))))
    mask = t <= end
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 9.0), dpi=160, sharex=True)
    axes[0].plot(t[mask], frame.loc[mask, "corrected_creep_strain"], color="#111827", lw=1.3, label="Original MD")
    axes[0].plot(t[mask], frame.loc[mask, "strain_smooth"], color="#6366f1", lw=1.0, alpha=0.8, label="Smoothed for derivatives")
    axes[0].set_ylabel("Creep strain")
    axes[0].legend(fontsize=8)
    axes[1].semilogy(t[mask], np.maximum(frame.loc[mask, "strain_rate_per_ns"], 1e-12), color="#2563eb", label="strain rate")
    axes[1].plot(t[mask], np.maximum(frame.loc[mask, "thermo_joint_score"], 1e-12), color="#dc2626", label="thermo joint score")
    axes[1].set_ylabel("Rate / score (log scale)")
    axes[1].legend(fontsize=8)
    axes[2].plot(t[mask], frame.loc[mask, "log_rate_z"], label="rate z", color="#2563eb")
    axes[2].plot(t[mask], frame.loc[mask, "log_rate_accel_z"], label="acceleration z", color="#7c3aed")
    axes[2].plot(t[mask], frame.loc[mask, "density_volume_z"], label="density/volume z", color="#059669")
    if len(trajectory) and "void_localization_score" in trajectory:
        good = trajectory["time_after_loading_ns"] <= end
        axes[2].plot(trajectory.loc[good, "time_after_loading_ns"], trajectory.loc[good, "void_localization_score"], "o-", color="#ea580c", ms=4, label="void/localization")
    axes[2].axhline(0.0, color="#94a3b8", lw=0.8)
    axes[2].set_ylabel("Robust evidence score")
    axes[2].set_xlabel("Creep time after loading (ns)")
    axes[2].legend(fontsize=8, ncol=2)
    for ax in axes:
        for x, color, label in ((t12, "#2563eb", "t12"), (t23, "#d97706", "t23"), (tc, "#dc2626", "tc")):
            ax.axvline(x, color=color, ls="--" if label == "tc" else ":", lw=1.0)
        ax.grid(alpha=0.2)
    fig.suptitle(f"{analysis.condition}: auditable joint-instability evidence", y=0.995)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def plot_void_localization_metrics(
    analysis: ThermoAnalysis,
    trajectory: pd.DataFrame,
    decision: dict[str, Any],
    output: Path,
) -> None:
    """Plot every raw spatial metric and the combined evidence score."""
    if trajectory.empty:
        return
    t = trajectory["time_after_loading_ns"].to_numpy(float)
    structural_lower = float(decision["structural_lower_ns"])
    structural_upper = float(decision["structural_upper_ns"])
    fig, axes = plt.subplots(3, 2, figsize=(12.0, 10.0), dpi=165, sharex=True)
    axes_flat = axes.flat
    colors = ["#2563eb", "#7c3aed", "#059669", "#ea580c", "#0891b2"]
    for ax, (name, label), color in zip(axes_flat, SPATIAL_METRICS, colors):
        values = trajectory[name].to_numpy(float)
        ax.plot(t, values, "o-", color=color, lw=1.4, ms=3.8, label=label)
        ax.set_ylabel(label)
        ax.grid(alpha=0.20)

    score_ax = axes[2, 1]
    score_ax.plot(
        t,
        trajectory["void_localization_score"].to_numpy(float),
        "o-",
        color="#111827",
        lw=1.7,
        ms=4.0,
        label="Combined positive robust-z score",
    )
    score_ax.set_ylabel("Void/localization score")
    score_ax.grid(alpha=0.20)

    for index, ax in enumerate(axes.flat):
        ax.axvline(
            decision["t23_ns"],
            color="#d97706",
            lw=1.0,
            ls=":",
            label="t23" if index == 0 else None,
        )
        ax.axvline(
            decision["thermo_tc_ns"],
            color="#7c3aed",
            lw=1.0,
            ls="--",
            label="thermo tc" if index == 0 else None,
        )
        ax.axvline(
            decision["tc_ns"],
            color="#dc2626",
            lw=1.2,
            ls="-.",
            label="joint tc" if index == 0 else None,
        )
        if math.isfinite(structural_lower) and math.isfinite(structural_upper):
            ax.axvspan(
                structural_lower,
                structural_upper,
                color="#dc2626",
                alpha=0.08,
                label="trajectory bracket" if index == 0 else None,
            )
        ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=7.7, ncol=2, loc="best")
    axes[2, 0].set_xlabel("Creep time after loading (ns)")
    axes[2, 1].set_xlabel("Creep time after loading (ns)")
    fig.suptitle(
        f"{analysis.condition}: all-frame void and deformation-localization metrics",
        y=0.997,
    )
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def plot_void_localization_overview(
    items: list[tuple[ThermoAnalysis, pd.DataFrame, dict[str, Any]]],
    output: Path,
) -> None:
    """Plot normalized spatial metrics for every condition on shared scales."""
    columns = 4
    rows = math.ceil(len(items) / columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.35 * columns, 2.85 * rows),
        dpi=150,
        squeeze=False,
        sharey=True,
    )
    colors = ["#2563eb", "#7c3aed", "#059669", "#ea580c", "#0891b2"]
    for ax, (analysis, trajectory, decision) in zip(axes.flat, items):
        if trajectory.empty:
            ax.set_title(analysis.condition.replace("MD_", ""), fontsize=9)
            ax.text(0.5, 0.5, "No trajectory", transform=ax.transAxes, ha="center", va="center")
            continue
        t = trajectory["time_after_loading_ns"].to_numpy(float)
        for (name, label), color in zip(SPATIAL_METRICS, colors):
            ax.plot(
                t,
                trajectory[f"z_{name}"],
                color=color,
                lw=0.9,
                marker="o",
                ms=2.2,
                alpha=0.82,
                label=label,
            )
        ax.plot(
            t,
            trajectory["void_localization_score"],
            color="#111827",
            lw=1.5,
            label="Combined score",
        )
        ax.axvline(decision["t23_ns"], color="#d97706", lw=0.8, ls=":", label="t23")
        ax.axvline(decision["tc_ns"], color="#dc2626", lw=1.0, ls="--", label="joint tc")
        structural_lower = float(decision["structural_lower_ns"])
        structural_upper = float(decision["structural_upper_ns"])
        if math.isfinite(structural_lower) and math.isfinite(structural_upper):
            ax.axvspan(structural_lower, structural_upper, color="#dc2626", alpha=0.07)
        ax.set_title(analysis.condition.replace("MD_", ""), fontsize=9)
        ax.set_ylim(-8.5, 20.8)
        ax.grid(alpha=0.16)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(items):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.976),
            ncol=4,
            fontsize=8,
            frameon=False,
        )
    fig.supxlabel("Creep time after loading (ns)")
    fig.supylabel("Robust z score / combined positive score")
    fig.suptitle(
        "All-frame OPLS-AA void and deformation-localization metrics",
        fontsize=14,
        y=0.997,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def plot_overview(items: list[tuple[ThermoAnalysis, dict[str, Any]]], output: Path) -> None:
    columns = 4
    rows = math.ceil(len(items) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.0 * rows), dpi=145, squeeze=False)
    for ax, (analysis, decision) in zip(axes.flat, items):
        frame = analysis.frame
        t = frame["time_after_loading_ns"].to_numpy(float)
        e = frame["corrected_creep_strain"].to_numpy(float)
        tc_index = int(decision["tc_index"])
        tc = decision["tc_ns"]
        ax.plot(t[: tc_index + 1], e[: tc_index + 1], color="#111827", lw=1.1)
        for key, color, marker in (("t12_ns", "#2563eb", "o"), ("t23_ns", "#d97706", "s"), ("tc_ns", "#dc2626", "D")):
            x = float(decision[key])
            y = interpolation(frame, x)
            ax.scatter([x], [y], color=color, marker=marker, s=22, zorder=4)
        ax.set_title(analysis.condition.replace("MD_", ""), fontsize=9)
        ax.grid(alpha=0.16)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(items):]:
        ax.axis("off")
    fig.supxlabel("Creep time after loading (ns)")
    fig.supylabel("Corrected creep strain")
    fig.suptitle("OPLS-AA stage boundaries and joint mechanical-instability time", fontsize=14, y=1.002)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def ensure_output(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {path}; pass --overwrite or choose a new directory")
    (path / "plots" / "marked_curves").mkdir(parents=True, exist_ok=True)
    (path / "plots" / "diagnostics").mkdir(parents=True, exist_ok=True)
    (path / "plots" / "void_localization").mkdir(parents=True, exist_ok=True)
    (path / "signals").mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    ensure_output(output, args.overwrite)
    manifest = pd.read_csv(args.manifest)
    selected = manifest[(manifest["selected_for_condition"] == True) & (manifest["included_in_experiment"] == True)].copy()  # noqa: E712
    requested = {value.strip() for value in args.conditions.split(",") if value.strip()}
    if requested:
        selected = selected[selected["condition"].isin(requested)]
        missing = requested - set(selected["condition"])
        if missing:
            raise ValueError(f"Requested conditions are not selected/included: {sorted(missing)}")
    selected = selected.sort_values(["T_K", "sigma_MPa"])
    if selected.empty:
        raise ValueError("No conditions selected")

    summary_records: list[dict[str, Any]] = []
    trajectory_frames: list[pd.DataFrame] = []
    overview_items: list[tuple[ThermoAnalysis, dict[str, Any]]] = []
    void_overview_items: list[tuple[ThermoAnalysis, pd.DataFrame, dict[str, Any]]] = []
    for _, row in selected.iterrows():
        analysis = load_thermo(row, args.derivative_smoothing_ps, args.stress_smoothing_ps)
        trajectory = pd.DataFrame() if args.skip_trajectory else analyze_trajectory(analysis, args.max_trajectory_frames, args.voxel_size_a, args.atom_sample_stride)
        decision = final_joint_tc(analysis, trajectory)
        if args.skip_trajectory:
            decision["status"] = "thermo_only_requested"
        frame = analysis.frame
        t12_i, t23_i, tc_i = analysis.t12_index, analysis.t23_index, int(decision["tc_index"])
        summary_records.append({
            "condition": analysis.condition,
            "T_K": analysis.temperature_k,
            "sigma_MPa": analysis.stress_mpa,
            "t12_ns": decision["t12_ns"],
            "epsilon_t12": float(frame.iloc[t12_i]["corrected_creep_strain"]),
            "t23_ns": decision["t23_ns"],
            "epsilon_t23": float(frame.iloc[t23_i]["corrected_creep_strain"]),
            "tc_ns": decision["tc_ns"],
            "epsilon_tc": float(frame.iloc[tc_i]["corrected_creep_strain"]),
            "tc_lower_ns": decision["tc_lower_ns"],
            "tc_upper_ns": decision["tc_upper_ns"],
            "thermo_tc_ns": decision["thermo_tc_ns"],
            "structural_change_ns": decision["structural_change_ns"],
            "structural_lower_ns": decision["structural_lower_ns"],
            "structural_upper_ns": decision["structural_upper_ns"],
            "thermo_bic_gain": decision["thermo_bic_gain"],
            "structural_bic_gain": decision["structural_bic_gain"],
            "decision_status": decision["status"],
            "trajectory_frames_analyzed": int(len(trajectory)),
            "trajectory_frame_interval_ns": float(np.median(np.diff(trajectory["time_after_loading_ns"]))) if len(trajectory) >= 2 else float("nan"),
            "legacy_epsilon_0p30_time_ns": legacy_crossing(frame, 0.30),
            "source_file": str(analysis.source_file),
            "trajectory_file": str(analysis.trajectory_file) if analysis.trajectory_file else "",
            "derivative_smoothing_points": analysis.smoothing_points,
            "derivative_smoothing_ps": args.derivative_smoothing_ps,
        })
        signal_columns = [
            "condition", "step", "time_after_loading_ns", "corrected_creep_strain", "strain_smooth",
            "strain_rate_per_ns", "log_rate_acceleration_per_ns", "relative_volume_log", "relative_density_log",
            "volume_log_rate_per_ns", "density_drop_log_rate_per_ns", "lateral_strain_rate_per_ns",
            "log_rate_z", "log_rate_accel_z", "density_volume_z", "lateral_rate_z", "thermo_joint_score",
        ]
        frame[signal_columns].to_csv(output / "signals" / f"{analysis.condition}.csv", index=False)
        if len(trajectory):
            trajectory_frames.append(trajectory.copy())
        plot_marked_curve(analysis, decision, output / "plots" / "marked_curves" / f"{analysis.condition}.png")
        plot_diagnostics(analysis, trajectory, decision, output / "plots" / "diagnostics" / f"{analysis.condition}.png")
        plot_void_localization_metrics(
            analysis,
            trajectory,
            decision,
            output / "plots" / "void_localization" / f"{analysis.condition}.png",
        )
        overview_items.append((analysis, decision))
        void_overview_items.append((analysis, trajectory, decision))

    summary = pd.DataFrame(summary_records)
    summary.to_csv(output / "stage_instability_summary.csv", index=False)
    if trajectory_frames:
        pd.concat(trajectory_frames, ignore_index=True).to_csv(output / "trajectory_void_localization_metrics.csv", index=False)
    plot_overview(overview_items, output / "plots" / "all_conditions_marked_overview.png")
    plot_void_localization_overview(
        void_overview_items,
        output / "plots" / "all_conditions_void_localization_overview.png",
    )
    config = {
        "criterion": "strain-rate acceleration + density/volume-rate change + atomistic void/localization change",
        "t12_method": "maximum normalized curve distance above the early secant, using the first half of the broad pre-tertiary rate basin",
        "t23_method": "sustained log-rate hinge followed by maximum normalized curve distance below the t12-tc secant",
        "fixed_failure_strain_used": False,
        "legacy_0.30_crossing_exported_for_comparison_only": True,
        "force_field_interpretation": "OPLS-AA mechanical instability; not covalent bond scission",
        "manifest": str(args.manifest.resolve()),
        "conditions": summary["condition"].tolist(),
        "stress_smoothing_ps": args.stress_smoothing_ps,
        "derivative_smoothing_ps": args.derivative_smoothing_ps,
        "max_trajectory_frames": args.max_trajectory_frames,
        "all_available_trajectory_frames_used": args.max_trajectory_frames <= 0,
        "voxel_size_A": args.voxel_size_a,
        "atom_sample_stride": args.atom_sample_stride,
        "trajectory_analysis_skipped": args.skip_trajectory,
    }
    (output / "analysis_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(summary, output / "report.md")
    print(summary[["condition", "t12_ns", "t23_ns", "tc_ns", "epsilon_tc", "decision_status"]].to_string(index=False))
    print(f"\nWrote {len(summary)} conditions to {output}")


def legacy_crossing(frame: pd.DataFrame, strain: float) -> float:
    candidates = frame.index[frame["corrected_creep_strain"] > strain].to_numpy()
    return float(frame.loc[candidates[0], "time_after_loading_ns"]) if len(candidates) else float("nan")


def write_report(summary: pd.DataFrame, path: Path) -> None:
    joint = int((summary["decision_status"] == "joint_confirmed").sum())
    lines = [
        "# OPLS-AA 蠕变三阶段与机械失稳判定报告",
        "",
        f"共分析 {len(summary)} 个工况，其中 {joint} 个得到轨迹空间信号联合确认。",
        "",
        "- `t12`：加载后早期凹曲线相对早期参考割线的最大几何偏离点；参考区间限制在应变率宽谷前半段，避免长稳态漂移把边界拖后。",
        "- `t23`：先由 log(应变率) 连续折线确认持续加速，再取归一化应变曲线相对 t12–tc 端点割线的最大偏离点，即肉眼可辨的曲线膝点。",
        "- `tc`：应变率/加速度和密度/体积变化点与轨迹空洞/局域化变化区间的联合结果。",
        "- 0.30 应变交点仅导出用于比较，没有参与 `tc` 判定。",
        "- 当前普通 OPLS-AA 键拓扑没有断键机制，因此结果称为机械失稳，而不是共价键断裂。",
        "",
        "完整数值见 `stage_instability_summary.csv`，逐工况原始曲线标记图见 `plots/marked_curves/`。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
