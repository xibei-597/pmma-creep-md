#!/usr/bin/env python3
"""Raw-data-only stage analysis for the six complete 2 ps PMMA creep runs.

This module deliberately has no dependency on ``machinelearningv*`` outputs,
predicted stage times, or previously frozen stage labels.  It reads only the
input manifest, raw thermo curves, complete trajectory-derived metrics, and
LAMMPS topology data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

import analyze_chain_structure_2ps as chain_tools
from oplsaa_creep_instability_analysis.analyze_creep_instability import (
    find_t23_curve_knee,
    find_t23_sustained,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "raw_joint_stage_2ps_v2" / "input_manifest.csv"
DEFAULT_OUTPUT = ROOT / "raw_joint_stage_2ps_v2" / "joint_physical_detector"
FULL_TRAJECTORY_METRICS = (
    ROOT / "raw_joint_stage_2ps_v2" / "full_trajectory_occupancy_metrics_raw.csv"
)
DATA_TRAJECTORY_QC = ROOT / "raw_joint_stage_2ps_v2" / "data_trajectory_qc.csv"
EPS = np.finfo(float).eps

# This is an exact allow-list, not only a list of columns used downstream.  The
# active localization input is therefore unable to carry an old score, stage
# label, or prediction column unnoticed.  time_after_loading_ns is rebuilt from
# the raw timestep and the independently detected loading origin.
LOCALIZATION_RAW_COLUMNS = [
    "condition",
    "trajectory_file",
    "frame_index",
    "timestep",
    "box_volume_A3",
    "number_density_per_A3",
    "sampled_atoms",
    "atom_sample_stride",
    "voxel_count",
    "voxel_occupancy_cv",
    "low_occupancy_fraction",
    "empty_voxel_fraction",
    "axial_slice_cv",
    "max_axial_density_drop",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def odd_window(points: float, n: int, minimum: int = 5) -> int:
    value = max(minimum, int(round(points)))
    if value % 2 == 0:
        value += 1
    maximum = n if n % 2 else n - 1
    return max(3, min(value, maximum))


def robust_center_scale(values: np.ndarray) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    center = float(np.median(finite))
    mad = float(np.median(np.abs(finite - center)))
    q25, q75 = np.percentile(finite, [25.0, 75.0])
    scale = max(1.4826 * mad, float(q75 - q25) / 1.349, 1.0e-12)
    return center, scale


def read_thermo(path: Path, stress_mpa: float) -> pd.DataFrame:
    with path.open("r", encoding="utf-8") as handle:
        columns = handle.readline().lstrip("#").strip().split()
    raw = pd.read_csv(path, sep=r"\s+", comment="#", names=columns)
    raw = raw.apply(pd.to_numeric, errors="coerce").dropna().sort_values("time_fs")
    dt_fs = float(np.median(np.diff(raw["time_fs"])))
    stress = raw["axial_stress_GPa"].to_numpy(float) * 1000.0
    stress_window = odd_window(5000.0 / dt_fs, len(raw), 5)
    stress_smooth = (
        pd.Series(stress)
        .rolling(stress_window, center=True, min_periods=max(3, stress_window // 5))
        .median()
        .to_numpy(float)
    )
    reached = np.flatnonzero(np.isfinite(stress_smooth) & (stress_smooth >= 0.95 * stress_mpa))
    if not reached.size:
        raise RuntimeError(f"Stress does not reach 95% of target in {path}")
    start = int(reached[0])
    frame = raw.iloc[start:].copy().reset_index(drop=True)
    frame["time_ns"] = (frame["time_fs"] - float(frame.iloc[0]["time_fs"])) / 1.0e6
    frame["creep_strain"] = frame["axial_strain"] - float(frame.iloc[0]["axial_strain"])
    frame.loc[0, "creep_strain"] = 0.0
    frame.attrs["dt_fs"] = dt_fs
    frame.attrs["load_time_fs"] = float(raw.iloc[start]["time_fs"])
    step_delta = np.diff(raw["step"].to_numpy(float))
    valid_step = np.abs(step_delta) > EPS
    frame.attrs["timestep_fs"] = float(
        np.median(np.diff(raw["time_fs"].to_numpy(float))[valid_step] / step_delta[valid_step])
    )
    return frame


def build_thermo_signals(frame: pd.DataFrame, smoothing_ps: float = 25.0) -> pd.DataFrame:
    """Rebuild all continuous thermo signals directly from the raw table."""
    time = frame["time_ns"].to_numpy(float)
    strain = frame["creep_strain"].to_numpy(float)
    dt_ns = float(np.median(np.diff(time)))
    smooth_points = odd_window((smoothing_ps / 1000.0) / dt_ns, len(frame), 9)
    median_points = odd_window(max(5.0, 0.40 * smooth_points), len(frame), 5)
    strain_median = median_filter(strain, size=median_points, mode="nearest")
    strain_smooth = savgol_filter(
        strain_median, smooth_points, min(3, smooth_points - 2), mode="interp"
    )
    rate_raw = np.gradient(strain_smooth, time)
    positive = rate_raw[np.isfinite(rate_raw) & (rate_raw > 0.0)]
    rate_floor = max(
        float(np.percentile(positive, 2.0)) * 0.1 if positive.size else 1.0e-10,
        1.0e-10,
    )
    log_rate = np.log(np.maximum(rate_raw, rate_floor))
    log_rate_smooth = savgol_filter(
        median_filter(log_rate, size=median_points, mode="nearest"),
        smooth_points,
        min(3, smooth_points - 2),
        mode="interp",
    )
    rate = np.exp(np.clip(log_rate_smooth, -50.0, 50.0))
    log_rate_accel = savgol_filter(
        log_rate_smooth,
        smooth_points,
        min(3, smooth_points - 2),
        deriv=1,
        delta=dt_ns,
        mode="interp",
    )
    volume = (
        frame["lx_A"].to_numpy(float)
        * frame["ly_A"].to_numpy(float)
        * frame["lz_A"].to_numpy(float)
    )
    density = frame["density_g_cm3"].to_numpy(float)
    log_volume = np.log(np.maximum(volume / volume[0], EPS))
    log_density = np.log(np.maximum(density / density[0], EPS))
    volume_rate = savgol_filter(
        median_filter(log_volume, size=median_points, mode="nearest"),
        smooth_points,
        min(3, smooth_points - 2),
        deriv=1,
        delta=dt_ns,
        mode="interp",
    )
    density_drop_rate = -savgol_filter(
        median_filter(log_density, size=median_points, mode="nearest"),
        smooth_points,
        min(3, smooth_points - 2),
        deriv=1,
        delta=dt_ns,
        mode="interp",
    )
    lateral = 0.5 * (
        frame["lat1_strain"].to_numpy(float) + frame["lat2_strain"].to_numpy(float)
    )
    lateral_rate = savgol_filter(
        median_filter(lateral, size=median_points, mode="nearest"),
        smooth_points,
        min(3, smooth_points - 2),
        deriv=1,
        delta=dt_ns,
        mode="interp",
    )
    result = pd.DataFrame(
        {
            "time_after_loading_ns": time,
            "corrected_creep_strain": strain,
            "strain_smooth": strain_smooth,
            "strain_rate_per_ns": rate,
            "log_strain_rate": log_rate_smooth,
            "log_rate_acceleration_per_ns": log_rate_accel,
            "relative_volume_log": log_volume,
            "relative_density_log": log_density,
            "volume_log_rate_per_ns": volume_rate,
            "density_drop_log_rate_per_ns": density_drop_rate,
            "lateral_strain_rate_per_ns": lateral_rate,
        }
    )
    result.attrs["smoothing_points"] = smooth_points
    result.attrs["smoothing_ps"] = smoothing_ps
    return result


def segmented_early_hinge(
    time: np.ndarray, strain: np.ndarray, end_ns: float = 0.030
) -> float:
    mask = (time >= 0.0) & (time <= end_ns) & np.isfinite(strain)
    x = time[mask]
    y = strain[mask]
    minimum = max(12, int(round(0.002 / float(np.median(np.diff(x))))))
    stride = max(1, int(round(0.0005 / float(np.median(np.diff(x))))))
    best_sse = float("inf")
    best_time = float("nan")
    for split in range(minimum, len(x) - minimum, stride):
        left = np.polyfit(x[:split], y[:split], 1)
        right = np.polyfit(x[split:], y[split:], 1)
        sse = float(np.sum((y[:split] - np.polyval(left, x[:split])) ** 2))
        sse += float(np.sum((y[split:] - np.polyval(right, x[split:])) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_time = float(x[split])
    return best_time


def first_threshold_time(
    time: np.ndarray,
    values: np.ndarray,
    threshold: float,
    frames: int,
    minimum_time: float = 0.0,
) -> float:
    valid = np.isfinite(values) & (values >= threshold) & (time >= minimum_time)
    for index in range(0, len(valid) - frames + 1):
        if bool(np.all(valid[index : index + frames])):
            return float(time[index])
    return float("nan")


def early_rate_settle(signals: pd.DataFrame) -> float:
    early = signals[
        (signals["time_after_loading_ns"] >= 0.0)
        & (signals["time_after_loading_ns"] <= 0.030)
    ]
    time = early["time_after_loading_ns"].to_numpy(float)
    rate = early["strain_rate_per_ns"].to_numpy(float)
    initial_count = min(20, len(rate))
    high = float(np.percentile(rate[:initial_count], 80.0))
    low = float(np.percentile(rate, 10.0))
    threshold = low + 0.20 * (high - low)
    return first_threshold_time(time, -rate, -threshold, frames=10, minimum_time=0.002)


def standardized_thermo_score(
    signals: pd.DataFrame, baseline_mask: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    raw = {
        "log_rate": signals["log_strain_rate"].to_numpy(float),
        "log_rate_accel": signals["log_rate_acceleration_per_ns"].to_numpy(float),
        "volume_rate": signals["volume_log_rate_per_ns"].to_numpy(float),
        "density_drop_rate": signals["density_drop_log_rate_per_ns"].to_numpy(float),
        "lateral_rate": signals["lateral_strain_rate_per_ns"].to_numpy(float),
    }
    standardized: dict[str, np.ndarray] = {}
    for name, values in raw.items():
        center, scale = robust_center_scale(values[baseline_mask])
        standardized[name] = np.clip((values - center) / scale, -10.0, 15.0)
    density_volume = 0.5 * (
        standardized["volume_rate"] + standardized["density_drop_rate"]
    )
    matrix = np.column_stack(
        [
            standardized["log_rate"],
            standardized["log_rate_accel"],
            density_volume,
            standardized["lateral_rate"],
        ]
    )
    return np.mean(np.maximum(matrix, 0.0), axis=1), standardized


def primary_model(parameters: np.ndarray, time_ns: np.ndarray) -> np.ndarray:
    offset, amplitude, tau_ns, secondary_rate = parameters
    return offset + amplitude * (1.0 - np.exp(-time_ns / tau_ns)) + secondary_rate * time_ns


def fit_primary_transition(frame: pd.DataFrame) -> dict[str, object]:
    time = frame["time_ns"].to_numpy(float)
    strain = frame["creep_strain"].to_numpy(float)
    windows_ns = np.asarray([0.020, 0.025, 0.030, 0.035, 0.040, 0.050])
    fits: list[dict[str, float]] = []
    for endpoint in windows_ns:
        mask = time <= endpoint + 1.0e-12
        if np.count_nonzero(mask) < 80:
            continue
        x = time[mask]
        y = strain[mask]
        tail = x >= 0.70 * endpoint
        secondary_guess = max(float(np.polyfit(x[tail], y[tail], 1)[0]), 1.0e-5)
        tau_guess = 0.004
        amplitude_guess = max(float(y[-1] - secondary_guess * x[-1]), 1.0e-4)
        initial = np.asarray([0.0, amplitude_guess, tau_guess, secondary_guess])
        _, noise = robust_center_scale(np.diff(y))
        result = least_squares(
            lambda p: (primary_model(p, x) - y) / noise,
            initial,
            bounds=(np.asarray([-0.01, 0.0, 0.0002, 1.0e-6]), np.asarray([0.01, 0.20, 0.050, 10.0])),
            loss="soft_l1",
            f_scale=1.0,
            max_nfev=5000,
        )
        offset, amplitude, tau_ns, secondary_rate = result.x
        ratio = amplitude / max(tau_ns * secondary_rate, EPS)
        if ratio <= 1.0:
            continue
        t12 = float(tau_ns * np.log(ratio))
        if not (0.002 <= t12 <= min(0.030, 0.80 * endpoint)):
            continue
        residual = y - primary_model(result.x, x)
        fits.append(
            {
                "window_ns": float(endpoint),
                "t12_ns": t12,
                "offset": float(offset),
                "amplitude": float(amplitude),
                "tau_ns": float(tau_ns),
                "secondary_rate_per_ns": float(secondary_rate),
                "rmse": float(np.sqrt(np.mean(residual * residual))),
            }
        )
    if len(fits) < 3:
        raise RuntimeError("Fewer than three valid primary-relaxation windows")
    values = np.asarray([row["t12_ns"] for row in fits])
    q25, median, q75 = np.percentile(values, [25.0, 50.0, 75.0])
    return {
        "t12_ns": float(median),
        "t12_lower_ns": float(q25),
        "t12_upper_ns": float(q75),
        "window_spread_ns": float(values.max() - values.min()),
        "fits": fits,
    }


def robust_linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    keep = np.isfinite(x) & np.isfinite(y)
    x_fit, y_fit = np.asarray(x[keep], float), np.asarray(y[keep], float)
    if len(x_fit) < 20:
        raise RuntimeError("Insufficient samples for a robust tangent")
    slope, intercept = np.polyfit(x_fit, y_fit, 1)
    for _ in range(6):
        residual = y_fit - (intercept + slope * x_fit)
        center, scale = robust_center_scale(residual)
        accepted = np.abs(residual - center) <= 3.5 * scale
        if np.count_nonzero(accepted) < 20:
            break
        new_slope, new_intercept = np.polyfit(x_fit[accepted], y_fit[accepted], 1)
        if np.isclose(new_slope, slope) and np.isclose(new_intercept, intercept):
            slope, intercept = new_slope, new_intercept
            break
        slope, intercept = new_slope, new_intercept
    residual = y_fit - (intercept + slope * x_fit)
    _, noise = robust_center_scale(residual)
    return float(intercept), float(slope), float(noise)


def stage_smooth(time: np.ndarray, strain: np.ndarray, onset_ns: float) -> tuple[np.ndarray, np.ndarray, float]:
    dt = float(np.median(np.diff(time)))
    window_ns = float(np.clip(0.018 * onset_ns, 0.012, 0.045))
    sg = odd_window(window_ns / dt, len(strain), 9)
    med = odd_window(max(3.0, 0.25 * sg), len(strain), 3)
    filtered = median_filter(strain, size=med, mode="nearest")
    smooth = savgol_filter(filtered, sg, min(3, sg - 2), mode="interp")
    smooth -= smooth[0]
    rate = savgol_filter(filtered, sg, min(3, sg - 2), deriv=1, delta=dt, mode="interp")
    return smooth, rate, window_ns


def convex_curve_knee(
    time: np.ndarray,
    strain: np.ndarray,
    start_ns: float,
    stop_ns: float,
    smoothing_ns: float,
) -> int:
    indices = np.flatnonzero((time >= start_ns) & (time <= stop_ns))
    if len(indices) < 20:
        return int(indices[len(indices) // 2])
    x = time[indices]
    y = strain[indices]
    x_norm = (x - x[0]) / max(x[-1] - x[0], EPS)
    y_norm = (y - y[0]) / max(float(y[-1] - y[0]), EPS)
    distance = x_norm - y_norm
    dt = float(np.median(np.diff(x)))
    window = odd_window(max(0.35 * smoothing_ns / dt, 7.0), len(distance), 7)
    distance = savgol_filter(distance, window, min(2, window - 2), mode="interp")
    margin = max(3, int(round(0.06 * len(indices))))
    local = int(margin + np.argmax(distance[margin:-margin]))
    return int(indices[local])


def first_sustained(
    time: np.ndarray,
    primary: np.ndarray,
    supporting: np.ndarray,
    start_ns: float,
    stop_ns: float,
    persistence_ns: float,
    required_fraction: float = 0.72,
) -> int | None:
    dt = float(np.median(np.diff(time)))
    width = max(5, int(round(persistence_ns / dt)))
    candidates = np.flatnonzero((time >= start_ns) & (time <= stop_ns) & primary)
    for index in candidates:
        end = min(len(time), index + width)
        if end - index < max(4, width // 2):
            continue
        if np.mean(primary[index:end]) >= required_fraction and np.mean(supporting[index:end]) >= required_fraction:
            return int(index)
    return None


def interpolate(time: np.ndarray, values: np.ndarray, target: float) -> float:
    return float(np.interp(target, time, values))


def load_chain_metrics(item: object) -> pd.DataFrame:
    table = pd.read_csv(Path(item.chain_metrics_file))
    if "condition" in table:
        table = table[table["condition"] == item.condition]
    else:
        table = table[np.isclose(table["stress_MPa"].astype(float), float(item.sigma_MPa))]
    table = table.sort_values("time_ps").reset_index(drop=True)
    if table.empty:
        raise RuntimeError(f"No chain metrics for {item.condition}")
    return table


def first_sustained_metric(
    table: pd.DataFrame, column: str, threshold: float, frames: int = 2
) -> float:
    return first_threshold_time(
        table["time_after_loading_ns"].to_numpy(float),
        table[column].to_numpy(float),
        threshold,
        frames=frames,
        minimum_time=0.0,
    )


def chain_rate_anomaly(chain: pd.DataFrame) -> tuple[float, float, float, np.ndarray]:
    time = chain["time_after_loading_ns"].to_numpy(float)
    strain = chain["axial_strain"].to_numpy(float)
    dt = float(np.median(np.diff(time)))
    window = odd_window(7, len(chain), 7)
    rate = savgol_filter(strain, window, min(2, window - 2), deriv=1, delta=dt)
    baseline = (strain >= 0.055) & (strain <= 0.085) & (time >= 0.020)
    if np.count_nonzero(baseline) < 8:
        nonnegative = time[time >= 0.020]
        fallback_stop = float(np.quantile(nonnegative, 0.35))
        baseline = (time >= 0.020) & (time <= fallback_stop)
    center = float(np.median(rate[baseline]))
    mad = float(1.4826 * np.median(np.abs(rate[baseline] - center)))
    candidate = first_threshold_time(
        time,
        rate,
        center + 5.0 * max(mad, 1.0e-12),
        frames=4,
        minimum_time=0.020,
    )
    return candidate, center, mad, rate


def prepare_localization_metrics(
    item: object,
    full_table: pd.DataFrame,
    chain: pd.DataFrame,
    load_offset_ns: float,
    timestep_fs: float,
) -> pd.DataFrame:
    table = full_table[full_table["condition"] == item.condition].copy()
    table["time_after_loading_ns"] = (
        table["timestep"].to_numpy(float) * timestep_fs / 1.0e6 - load_offset_ns
    )
    table = table.sort_values("timestep").reset_index(drop=True)
    aligned = chain[["step", "axial_strain"]].copy()
    aligned["step"] = aligned["step"].astype(int)
    table["timestep"] = table["timestep"].astype(int)
    table = table.merge(aligned, left_on="timestep", right_on="step", how="left")
    if table["axial_strain"].isna().any():
        raise RuntimeError(f"Full trajectory metrics do not align with chain frames: {item.condition}")
    feature_names = [
        "voxel_occupancy_cv",
        "low_occupancy_fraction",
        "empty_voxel_fraction",
        "axial_slice_cv",
        "max_axial_density_drop",
    ]
    baseline = (
        (table["axial_strain"].to_numpy(float) >= 0.020)
        & (table["axial_strain"].to_numpy(float) <= 0.060)
        & (table["time_after_loading_ns"].to_numpy(float) >= 0.020)
    )
    if np.count_nonzero(baseline) < 8:
        time = table["time_after_loading_ns"].to_numpy(float)
        stop = float(np.quantile(time[time >= 0.020], 0.35))
        baseline = (time >= 0.020) & (time <= stop)
    z_columns = []
    for name in feature_names:
        values = table[name].to_numpy(float)
        center, scale = robust_center_scale(values[baseline])
        z_columns.append(np.clip((values - center) / scale, -8.0, 20.0))
    table["raw_localization_score"] = np.mean(
        np.maximum(np.column_stack(z_columns), 0.0), axis=1
    )
    table.attrs["score_features"] = feature_names
    table.attrs["baseline_frame_count"] = int(np.count_nonzero(baseline))
    return table


def nearest_row(table: pd.DataFrame, column: str, target: float) -> pd.Series:
    return table.iloc[int(np.argmin(np.abs(table[column].to_numpy(float) - target)))]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# The earlier prior-bound implementation was removed.  The active detector
# below has no path that reads a previous stage table.



def analyze_condition(
    item: object,
    localization_all: pd.DataFrame,
    topology: dict,
    qc_row: pd.Series,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """Detect all stages without reading any previous stage boundary."""
    thermo = read_thermo(Path(item.source_file), float(item.sigma_MPa))
    signals = build_thermo_signals(thermo)
    primary = fit_primary_transition(thermo)
    time = signals["time_after_loading_ns"].to_numpy(float)
    raw_strain = signals["corrected_creep_strain"].to_numpy(float)
    log_rate = signals["log_strain_rate"].to_numpy(float)
    load_offset_ns = float(thermo.attrs["load_time_fs"]) / 1.0e6
    timestep_fs = float(thermo.attrs["timestep_fs"])

    chain = load_chain_metrics(item)
    chain["time_after_loading_ns"] = chain["time_ps"].to_numpy(float) / 1000.0 - load_offset_ns
    localization = prepare_localization_metrics(
        item, localization_all, chain, load_offset_ns, timestep_fs
    )
    trajectory_coverage_pass = bool(
        len(chain) == len(localization)
        and np.array_equal(
            chain["step"].to_numpy(int), localization["timestep"].to_numpy(int)
        )
    )

    # t12 comes from the primary-model rate equality. Two early-only
    # detectors provide a sensitivity bracket and never act as priors.
    t12 = float(primary["t12_ns"])
    t12_hinge = segmented_early_hinge(time, raw_strain)
    t12_settle = early_rate_settle(signals)
    t12_candidates = np.asarray(
        [
            float(primary["t12_lower_ns"]),
            t12_hinge,
            t12_settle,
            float(primary["t12_upper_ns"]),
        ],
        dtype=float,
    )

    # Structural candidates all scan the complete trajectory clock.
    chain_lower = first_sustained_metric(
        chain, "voxel_fraction_below_half_global", 0.01, frames=2
    )
    chain_center = first_sustained_metric(
        chain, "voxel_fraction_below_0p1", 0.01, frames=2
    )
    chain_upper = first_sustained_metric(
        chain, "voxel_fraction_below_0p1", 0.02, frames=2
    )
    tc_chain_candidate = first_sustained_metric(
        chain, "voxel_fraction_below_0p1", 0.05, frames=2
    )
    onset_localization = first_sustained_metric(
        localization, "low_occupancy_fraction", 0.01, frames=2
    )
    tc_localization_candidate = first_sustained_metric(
        localization, "low_occupancy_fraction", 0.10, frames=2
    )
    t23_localization_candidate = first_sustained_metric(
        localization, "raw_localization_score", 3.0, frames=2
    )
    (
        t23_chain_candidate,
        chain_rate_center,
        chain_rate_mad,
        chain_rate,
    ) = chain_rate_anomaly(chain)

    # This bound is independently observed from the full trajectory. No old
    # t23/tc enters the tangent search.
    structural_bound = float(np.nanmin([chain_lower, onset_localization]))
    smooth_points = int(signals.attrs["smoothing_points"])
    t12_index = int(np.argmin(np.abs(time - t12)))
    bound_index = int(np.argmin(np.abs(time - structural_bound)))
    hinge_index = find_t23_sustained(
        time, log_rate, t12_index, bound_index, smooth_points
    )
    warning_index = find_t23_curve_knee(
        time,
        signals["strain_smooth"].to_numpy(float),
        t12_index,
        hinge_index,
        bound_index,
        smooth_points,
    )
    warning = float(time[warning_index])
    smooth, stage_rate, stage_smoothing_ns = stage_smooth(
        time, raw_strain, structural_bound
    )
    developed_index = convex_curve_knee(
        time, smooth, warning, structural_bound, stage_smoothing_ns
    )
    developed = float(time[developed_index])
    dt = float(np.median(np.diff(time)))
    secondary_start = max(2.0 * t12, 0.10 * warning)
    secondary_stop = max(secondary_start + 8.0 * dt, 0.60 * warning)
    secondary_mask = (time >= secondary_start) & (time <= secondary_stop)
    secondary_intercept, secondary_rate, secondary_noise = robust_linear_fit(
        time[secondary_mask], smooth[secondary_mask]
    )
    tangent_half_window = max(0.12 * stage_smoothing_ns, 8.0 * dt)
    tertiary_mask = (
        (time >= developed - tangent_half_window)
        & (time <= developed + tangent_half_window)
    )
    tertiary_intercept, tertiary_rate, _ = robust_linear_fit(
        time[tertiary_mask], smooth[tertiary_mask]
    )
    if tertiary_rate <= secondary_rate:
        raise RuntimeError(f"Non-accelerating tertiary tangent for {item.condition}")
    tangent_intersection = (
        tertiary_intercept - secondary_intercept
    ) / (secondary_rate - tertiary_rate)
    t23_tangent_candidate = float(
        np.clip(tangent_intersection, warning, developed)
    )
    t23_candidates = np.asarray(
        [
            t23_tangent_candidate,
            t23_chain_candidate,
            t23_localization_candidate,
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(t23_candidates)):
        raise RuntimeError(f"Missing independent t23 candidate for {item.condition}")
    t23 = float(np.median(t23_candidates))

    # tc detectors scan from zero independently and are fused afterwards.
    score_baseline = (time >= max(t12, 0.020)) & (time <= t23)
    if np.count_nonzero(score_baseline) < 20:
        score_baseline = (time >= t12) & (time <= t23)
    thermo_score, _ = standardized_thermo_score(signals, score_baseline)
    onset_thermo = first_threshold_time(
        time, thermo_score, 8.0, frames=10, minimum_time=0.0
    )
    tc_thermo_candidate = first_threshold_time(
        time,
        signals["strain_rate_per_ns"].to_numpy(float),
        10.0,
        frames=10,
        minimum_time=0.0,
    )
    onset_candidates = np.asarray(
        [onset_thermo, onset_localization, chain_lower], dtype=float
    )
    tc_candidates = np.asarray(
        [tc_thermo_candidate, tc_localization_candidate, tc_chain_candidate],
        dtype=float,
    )
    if not np.all(np.isfinite(onset_candidates)) or not np.all(
        np.isfinite(tc_candidates)
    ):
        raise RuntimeError(f"Missing independent tc candidate for {item.condition}")
    tc_onset = float(np.median(onset_candidates))
    tc = float(np.median(tc_candidates))
    ordering_pass = bool(0.0 < t12 < t23 < tc_onset < tc < float(time[-1]))

    t12_abs = t12 + load_offset_ns
    t23_abs = t23 + load_offset_ns
    onset_abs = tc_onset + load_offset_ns
    tc_abs = tc + load_offset_ns
    tc_chain_row = nearest_row(chain, "time_ps", 1000.0 * tc_abs)
    t23_chain_row = nearest_row(chain, "time_ps", 1000.0 * t23_abs)
    tc_bond_fraction = float(tc_chain_row["backbone_bond_fraction_gt_2A"])
    qc_pass = str(qc_row["qc_pass"]).lower() == "true"
    topology_qc = bool(
        qc_pass
        and int(topology["n_atoms"]) == int(qc_row["data_atom_count"])
        and int(qc_row["data_total_bonds_declared"]) == 749_950
        and len(topology["bonds"]) == 99_950
        and len(topology["angles"]) == 99_900
    )
    t23_spread = float(np.max(t23_candidates) - np.min(t23_candidates))
    t23_consensus = (
        "wide_interval" if t23_spread > 0.050 else "three_domain_consensus"
    )
    preliminary_pass = bool(
        ordering_pass
        and topology_qc
        and trajectory_coverage_pass
        and tc_bond_fraction == 0.0
    )
    decision_status = (
        "raw_joint_pending_keyframe_validation"
        if preliminary_pass
        else "raw_joint_review"
    )

    secondary_line = secondary_intercept + secondary_rate * time
    residual = smooth - secondary_line
    row = {
        "condition": item.condition,
        "T_K": float(item.T_K),
        "sigma_MPa": float(item.sigma_MPa),
        "load_offset_ns": load_offset_ns,
        "timestep_fs": timestep_fs,
        "t12_ns_after_loading": t12,
        "t12_lower_ns_after_loading": float(np.nanmin(t12_candidates)),
        "t12_upper_ns_after_loading": float(np.nanmax(t12_candidates)),
        "t12_primary_q25_ns_after_loading": float(primary["t12_lower_ns"]),
        "t12_primary_q75_ns_after_loading": float(primary["t12_upper_ns"]),
        "t12_early_hinge_ns_after_loading": t12_hinge,
        "t12_rate_settle_ns_after_loading": t12_settle,
        "t12_trajectory_time_ns": t12_abs,
        "t23_warning_ns_after_loading": warning,
        "t23_developed_knee_ns_after_loading": developed,
        "t23_tangent_candidate_ns_after_loading": t23_tangent_candidate,
        "t23_chain_rate_candidate_ns_after_loading": t23_chain_candidate,
        "t23_localization_candidate_ns_after_loading": t23_localization_candidate,
        "t23_candidate_lower_ns_after_loading": float(np.min(t23_candidates)),
        "t23_candidate_upper_ns_after_loading": float(np.max(t23_candidates)),
        "t23_candidate_spread_ns": t23_spread,
        "t23_ns_after_loading": t23,
        "t23_trajectory_time_ns": t23_abs,
        "tc_onset_thermo_candidate_ns_after_loading": onset_thermo,
        "tc_onset_localization_candidate_ns_after_loading": onset_localization,
        "tc_onset_chain_candidate_ns_after_loading": chain_lower,
        "tc_onset_ns_after_loading": tc_onset,
        "tc_thermo_rate_candidate_ns_after_loading": tc_thermo_candidate,
        "tc_localization_candidate_ns_after_loading": tc_localization_candidate,
        "tc_chain_candidate_ns_after_loading": tc_chain_candidate,
        "tc_candidate_lower_ns_after_loading": float(np.min(tc_candidates)),
        "tc_candidate_upper_ns_after_loading": float(np.max(tc_candidates)),
        "tc_ns_after_loading": tc,
        "tc_onset_trajectory_time_ns": onset_abs,
        "tc_trajectory_time_ns": tc_abs,
        "chain_instability_lower_ns_after_loading": chain_lower,
        "chain_instability_center_ns_after_loading": chain_center,
        "chain_instability_upper_ns_after_loading": chain_upper,
        "epsilon_t12": interpolate(time, raw_strain, t12),
        "epsilon_t23": interpolate(time, raw_strain, t23),
        "epsilon_tc_onset": interpolate(time, raw_strain, tc_onset),
        "epsilon_tc": interpolate(time, raw_strain, tc),
        "secondary_rate_per_ns": secondary_rate,
        "secondary_rate_noise_per_ns": secondary_noise,
        "chain_secondary_rate_per_ns": chain_rate_center,
        "chain_secondary_rate_mad_per_ns": chain_rate_mad,
        "tertiary_tangent_rate_per_ns": tertiary_rate,
        "failure_rate_multiplier_at_tc": interpolate(
            time, signals["strain_rate_per_ns"].to_numpy(float), tc
        )
        / max(secondary_rate, EPS),
        "t23_trajectory_support": t23_consensus,
        "tc_onset_inside_chain_bracket": bool(
            min(chain_lower, onset_localization) - 0.0021
            <= tc_onset
            <= max(chain_center, onset_localization) + 0.0021
        ),
        "tc_after_structural_onset": bool(tc >= chain_lower),
        "tc_chain_frame_time_ns": float(tc_chain_row["time_ps"]) / 1000.0,
        "tc_density_g_cm3": float(tc_chain_row["global_density_g_cm3"]),
        "tc_axial_strain_trajectory": float(tc_chain_row["axial_strain"]),
        "tc_low_density_fraction": float(tc_chain_row["voxel_fraction_below_0p1"]),
        "tc_backbone_P2": float(tc_chain_row["backbone_P2"]),
        "tc_backbone_bond_max_A": float(tc_chain_row["backbone_bond_max_A"]),
        "tc_backbone_bond_fraction_gt_2A": tc_bond_fraction,
        "t23_chain_frame_time_ns": float(t23_chain_row["time_ps"]) / 1000.0,
        "trajectory_frames_analyzed": int(len(chain)),
        "trajectory_coverage_pass": trajectory_coverage_pass,
        "data_trajectory_qc_pass": qc_pass,
        "topology_qc_pass": topology_qc,
        "ordering_pass": ordering_pass,
        "decision_status": decision_status,
    }
    detail = {
        **row,
        "primary_fits": primary["fits"],
        "thermo_source": str(Path(item.source_file)),
        "trajectory_source": str(Path(item.trajectory_file)),
        "topology_source": str(Path(item.topology_file)),
        "chain_metric_source": str(Path(item.chain_metrics_file)),
        "localization_metric_source": str(FULL_TRAJECTORY_METRICS),
        "thermo_sha256": sha256(Path(item.source_file)),
        "trajectory_size_bytes": Path(item.trajectory_file).stat().st_size,
        "topology_n_atoms": int(topology["n_atoms"]),
        "topology_backbone_bonds": int(len(topology["bonds"])),
        "topology_backbone_angles": int(len(topology["angles"])),
        "data_total_bonds": int(qc_row["data_total_bonds_declared"]),
        "stage_smoothing_ns": stage_smoothing_ns,
        "thermo_signal_smoothing_ps": float(signals.attrs["smoothing_ps"]),
        "localization_score_features": localization.attrs["score_features"],
        "localization_baseline_frames": localization.attrs[
            "baseline_frame_count"
        ],
        "legacy_stage_tables_read": False,
        "old_truncated_void_series_read": False,
        "machine_learning_predictions_read": False,
    }
    arrays = {
        "time": time,
        "raw_strain": raw_strain,
        "smooth": smooth,
        "stage_rate": stage_rate,
        "thermo_rate": signals["strain_rate_per_ns"].to_numpy(float),
        "thermo_score": thermo_score,
        "residual": residual,
        "secondary_line": secondary_line,
        "chain": chain,
        "chain_rate": chain_rate,
        "localization": localization,
        "load_offset_ns": load_offset_ns,
    }
    return row, detail, arrays


def plot_condition(row: dict[str, object], arrays: dict[str, object], output: Path) -> None:
    time = np.asarray(arrays["time"], float)
    raw = np.asarray(arrays["raw_strain"], float)
    smooth = np.asarray(arrays["smooth"], float)
    rate = np.asarray(arrays["stage_rate"], float)
    thermo_score = np.asarray(arrays["thermo_score"], float)
    line = np.asarray(arrays["secondary_line"], float)
    residual = np.asarray(arrays["residual"], float)
    chain = arrays["chain"]
    localization = arrays["localization"]
    end = min(
        float(time[-1]),
        float(row["tc_ns_after_loading"])
        + max(0.006, 0.08 * (float(row["tc_ns_after_loading"]) - float(row["t23_ns_after_loading"])),),
    )
    visible = time <= end
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 9.2), sharex=True)
    axes[0].plot(time[visible], raw[visible], color="#111827", lw=1.0, label="raw thermo strain")
    axes[0].plot(time[visible], smooth[visible], color="#2563eb", lw=1.1, label="robust stage smooth")
    axes[0].plot(time[visible], line[visible], color="#64748b", ls="--", lw=1.0, label="secondary tangent")
    axes[0].set_ylabel("Corrected creep strain")
    axes[0].legend(fontsize=8)
    axes[1].semilogy(time[visible], np.maximum(rate[visible], 1.0e-8), color="#7c3aed", lw=1.0, label="stage-scale strain rate")
    axes[1].plot(time[visible], np.maximum(residual[visible], 1.0e-8), color="#059669", lw=1.0, label="positive tangent residual")
    axes[1].plot(time[visible], np.maximum(thermo_score[visible], 1.0e-8), color="#0f766e", lw=0.9, label="raw-thermo joint score")
    axes[1].set_ylabel("Rate / residual (log)")
    axes[1].legend(fontsize=8)
    chain_time = chain["time_after_loading_ns"].to_numpy(float)
    axes[2].plot(chain_time, 100.0 * chain["voxel_fraction_below_half_global"], color="#d97706", label="density < 0.5 global (%)")
    axes[2].plot(chain_time, 100.0 * chain["voxel_fraction_below_0p1"], color="#dc2626", label="density < 0.1 g cm-3 (%)")
    localization_time = localization["time_after_loading_ns"].to_numpy(float)
    axes[2].plot(localization_time, 100.0 * localization["low_occupancy_fraction"], color="#0891b2", lw=1.0, label="15 A low-occupancy cells (%)")
    axes[2].set_ylabel("Trajectory structural signal")
    axes[2].set_xlabel("Time after 95% target stress (ns)")
    axes[2].set_xlim(0.0, end)
    axes[2].legend(fontsize=8, ncol=2)
    markers = (
        ("t12_ns_after_loading", "#2563eb", ":", "t12"),
        ("t23_ns_after_loading", "#d97706", "--", "t23"),
        ("tc_onset_ns_after_loading", "#f97316", ":", "tc onset"),
        ("tc_ns_after_loading", "#dc2626", "--", "tc confirmed"),
    )
    for ax in axes:
        ax.axvspan(
            float(row["t23_candidate_lower_ns_after_loading"]),
            float(row["t23_candidate_upper_ns_after_loading"]),
            color="#f59e0b",
            alpha=0.08,
        )
        ax.axvspan(
            float(row["tc_candidate_lower_ns_after_loading"]),
            float(row["tc_candidate_upper_ns_after_loading"]),
            color="#ef4444",
            alpha=0.08,
        )
        for key, color, style, label in markers:
            ax.axvline(float(row[key]), color=color, ls=style, lw=1.15, label=label if ax is axes[0] else None)
        ax.grid(alpha=0.22)
    axes[0].legend(fontsize=7.7, ncol=2)
    fig.suptitle(f"{row['condition']}: independent raw thermo + complete trajectory + data topology", y=0.995)
    fig.tight_layout()
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def write_report(summary: pd.DataFrame, output: Path) -> None:
    lines = [
        "# 六个 2 ps PMMA 工况：全时间轴、无机器学习阶段综合判定",
        "",
        "## 判定口径",
        "",
        "当前入口不读取任何机器学习预测点、历史阶段表或旧截断空洞序列。输入是原始 thermo `.dat`、完整 2 ps `.lammpstrj`、LAMMPS `.data`，以及从这些原始文件逐帧重建且与 dump 一一对齐的全原子链/密度指标和快速空间局域化指标。",
        "活动空间局域化表使用严格列白名单，只包含轨迹路径、帧号、timestep、盒体积/数密度及五个原始占据统计；不含任何历史标准化列、局域化总分、阶段标签或预测时间。所有标准化和候选检测均在本次运行内重新计算。",
        "",
        "- `t12`：早期原始 thermo 拟合“指数松弛 + 线性蠕变”，以瞬态速率等于稳态速率定义主点；0–30 ps 双直线铰点和早期速率稳定点给出敏感性区间。",
        "- `t23`：三个候选分别生成，再取中位数：thermo 二阶段切线—三级局部切线交点、全原子轨迹轴向应变率超过二阶段基线 `5 MAD` 的持续点、从原始占据统计重新标准化的局域化分数持续点。thermo 切线候选仅用同一条原始轨迹给出的结构上界辅助限定拟合区，属于跨域定界，不读取任何旧阶段点。",
        "- `tc onset`：从零时刻全轴扫描的 thermo 多通道分数、15 Å 低占据体素 1% 和全原子低于半平均密度体素 1% 三个候选的中位数。",
        "- `tc`：从零时刻全轴扫描的 thermo 应变率 10/ns、低占据体素 10% 和极低密度体素 5% 三个确认候选的中位数。任何旧 `tc` 都没有作为搜索下界。",
        "- 1.5 Å 周期空洞在上述时间独立确定后，直接从完整 `.lammpstrj` 抽取最近帧重算，仅作高分辨率物理验证，不反向吸附阶段点。",
        "- `.data` 是硬性证据：核对 75 万原子 ID 全集、`id→type/mol`、盒边界、PBC 坐标、总键数、主链键和连续主链角；任一项失败均不得确认。",
        "- 所有主时间以“平滑轴向应力首次达到目标值 95%”为零点；另列轨迹文件时间，避免约 5–6 ps 的时钟混用。",
        "",
        "## 最终结果",
        "",
        "| 工况 | t12/ns | t23/ns（候选区间） | tc onset/ns | tc/ns（候选区间） | 轨迹 tc/ns | tc孔隙率 | tc最大孔洞/Å | 状态 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {int(row.T_K)} K / {row.sigma_MPa:g} MPa | {row.t12_ns_after_loading:.6f} | "
            f"{row.t23_ns_after_loading:.6f}（{row.t23_candidate_lower_ns_after_loading:.6f}–{row.t23_candidate_upper_ns_after_loading:.6f}） | "
            f"{row.tc_onset_ns_after_loading:.6f} | "
            f"{row.tc_ns_after_loading:.6f}（{row.tc_candidate_lower_ns_after_loading:.6f}–{row.tc_candidate_upper_ns_after_loading:.6f}） | {row.tc_trajectory_time_ns:.6f} | "
            f"{row.tc_keyframe_phi_v:.4f} | {row.tc_keyframe_max_void_radius_A:.2f} | {row.decision_status} |"
        )
    wide = summary[summary["t23_candidate_spread_ns"] > 0.050]
    if len(wide):
        lines.extend(["", "### `t23` 候选分歧", ""])
        for row in wide.itertuples(index=False):
            lines.append(
                f"- {int(row.T_K)} K / {row.sigma_MPa:g} MPa：原始空间局域化前兆为 "
                f"{row.t23_localization_candidate_ns_after_loading:.6f} ns，thermo 切线交点为 "
                f"{row.t23_tangent_candidate_ns_after_loading:.6f} ns，全原子链应变率持续上升为 "
                f"{row.t23_chain_rate_candidate_ns_after_loading:.6f} ns。主点取三者中位数，"
                "同时保留完整候选区间，不把早期结构前兆等同于宏观三级起点。"
            )
    lines.extend(
        [
            "",
            "## 物理解释与边界",
            "",
            "`tc onset → tc` 是微观局域化开始与宏观/结构持续失控确认之间的物理过渡区，不是统计置信区间。表中的候选区间表示不同独立探测域的离散程度。OPLS-AA 使用固定键势，因此这里的 `tc` 是机械承载失稳，不是共价键断裂。",
            "",
            "所有工况在最终 `tc` 邻近主链键超过 2 Å 的比例仍为零；这排除了把阶段点误解释为断键时间。周期空洞关键帧来自完整轨迹直接重算，不读取任何旧 `tc` 截断表。",
            "周期空洞的绝对孔隙率和最大孔洞尺寸对体素/探针参数有敏感性；这里把跨阶段单调增长和跨工况共同层次作为主要验证，绝对数值不单独决定阶段时间。",
        ]
    )
    (output / "analysis_report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    manifest = pd.read_csv(args.manifest)
    output = args.output.resolve()
    plot_dir = output / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    forbidden_manifest_columns = {
        name
        for name in manifest.columns
        if name.startswith("pred_") or name in {"void_series_file", "stage_file"}
    }
    if forbidden_manifest_columns:
        raise RuntimeError(
            f"Manifest contains forbidden prior/legacy inputs: {sorted(forbidden_manifest_columns)}"
        )
    if not FULL_TRAJECTORY_METRICS.is_file():
        raise FileNotFoundError(FULL_TRAJECTORY_METRICS)
    if not DATA_TRAJECTORY_QC.is_file():
        raise FileNotFoundError(
            f"Run raw_joint_data_trajectory_qc.py first: {DATA_TRAJECTORY_QC}"
        )
    localization_columns = pd.read_csv(FULL_TRAJECTORY_METRICS, nrows=0).columns.tolist()
    missing_localization_columns = sorted(
        set(LOCALIZATION_RAW_COLUMNS) - set(localization_columns)
    )
    unexpected_localization_columns = sorted(
        set(localization_columns) - set(LOCALIZATION_RAW_COLUMNS)
    )
    if missing_localization_columns or unexpected_localization_columns:
        raise RuntimeError(
            "Raw trajectory occupancy table failed its exact column allow-list: "
            f"missing={missing_localization_columns}, "
            f"unexpected={unexpected_localization_columns}"
        )
    localization_all = pd.read_csv(
        FULL_TRAJECTORY_METRICS, usecols=LOCALIZATION_RAW_COLUMNS
    )
    qc = pd.read_csv(DATA_TRAJECTORY_QC).set_index("condition")
    rows: list[dict[str, object]] = []
    details: dict[str, object] = {}
    array_cache: dict[str, dict[str, object]] = {}
    topology_cache: dict[str, dict] = {}
    for item in manifest.itertuples(index=False):
        if item.condition not in qc.index:
            raise RuntimeError(f"Missing data/trajectory QC: {item.condition}")
        topology_path = str(Path(item.topology_file).resolve())
        if topology_path not in topology_cache:
            topology_cache[topology_path] = chain_tools.load_topology(Path(topology_path))
        row, detail, arrays = analyze_condition(
            item,
            localization_all,
            topology_cache[topology_path],
            qc.loc[item.condition],
        )
        rows.append(row)
        details[item.condition] = detail
        array_cache[item.condition] = arrays
    summary = pd.DataFrame(rows).sort_values(["T_K", "sigma_MPa"]).reset_index(drop=True)

    # Write the independently detected times before optional keyframe auditing;
    # the keyframe utility reads this table and never feeds times back into the
    # detector.
    summary.to_csv(output / "stage_times_raw_joint.csv", index=False)
    keyframe_path = output / "periodic_void_keyframes" / "periodic_void_keyframes.csv"
    summary["periodic_void_keyframe_validated"] = False
    summary["periodic_void_progression_validated"] = False
    for column in [
        "t23_void_frame_time_ns",
        "t23_phi_v",
        "t23_max_void_radius_A",
        "tc_void_frame_time_ns",
        "tc_phi_v_if_covered",
        "tc_max_void_radius_A_if_covered",
        "tc_keyframe_frame_time_ns",
        "tc_keyframe_phi_v",
        "tc_keyframe_D_fv",
        "tc_keyframe_C_v",
        "tc_keyframe_max_void_radius_A",
    ]:
        summary[column] = np.nan
    summary["tc_void_covered"] = False
    if keyframe_path.is_file():
        keyframes = pd.read_csv(keyframe_path)
        expected_locations = {"initial", "t23", "tc_onset", "tc_confirmed"}
        for index, stage_row in summary.iterrows():
            condition = str(stage_row["condition"])
            selected = keyframes[keyframes["condition"] == condition].set_index("location")
            if set(selected.index) != expected_locations:
                continue
            targets = {
                "initial": 0.0,
                "t23": float(stage_row["t23_trajectory_time_ns"]),
                "tc_onset": float(stage_row["tc_onset_trajectory_time_ns"]),
                "tc_confirmed": float(stage_row["tc_trajectory_time_ns"]),
            }
            time_valid = all(
                abs(float(selected.loc[name, "frame_time_ns"]) - target) <= 0.0011
                for name, target in targets.items()
            )
            atom_valid = bool(
                np.all(selected["atom_count"].to_numpy(int) == 750_000)
            )
            phi = selected.loc[
                ["initial", "t23", "tc_onset", "tc_confirmed"], "phi_v"
            ].to_numpy(float)
            radius = selected.loc[
                ["initial", "t23", "tc_onset", "tc_confirmed"],
                "max_void_equivalent_radius_A",
            ].to_numpy(float)
            progression = bool(np.all(np.diff(phi) > 0.0) and np.all(np.diff(radius) > 0.0))
            validated = bool(time_valid and atom_valid and progression)
            t23_frame = selected.loc["t23"]
            tc_frame = selected.loc["tc_confirmed"]
            summary.loc[index, "t23_void_frame_time_ns"] = float(t23_frame["frame_time_ns"])
            summary.loc[index, "t23_phi_v"] = float(t23_frame["phi_v"])
            summary.loc[index, "t23_max_void_radius_A"] = float(
                t23_frame["max_void_equivalent_radius_A"]
            )
            summary.loc[index, "tc_void_frame_time_ns"] = float(tc_frame["frame_time_ns"])
            summary.loc[index, "tc_phi_v_if_covered"] = float(tc_frame["phi_v"])
            summary.loc[index, "tc_max_void_radius_A_if_covered"] = float(
                tc_frame["max_void_equivalent_radius_A"]
            )
            summary.loc[index, "tc_keyframe_frame_time_ns"] = float(tc_frame["frame_time_ns"])
            summary.loc[index, "tc_keyframe_phi_v"] = float(tc_frame["phi_v"])
            summary.loc[index, "tc_keyframe_D_fv"] = float(tc_frame["D_fv"])
            summary.loc[index, "tc_keyframe_C_v"] = float(tc_frame["C_v"])
            summary.loc[index, "tc_keyframe_max_void_radius_A"] = float(
                tc_frame["max_void_equivalent_radius_A"]
            )
            summary.loc[index, "tc_void_covered"] = time_valid
            summary.loc[index, "periodic_void_keyframe_validated"] = validated
            summary.loc[index, "periodic_void_progression_validated"] = progression
            if validated and str(stage_row["decision_status"]) == "raw_joint_pending_keyframe_validation":
                summary.loc[index, "decision_status"] = (
                    "raw_joint_confirmed_wide_t23_interval"
                    if float(stage_row["t23_candidate_spread_ns"]) > 0.050
                    else "raw_joint_confirmed"
                )

    for final_row in summary.to_dict(orient="records"):
        condition = str(final_row["condition"])
        details[condition]["final_decision_status"] = final_row["decision_status"]
        details[condition]["periodic_void_keyframe_validated"] = bool(
            final_row["periodic_void_keyframe_validated"]
        )
        details[condition]["periodic_void_progression_validated"] = bool(
            final_row["periodic_void_progression_validated"]
        )
        details[condition]["tc_keyframe_phi_v"] = final_row["tc_keyframe_phi_v"]
        details[condition]["tc_keyframe_max_void_radius_A"] = final_row[
            "tc_keyframe_max_void_radius_A"
        ]

    candidate_rows: list[dict[str, object]] = []
    detector_columns = {
        "t12": {
            "primary_rate_equality": "t12_ns_after_loading",
            "early_two_line_hinge": "t12_early_hinge_ns_after_loading",
            "early_rate_settle": "t12_rate_settle_ns_after_loading",
        },
        "t23": {
            "thermo_tangent_intersection": "t23_tangent_candidate_ns_after_loading",
            "full_atom_chain_rate_5mad": "t23_chain_rate_candidate_ns_after_loading",
            "raw_localization_score3": "t23_localization_candidate_ns_after_loading",
        },
        "tc_onset": {
            "raw_thermo_score8": "tc_onset_thermo_candidate_ns_after_loading",
            "trajectory_low_occupancy_1pct": "tc_onset_localization_candidate_ns_after_loading",
            "full_atom_half_density_1pct": "tc_onset_chain_candidate_ns_after_loading",
        },
        "tc": {
            "raw_thermo_rate_10_per_ns": "tc_thermo_rate_candidate_ns_after_loading",
            "trajectory_low_occupancy_10pct": "tc_localization_candidate_ns_after_loading",
            "full_atom_extreme_density_5pct": "tc_chain_candidate_ns_after_loading",
        },
    }
    for stage_row in summary.itertuples(index=False):
        for stage, detectors in detector_columns.items():
            fused = float(getattr(stage_row, f"{stage}_ns_after_loading"))
            for detector, column in detectors.items():
                candidate_rows.append(
                    {
                        "condition": stage_row.condition,
                        "stage": stage,
                        "detector": detector,
                        "candidate_ns_after_loading": float(getattr(stage_row, column)),
                        "fused_ns_after_loading": fused,
                    }
                )
    pd.DataFrame(candidate_rows).to_csv(
        output / "stage_candidate_evidence.csv", index=False
    )

    for stage_row in summary.to_dict(orient="records"):
        plot_condition(
            stage_row,
            array_cache[str(stage_row["condition"])],
            plot_dir / f"{stage_row['condition']}.png",
        )
    summary.to_csv(output / "stage_times_raw_joint.csv", index=False)
    (output / "evidence_details.json").write_text(
        json.dumps(details, indent=2, allow_nan=True) + "\n", encoding="utf-8"
    )
    write_report(summary, output)
    print(
        summary[
            [
                "condition",
                "t12_ns_after_loading",
                "t23_ns_after_loading",
                "tc_onset_ns_after_loading",
                "tc_ns_after_loading",
                "decision_status",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
