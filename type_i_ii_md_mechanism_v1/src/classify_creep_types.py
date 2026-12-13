#!/usr/bin/env python3
"""Mechanics-only Type-I/Type-II creep classification.

This module intentionally reads only the condition table and raw thermo files.
It never reads void, chain, localization, t12/t23, or historical class labels.
The accepted endpoint (tc) is an admissible censoring boundary supplied by the
condition table; it is not used to create a stage boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.optimize import least_squares
from scipy.signal import savgol_coeffs, savgol_filter


VERSION_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = VERSION_ROOT.parent
DATA_DIR = VERSION_ROOT / "data"
CONDITIONS_FILE = WORKSPACE / "paper_data" / "conditions_used.csv"

RAW_COLUMNS = [
    "step",
    "time_fs",
    "axial_strain",
    "axial_stress_GPa",
    "temp_K",
    "pxx_atm",
    "pyy_atm",
    "pzz_atm",
    "lx_A",
    "ly_A",
    "lz_A",
    "density_g_cm3",
    "lat1_strain",
    "lat2_strain",
]

LOAD_FRACTION = 0.95
STRESS_SMOOTHING_SPAN_NS = 0.005
SMOOTHING_TARGET_SPANS_NS = (0.040, 0.060, 0.080)
TOLERANCES = (0.03, 0.05, 0.10)
POLYORDER = 3
DEFAULT_BOOTSTRAPS = 1000
DEFAULT_SEED = 20260905
PRIMARY_SPAN_NS = 0.060
PRIMARY_TOLERANCE = 0.05
ANALYSIS_GRID_NS = 0.0005  # 0.5 ps; load origin is still detected on raw 0.1 ps thermo
MIN_RESIDUAL_BLOCK_NS = 0.005
MAX_RESIDUAL_BLOCK_NS = 0.020
STRONG_BIC_DELTA = 6.0


@dataclass
class Curve:
    condition: str
    temperature_K: int
    stress_MPa: float
    source: Path
    endpoint_reason: str
    boundary_source: str
    accepted_endpoint_time_ns: float | None
    load_completion_time_ns: float
    load_completion_strain: float
    time_ns: np.ndarray
    strain: np.ndarray
    stress_MPa_measured: np.ndarray
    temperature_measured_K: np.ndarray
    lx_A: np.ndarray
    ly_A: np.ndarray
    lz_A: np.ndarray
    qc_truncated: bool
    qc_truncation_reason: str
    qc_truncation_trigger_time_ns: float | None


def sha256_file(path: Path, chunk_size: int = 2**20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def robust_sigma(values: np.ndarray) -> float:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan")
    center = float(np.median(values))
    return float(1.4826 * np.median(np.abs(values - center)))


def window_points(target_span_ns: float, dt_ns: float, n: int) -> int:
    """Return odd SG point count whose first-to-last span matches target."""

    points = int(round(target_span_ns / dt_ns)) + 1
    if points % 2 == 0:
        points += 1
    points = max(points, POLYORDER + 2 + ((POLYORDER + 2) % 2 == 0))
    if points >= n:
        points = n - 1 if n % 2 == 0 else n - 2
    if points <= POLYORDER or points < 5:
        raise ValueError(f"Curve has only {n} samples; SG window cannot be formed")
    return points


def read_raw_thermo(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        comment="#",
        sep=r"\s+",
        header=None,
        names=RAW_COLUMNS,
        usecols=range(len(RAW_COLUMNS)),
    )
    for column in RAW_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = (
        frame.dropna(subset=["time_fs", "axial_strain", "axial_stress_GPa", "temp_K"])
        .sort_values("time_fs")
        .drop_duplicates("time_fs", keep="last")
        .reset_index(drop=True)
    )
    if len(frame) < 25:
        raise ValueError(f"Too few valid thermo records: {path}")
    return frame


def first_load_index(time_ns: np.ndarray, stress_MPa: np.ndarray, target_MPa: float) -> int:
    dt = float(np.median(np.diff(time_ns)))
    points = window_points(STRESS_SMOOTHING_SPAN_NS, dt, len(time_ns))
    smooth = (
        pd.Series(stress_MPa)
        .rolling(points, center=True, min_periods=max(3, points // 5))
        .median()
        .to_numpy(float)
    )
    hits = np.flatnonzero(np.isfinite(smooth) & (smooth >= LOAD_FRACTION * target_MPa))
    if not len(hits):
        raise ValueError(f"Stress never reaches 95% of {target_MPa:g} MPa")
    return int(hits[0])


def _first_sustained(mask: np.ndarray, minimum_points: int) -> int | None:
    run = 0
    for index, value in enumerate(mask):
        run = run + 1 if value else 0
        if run >= minimum_points:
            return index - run + 1
    return None


def load_curve(row: pd.Series) -> Curve:
    source = WORKSPACE / Path(str(row["selected_source"]))
    frame = read_raw_thermo(source)
    absolute_time_ns = frame["time_fs"].to_numpy(float) / 1.0e6
    raw_strain = frame["axial_strain"].to_numpy(float)
    stress = 1000.0 * frame["axial_stress_GPa"].to_numpy(float)
    temperature = frame["temp_K"].to_numpy(float)
    load_index = first_load_index(absolute_time_ns, stress, float(row["stress_MPa"]))

    zero_time = float(absolute_time_ns[load_index])
    zero_strain = float(raw_strain[load_index])
    time_ns = absolute_time_ns[load_index:] - zero_time
    strain = raw_strain[load_index:] - zero_strain
    stress = stress[load_index:]
    temperature = temperature[load_index:]
    lx = frame["lx_A"].to_numpy(float)[load_index:]
    ly = frame["ly_A"].to_numpy(float)[load_index:]
    lz = frame["lz_A"].to_numpy(float)[load_index:]

    accepted = pd.to_numeric(pd.Series([row.get("accepted_endpoint_time_ns")]), errors="coerce").iloc[0]
    accepted_endpoint = float(accepted) if np.isfinite(accepted) else None
    requested_end = accepted_endpoint if accepted_endpoint is not None else float(time_ns[-1])
    raw_post_arrays = (strain, stress, temperature, lx, ly, lz)
    keep = time_ns < requested_end - 1.0e-12
    kept_time = time_ns[keep]
    kept_arrays = [array[keep] for array in raw_post_arrays]
    if requested_end <= float(time_ns[-1]) + 1.0e-12:
        kept_time = np.r_[kept_time, requested_end]
        kept_arrays = [np.r_[array_kept, np.interp(requested_end, time_ns, array)] for array_kept, array in zip(kept_arrays, raw_post_arrays)]
    time_ns = kept_time
    strain, stress, temperature, lx, ly, lz = kept_arrays

    # Conservative physical-QC guard. A sustained violation is excluded and the
    # curve is treated as censored at the preceding valid record.
    dt = float(np.median(np.diff(time_ns)))
    qc_points = max(3, int(round(0.002 / dt)))
    target = float(row["stress_MPa"])
    stress_points = window_points(STRESS_SMOOTHING_SPAN_NS, dt, len(time_ns))
    stress_smooth = (
        pd.Series(stress).rolling(stress_points, center=True, min_periods=3).median().bfill().ffill().to_numpy(float)
    )
    bad_components = {
        "non-finite thermo/box value": (
            ~np.isfinite(strain)
            | ~np.isfinite(stress_smooth)
            | ~np.isfinite(temperature)
            | ~np.isfinite(lx)
            | ~np.isfinite(ly)
            | ~np.isfinite(lz)
        ),
        "temperature outside nominal +/-15 K": np.abs(temperature - float(row["temperature_K"])) > 15.0,
        "stress below 70% of target": stress_smooth < 0.70 * target,
        "stress above 135% of target": stress_smooth > 1.35 * target,
        "non-positive box length": (lx <= 0) | (ly <= 0) | (lz <= 0),
        "transverse box collapse below 45%": (lx < 0.45 * lx[0]) | (ly < 0.45 * ly[0]),
        "axial box extension above 300%": lz > 3.0 * lz[0],
    }
    component_starts = {
        label: _first_sustained(mask, qc_points) for label, mask in bad_components.items()
    }
    eligible_starts = {
        label: start for label, start in component_starts.items() if start is not None and start >= 10
    }
    qc_label, bad_start = min(eligible_starts.items(), key=lambda item: item[1]) if eligible_starts else ("", None)
    qc_truncated = bad_start is not None
    qc_reason = ""
    qc_trigger_time = None
    if qc_truncated:
        qc_trigger_time = float(time_ns[int(bad_start)])
        end = max(10, int(bad_start))
        time_ns, strain, stress, temperature, lx, ly, lz = (
            array[:end] for array in (time_ns, strain, stress, temperature, lx, ly, lz)
        )
        qc_reason = f"sustained {qc_label}"

    # SG derivatives require a uniform clock. The thermo files are nominally
    # 0.1 ps but contain a single 0.0995 ps splice. Interpolate once to the
    # median-step grid, never across an excluded/QC-truncated endpoint.
    dt_uniform = max(float(np.median(np.diff(time_ns))), ANALYSIS_GRID_NS)
    grid = np.arange(0.0, float(time_ns[-1]) + 0.25 * dt_uniform, dt_uniform)
    grid = grid[grid <= float(time_ns[-1]) + 1.0e-12]
    strain, stress, temperature, lx, ly, lz = (
        np.interp(grid, time_ns, array) for array in (strain, stress, temperature, lx, ly, lz)
    )
    time_ns = grid

    condition = f"MD_{int(row['temperature_K'])}K_{float(row['stress_MPa']):g}MPa"
    return Curve(
        condition=condition,
        temperature_K=int(row["temperature_K"]),
        stress_MPa=float(row["stress_MPa"]),
        source=source,
        endpoint_reason=str(row["endpoint_reason"]),
        boundary_source=str(row.get("boundary_source", "")),
        accepted_endpoint_time_ns=accepted_endpoint,
        load_completion_time_ns=zero_time,
        load_completion_strain=zero_strain,
        time_ns=np.asarray(time_ns, float),
        strain=np.asarray(strain, float),
        stress_MPa_measured=np.asarray(stress, float),
        temperature_measured_K=np.asarray(temperature, float),
        lx_A=np.asarray(lx, float),
        ly_A=np.asarray(ly, float),
        lz_A=np.asarray(lz, float),
        qc_truncated=qc_truncated,
        qc_truncation_reason=qc_reason,
        qc_truncation_trigger_time_ns=qc_trigger_time,
    )


def effective_endpoint_time(curve: Curve) -> float:
    """Return the actual mechanics boundary used after physical-QC censoring."""

    if curve.qc_truncated or curve.accepted_endpoint_time_ns is None:
        return float(curve.time_ns[-1])
    return float(curve.accepted_endpoint_time_ns)


def tc_or_censor_reference_time(curve: Curve) -> float:
    """Return accepted tc, or the observed end when tc is right-censored."""

    if curve.accepted_endpoint_time_ns is not None:
        return float(curve.accepted_endpoint_time_ns)
    return float(curve.time_ns[-1])


def longest_run_containing(mask: np.ndarray, index: int) -> tuple[int, int]:
    if not mask[index]:
        return index, index
    left = index
    right = index
    while left > 0 and mask[left - 1]:
        left -= 1
    while right + 1 < len(mask) and mask[right + 1]:
        right += 1
    return left, right


def near_minimum_interval(
    rate: np.ndarray,
    valid: np.ndarray,
    tolerance: float,
    statistical_rate_band: float = 0.0,
) -> tuple[int, int, int, float]:
    valid_indices = np.flatnonzero(valid & np.isfinite(rate))
    if not len(valid_indices):
        raise ValueError("No valid derivative points")
    # A raw global minimum remains an extreme-value noise estimator even after
    # physical smoothing. Seed the low-rate band with the lower decile, select
    # its longest continuous run, then estimate MCR as that run's median rate.
    seed_mcr = float(np.quantile(rate[valid_indices], 0.10))
    central_scale = float(np.median(np.abs(rate[valid_indices])))
    scale = max(abs(seed_mcr), central_scale, 1.0e-12)
    threshold = seed_mcr + statistical_rate_band + tolerance * scale
    mask = valid & np.isfinite(rate) & (rate <= threshold)
    runs: list[tuple[int, int]] = []
    start = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        if start is not None and (not value or index == len(mask) - 1):
            end = index if value and index == len(mask) - 1 else index - 1
            runs.append((start, end))
            start = None
    if not runs:
        mindex = int(valid_indices[np.argmin(rate[valid_indices])])
        return mindex, mindex, mindex, threshold
    left, right = max(runs, key=lambda pair: (pair[1] - pair[0], -pair[0]))
    mcr_run = float(np.median(rate[left : right + 1]))
    mindex = int(left + np.argmin(np.abs(rate[left : right + 1] - mcr_run)))
    return left, right, mindex, threshold


def _strain_model_hii(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    c, b, a_left, a_right, u = p
    return c + b * x + (a_left / 2.0) * (u**2 - np.maximum(u - x, 0.0) ** 2) + (a_right / 2.0) * np.maximum(x - u, 0.0) ** 2


def _strain_model_hi(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    c, b, a_left, a_right, u1, fraction = p
    u2 = u1 + (1.0 - u1) * fraction
    return c + b * x + (a_left / 2.0) * (u1**2 - np.maximum(u1 - x, 0.0) ** 2) + (a_right / 2.0) * np.maximum(x - u2, 0.0) ** 2


def _block_means(values: np.ndarray, block_points: int) -> np.ndarray:
    groups = []
    for start in range(0, len(values), block_points):
        group = values[start : start + block_points]
        if len(group) >= max(3, block_points // 2):
            groups.append(float(np.mean(group)))
    return np.asarray(groups, float)


def residual_correlation_block(values: np.ndarray, dt_ns: float) -> tuple[int, float]:
    """Choose a physical moving block from the residual autocorrelation.

    The smoothing support is the resolution criterion for a plateau, but it is
    not an effective sample size for model scoring.  The residual first
    non-positive ACF lag is used here, bounded to 5--20 ps.  This keeps BIC/AICc
    from being evaluated on only one or two pseudo-observations for short runs.
    """

    centered = np.asarray(values, float)
    centered = centered[np.isfinite(centered)]
    centered = centered - float(np.mean(centered))
    if len(centered) < 10 or not np.any(centered):
        span_ns = MIN_RESIDUAL_BLOCK_NS
    else:
        max_lag = min(
            len(centered) // 4,
            max(2, int(round(MAX_RESIDUAL_BLOCK_NS / dt_ns))),
        )
        denominator = float(np.dot(centered, centered))
        first_nonpositive = None
        for lag in range(1, max_lag + 1):
            acf = float(np.dot(centered[:-lag], centered[lag:]) / denominator)
            if acf <= 0.0:
                first_nonpositive = lag
                break
        lag = first_nonpositive if first_nonpositive is not None else max_lag
        span_ns = float(np.clip(lag * dt_ns, MIN_RESIDUAL_BLOCK_NS, MAX_RESIDUAL_BLOCK_NS))
    points = max(3, int(round(span_ns / dt_ns)) + 1)
    points = min(points, max(3, len(centered) // 4))
    return points, float((points - 1) * dt_ns)


def _scores(residuals: np.ndarray, block_points: int, k: int) -> tuple[float, float, int, float]:
    block_residuals = _block_means(residuals, block_points)
    n = len(block_residuals)
    rss = max(float(np.sum(block_residuals**2)), np.finfo(float).tiny)
    base = n * math.log(rss / max(n, 1))
    bic = base + k * math.log(max(n, 2))
    aic = base + 2 * k
    aicc = aic + 2 * k * (k + 1) / (n - k - 1) if n > k + 1 else float("nan")
    return aicc, bic, n, rss


def fit_competing_models(time_ns: np.ndarray, strain: np.ndarray, rate: np.ndarray, valid: np.ndarray, block_points: int, empirical: tuple[int, int, int, float]) -> dict:
    duration = float(time_ns[-1] - time_ns[0])
    x = (time_ns - time_ns[0]) / duration
    # Optimize and score on the same non-overlapping correlation-block means.
    # This preserves the nesting of HII inside HI and avoids optimizing one
    # objective while reporting a different, correlation-adjusted objective.
    xf_groups = []
    yf_groups = []
    for start in range(0, len(x), block_points):
        xb = x[start : start + block_points]
        yb = strain[start : start + block_points]
        if len(xb) >= max(3, block_points // 2):
            xf_groups.append(float(np.mean(xb)))
            yf_groups.append(float(np.mean(yb)))
    xf = np.asarray(xf_groups, float)
    yf = np.asarray(yf_groups, float)
    if len(xf) < 8:
        raise ValueError(f"Only {len(xf)} correlation blocks available for nested-model fitting")
    span = max(float(np.ptp(strain)), 1.0e-3)
    lower5 = np.array([-2 * span, 0.0, 0.0, 0.0, 0.005])
    upper5 = np.array([2 * span, 5.0, 100.0, 100.0, 0.995])
    lower6 = np.r_[lower5[:4], 0.005, 0.0]
    upper6 = np.r_[upper5[:4], 0.995, 1.0]
    left, right, mindex, _ = empirical
    u0 = float(np.clip(x[mindex], 0.01, 0.99))
    b0 = float(max(rate[mindex] * duration, 1.0e-10))
    aleft0 = float(max((rate[0] * duration - b0) / max(u0, 1.0e-5), 1.0e-8))
    aright0 = float(max((rate[-1] * duration - b0) / max(1.0 - u0, 1.0e-5), 1.0e-8))
    common = [float(strain[0]), min(b0, 4.0), min(aleft0, 80.0), min(aright0, 80.0)]

    best_hii = None
    for u_start in sorted({u0, 0.20, 0.40, 0.60, 0.80}):
        p0 = np.r_[common, np.clip(u_start, 0.01, 0.99)]
        result = least_squares(lambda p: _strain_model_hii(xf, p) - yf, p0, bounds=(lower5, upper5), max_nfev=500)
        rss = float(np.sum((_strain_model_hii(xf, result.x) - yf) ** 2))
        if best_hii is None or rss < best_hii[0]:
            best_hii = (rss, result.x)
    assert best_hii is not None
    p_hii = best_hii[1]

    u1 = float(np.clip(x[left], 0.005, 0.99))
    u2 = float(np.clip(x[right], u1, 0.995))
    frac0 = float(np.clip((u2 - u1) / max(1.0 - u1, 1.0e-8), 0.0, 1.0))
    best_hi = None
    hi_starts = [
        np.r_[p_hii[:4], p_hii[4], 0.0],  # exact nested HII boundary
        np.r_[common, u1, np.clip(max(frac0, 0.01), 0.0, 1.0)],
        np.r_[common, u1, 0.20],
    ]
    for p0 in hi_starts:
        result = least_squares(lambda p: _strain_model_hi(xf, p) - yf, p0, bounds=(lower6, upper6), max_nfev=600)
        rss = float(np.sum((_strain_model_hi(xf, result.x) - yf) ** 2))
        if best_hi is None or rss < best_hi[0]:
            best_hi = (rss, result.x)

    assert best_hi is not None
    p_hi = best_hi[1]
    residual_hii = strain - _strain_model_hii(x, p_hii)
    residual_hi = strain - _strain_model_hi(x, p_hi)
    aicc_hii, bic_hii, nblocks, rss_hii = _scores(residual_hii, block_points, 5)
    aicc_hi, bic_hi, _, rss_hi = _scores(residual_hi, block_points, 6)
    u1_fit = float(p_hi[4])
    u2_fit = float(u1_fit + (1.0 - u1_fit) * p_hi[5])
    return {
        "HII_aicc": aicc_hii,
        "HI_aicc": aicc_hi,
        "delta_aicc_HII_minus_HI": aicc_hii - aicc_hi if np.isfinite(aicc_hii) and np.isfinite(aicc_hi) else np.nan,
        "HII_bic": bic_hii,
        "HI_bic": bic_hi,
        "delta_bic_HII_minus_HI": bic_hii - bic_hi,
        "model_score_block_count": nblocks,
        "HII_block_rss": rss_hii,
        "HI_block_rss": rss_hi,
        "HI_fit_plateau_start_ns": float(time_ns[0] + u1_fit * duration),
        "HI_fit_plateau_end_ns": float(time_ns[0] + u2_fit * duration),
        "HI_fit_plateau_width_ns": float((u2_fit - u1_fit) * duration),
        "HII_fit_tMCR_ns": float(time_ns[0] + p_hii[4] * duration),
    }


def moving_block_residual(rng: np.random.Generator, residual: np.ndarray, block_points: int) -> np.ndarray:
    n = len(residual)
    starts = rng.integers(0, max(1, n - block_points + 1), size=int(math.ceil(n / block_points)))
    sampled = np.concatenate([residual[s : s + block_points] for s in starts])[:n]
    return sampled - float(np.mean(sampled))


def percentile_ci(values: Iterable[float]) -> tuple[float, float]:
    array = np.asarray(list(values), float)
    array = array[np.isfinite(array)]
    if not len(array):
        return float("nan"), float("nan")
    low, high = np.percentile(array, [2.5, 97.5])
    return float(low), float(high)


def analyze_scale(curve: Curve, target_span_ns: float, n_boot: int, seed: int) -> tuple[list[dict], pd.DataFrame]:
    time = curve.time_ns
    strain = curve.strain
    dt = float(np.median(np.diff(time)))
    # Two transparent half-span filters are composed: a local cubic SG
    # derivative and a same-width moving mean. Their convolution has the
    # requested full physical support (40/60/80 ps).
    points = window_points(target_span_ns / 2.0, dt, len(time))
    convolution_points = 2 * points - 1
    actual_span = float((convolution_points - 1) * dt)
    half = points // 2
    # The source is always raw thermo strain.  SG deriv=0 is the explicit
    # local-polynomial smoothing result; deriv=1 differentiates that same
    # fitted polynomial, i.e. smooth first and then obtain strain rate without
    # importing any precomputed rate series.
    smooth = savgol_filter(strain, points, POLYORDER, deriv=0, delta=dt, mode="interp")
    rate_once = savgol_filter(strain, points, POLYORDER, deriv=1, delta=dt, mode="interp")
    # A second pass estimates the low-frequency creep-rate envelope. Without
    # it, the absolute minimum is a single noise excursion even at 40-80 ps.
    rate = uniform_filter1d(rate_once, size=points, mode="nearest")
    acceleration = savgol_filter(rate, points, POLYORDER, deriv=1, delta=dt, mode="interp")
    valid = np.zeros(len(time), dtype=bool)
    rate_margin = points - 1  # SG derivative followed by same-width averaging
    if len(time) - 2 * rate_margin >= 5:
        valid[rate_margin : len(time) - rate_margin] = True
    else:
        # A scale with no uncontaminated rate interior cannot vote for a type.
        fallback_margin = max(half, (len(time) - 5) // 2)
        valid[fallback_margin : len(time) - fallback_margin] = True
    acceleration_valid = np.zeros(len(time), dtype=bool)
    acceleration_margin = rate_margin + half  # one additional SG derivative
    if len(time) - 2 * acceleration_margin >= 5:
        acceleration_valid[acceleration_margin : len(time) - acceleration_margin] = True
    residual = strain - smooth
    bootstrap_block_points, bootstrap_block_span = residual_correlation_block(
        residual[valid], dt
    )
    epsilon_sigma = robust_sigma(residual[valid])
    rate_point_se = float(
        epsilon_sigma
        * np.sqrt(np.sum(savgol_coeffs(points, POLYORDER, deriv=1, delta=dt) ** 2))
    )
    statistical_rate_band = 1.96 * rate_point_se
    raw_rate = np.gradient(strain, time, edge_order=2)
    rate_noise = robust_sigma((raw_rate - rate)[valid])
    empirical_by_tol = {
        tol: near_minimum_interval(rate, valid, tol, statistical_rate_band)
        for tol in TOLERANCES
    }
    primary_empirical = empirical_by_tol[PRIMARY_TOLERANCE]
    model = fit_competing_models(
        time, strain, rate, valid, bootstrap_block_points, primary_empirical
    )

    rng = np.random.default_rng(seed)
    bootstrap = {
        tol: {
            "mcr": [],
            "tmcr": [],
            "start": [],
            "end": [],
            "width": [],
            "slope": [],
            "slope_minus_mcr": [],
            "accel": [],
        }
        for tol in TOLERANCES
    }
    for _ in range(n_boot):
        boot_strain = smooth + moving_block_residual(
            rng, residual, bootstrap_block_points
        )
        boot_rate_once = savgol_filter(boot_strain, points, POLYORDER, deriv=1, delta=dt, mode="interp")
        boot_rate = uniform_filter1d(boot_rate_once, size=points, mode="nearest")
        boot_accel = savgol_filter(boot_rate, points, POLYORDER, deriv=1, delta=dt, mode="interp")
        for tol in TOLERANCES:
            left_b, right_b, min_b, _ = near_minimum_interval(
                boot_rate, valid, tol, statistical_rate_band
            )
            use = slice(left_b, right_b + 1)
            accel_indices = np.flatnonzero(
                acceleration_valid
                & (np.arange(len(time)) >= left_b)
                & (np.arange(len(time)) <= right_b)
            )
            slope = float(np.polyfit(time[use], boot_strain[use], 1)[0]) if right_b - left_b >= 2 else float(boot_rate[min_b])
            bootstrap[tol]["mcr"].append(float(boot_rate[min_b]))
            bootstrap[tol]["tmcr"].append(float(time[min_b]))
            bootstrap[tol]["start"].append(float(time[left_b]))
            bootstrap[tol]["end"].append(float(time[right_b]))
            bootstrap[tol]["width"].append(float(time[right_b] - time[left_b]))
            bootstrap[tol]["slope"].append(slope)
            bootstrap[tol]["slope_minus_mcr"].append(slope - float(boot_rate[min_b]))
            bootstrap[tol]["accel"].append(
                float(np.median(boot_accel[accel_indices]))
                if len(accel_indices) >= 3
                else float("nan")
            )

    rows: list[dict] = []
    for tol in TOLERANCES:
        left, right, mindex, rate_threshold = empirical_by_tol[tol]
        use = slice(left, right + 1)
        width = float(time[right] - time[left])
        if right - left >= 2:
            # The platform is defined from a robust rate envelope, so test the
            # corresponding robust strain for curvature. Raw thermo scatter is
            # retained as a diagnostic and propagated by the block bootstrap.
            coeff = np.polyfit(time[use], smooth[use], 1)
            line = np.polyval(coeff, time[use])
            slope = float(coeff[0])
            line_residual = smooth[use] - line
            raw_line_residual = strain[use] - line
            local_excursion = float(
                np.quantile(smooth[use], 0.95) - np.quantile(smooth[use], 0.05)
            )
            fitted_change = abs(slope) * max(width, dt)
            scale = max(local_excursion, fitted_change, 10.0 * epsilon_sigma, 1.0e-12)
            linearity_deviation = float(np.percentile(np.abs(line_residual), 95) / scale)
            raw_linearity_deviation = float(np.percentile(np.abs(raw_line_residual), 95) / scale)
            line_r2 = float(1.0 - np.sum(line_residual**2) / max(np.sum((smooth[use] - np.mean(smooth[use])) ** 2), 1.0e-30))
        else:
            slope = float(rate[mindex])
            linearity_deviation = float("inf")
            raw_linearity_deviation = float("inf")
            line_r2 = float("nan")

        mcr_ci = percentile_ci(bootstrap[tol]["mcr"])
        tmcr_ci = percentile_ci(bootstrap[tol]["tmcr"])
        start_ci = percentile_ci(bootstrap[tol]["start"])
        end_ci = percentile_ci(bootstrap[tol]["end"])
        width_ci = percentile_ci(bootstrap[tol]["width"])
        slope_ci = percentile_ci(bootstrap[tol]["slope"])
        slope_minus_mcr_ci = percentile_ci(bootstrap[tol]["slope_minus_mcr"])
        accel_ci = percentile_ci(bootstrap[tol]["accel"])
        mcr = float(rate[mindex])
        central_scale = max(abs(mcr), float(np.median(np.abs(rate[valid]))), 1.0e-12)
        rate_relative_deviation = abs(slope - mcr) / central_scale
        rate_statistically_compatible = bool(
            slope_minus_mcr_ci[0] <= 0.0 <= slope_minus_mcr_ci[1]
            and rate_relative_deviation <= tol
        )
        acceleration_zero_compatible = bool(
            np.isfinite(accel_ci[0])
            and np.isfinite(accel_ci[1])
            and accel_ci[0] <= 0.0 <= accel_ci[1]
        )
        line_stable = bool(
            linearity_deviation <= tol and np.isfinite(line_r2) and line_r2 >= 0.95
        )
        duration_resolved = bool(width > actual_span and width_ci[0] > actual_span)
        finite_width_bootstrap = bool(width_ci[0] > 0.0)
        model_supports_hi = bool(model["delta_bic_HII_minus_HI"] > STRONG_BIC_DELTA)
        model_does_not_reject_hi = bool(model["delta_bic_HII_minus_HI"] > -STRONG_BIC_DELTA)
        model_score_valid = bool(
            model["model_score_block_count"] > 7
            and np.isfinite(model["HI_aicc"])
            and np.isfinite(model["HII_aicc"])
        )

        post = np.flatnonzero(
            valid & (time >= time[mindex] + 0.25 * actual_span)
        )
        acceleration_indices = np.flatnonzero(acceleration_valid)
        last = (
            np.flatnonzero(
                acceleration_valid
                & (time >= time[acceleration_indices[-1]] - 0.50 * actual_span)
            )
            if len(acceleration_indices)
            else np.array([], dtype=int)
        )
        final_rate = float(np.median(rate[last])) if len(last) else float("nan")
        late_acceleration = float(np.median(acceleration[last])) if len(last) else float("nan")
        # Require a statistically and practically resolved rise above MCR.
        # The old abs(MCR) term demanded a >100% increase and could call a
        # clearly accelerating curve censored solely because its MCR was high.
        rise_threshold = 2.0 * max(
            0.10 * abs(mcr), statistical_rate_band, 1.0e-12
        )
        tertiary_evidence = bool(
            len(post) >= max(5, points // 4)
            and len(last) >= max(5, points // 4)
            and np.isfinite(final_rate)
            and final_rate - mcr > rise_threshold
            and late_acceleration > 0.0
        )

        support_i = bool(
            tertiary_evidence
            and rate_statistically_compatible
            and acceleration_zero_compatible
            and line_stable
            and duration_resolved
            and finite_width_bootstrap
            and model_score_valid
            and model_does_not_reject_hi
        )
        support_ii = bool(
            tertiary_evidence
            and width_ci[1] <= actual_span
            and model_score_valid
            and model["delta_bic_HII_minus_HI"] <= -STRONG_BIC_DELTA
        )
        vote = "Type-I" if support_i else "Type-II" if support_ii else "ambiguous"
        width_probability = float(np.mean(np.asarray(bootstrap[tol]["width"]) > actual_span))
        bic_weight_hi = float(1.0 / (1.0 + math.exp(-np.clip(model["delta_bic_HII_minus_HI"] / 2.0, -40.0, 40.0))))

        row = {
            "condition": curve.condition,
            "temperature_K": curve.temperature_K,
            "stress_MPa": curve.stress_MPa,
            "smoothing_target_span_ns": target_span_ns,
            "smoothing_window_points": convolution_points,
            "sg_derivative_window_points": points,
            "rate_averaging_window_points": points,
            "sampling_interval_ns": dt,
            "smoothing_actual_span_ns": actual_span,
            "smoothing_actual_span_ps": 1000.0 * actual_span,
            "bootstrap_block_points": bootstrap_block_points,
            "bootstrap_block_span_ns": bootstrap_block_span,
            "bootstrap_replicates": n_boot,
            "random_seed": seed,
            "tolerance_fraction": tol,
            "analysis_end_ns": float(time[-1]),
            "endpoint_reason": curve.endpoint_reason,
            "qc_truncated": curve.qc_truncated,
            "mcr_per_ns": mcr,
            "mcr_ci95_low_per_ns": mcr_ci[0],
            "mcr_ci95_high_per_ns": mcr_ci[1],
            "t_mcr_ns": float(time[mindex]),
            "t_mcr_ci95_low_ns": tmcr_ci[0],
            "t_mcr_ci95_high_ns": tmcr_ci[1],
            "platform_start_ns": float(time[left]),
            "platform_start_ci95_low_ns": start_ci[0],
            "platform_start_ci95_high_ns": start_ci[1],
            "platform_end_ns": float(time[right]),
            "platform_end_ci95_low_ns": end_ci[0],
            "platform_end_ci95_high_ns": end_ci[1],
            "delta_t_II_ns": width,
            "delta_t_II_ci95_low_ns": width_ci[0],
            "delta_t_II_ci95_high_ns": width_ci[1],
            "delta_t_II_over_tc": width / max(tc_or_censor_reference_time(curve), 1.0e-12),
            "near_mcr_rate_threshold_per_ns": rate_threshold,
            "platform_linear_slope_per_ns": slope,
            "platform_slope_ci95_low_per_ns": slope_ci[0],
            "platform_slope_ci95_high_per_ns": slope_ci[1],
            "platform_slope_minus_mcr_ci95_low_per_ns": slope_minus_mcr_ci[0],
            "platform_slope_minus_mcr_ci95_high_per_ns": slope_minus_mcr_ci[1],
            "rate_relative_deviation": rate_relative_deviation,
            "linearity_p95_relative_deviation": linearity_deviation,
            "linearity_raw_p95_relative_deviation_diagnostic": raw_linearity_deviation,
            "linearity_normalization_strain": scale if right - left >= 2 else np.nan,
            "linearity_r2": line_r2,
            "linearity_signal": "robust smoothed strain; raw deviation is noise-inclusive diagnostic",
            "epsilon_residual_mad_sigma": epsilon_sigma,
            "raw_minus_smooth_rate_mad_sigma_per_ns": rate_noise,
            "sg_pointwise_rate_se_per_ns": rate_point_se,
            "statistical_rate_band_95_per_ns": statistical_rate_band,
            "epsilon_ddot_median_per_ns2": (
                float(np.median(acceleration[
                    np.flatnonzero(
                        acceleration_valid
                        & (np.arange(len(time)) >= left)
                        & (np.arange(len(time)) <= right)
                    )
                ]))
                if np.sum(
                    acceleration_valid
                    & (np.arange(len(time)) >= left)
                    & (np.arange(len(time)) <= right)
                ) >= 3
                else np.nan
            ),
            "epsilon_ddot_ci95_low_per_ns2": accel_ci[0],
            "epsilon_ddot_ci95_high_per_ns2": accel_ci[1],
            "criterion_rate_compatible": rate_statistically_compatible,
            "criterion_acceleration_zero_compatible": acceleration_zero_compatible,
            "criterion_linear_stable": line_stable,
            "criterion_duration_resolved": duration_resolved,
            "criterion_delta_t_ci_lower_positive": finite_width_bootstrap,
            "criterion_subresolution_low_rate_interval": bool(width_ci[1] <= actual_span),
            "criterion_model_gain": model_supports_hi,
            "model_score_valid": model_score_valid,
            "criterion_HII_strong_model_support": bool(
                model["delta_bic_HII_minus_HI"] <= -STRONG_BIC_DELTA
            ),
            "criterion_HI_not_strongly_rejected": model_does_not_reject_hi,
            "tertiary_acceleration_evidence": tertiary_evidence,
            "final_smoothed_rate_per_ns": final_rate,
            "tertiary_rate_rise_threshold_per_ns": rise_threshold,
            "late_acceleration_median_per_ns2": late_acceleration,
            "classification_vote": vote,
            "bootstrap_Pr_width_gt_correlation": width_probability,
            "bic_weight_HI": bic_weight_hi,
            "type_I_evidence_probability": width_probability * bic_weight_hi,
            "type_II_evidence_probability": (1.0 - width_probability) * (1.0 - bic_weight_hi),
            **model,
        }
        rows.append(row)

    ts = pd.DataFrame(
        {
            "condition": curve.condition,
            "temperature_K": curve.temperature_K,
            "stress_MPa": curve.stress_MPa,
            "time_ns": time,
            "creep_strain": strain,
            "smoothed_strain": smooth,
            "smoothed_rate_per_ns": rate,
            "smoothed_acceleration_per_ns2": acceleration,
            "smoothing_target_span_ns": target_span_ns,
            "smoothing_actual_span_ns": actual_span,
            "valid_derivative": valid,
        }
    )
    return rows, ts


def aggregate_classification(curve: Curve, sensitivity: pd.DataFrame) -> dict:
    scale_votes: dict[float, str] = {}
    for span, group in sensitivity.groupby("smoothing_target_span_ns"):
        counts = group["classification_vote"].value_counts()
        if int(counts.get("Type-I", 0)) >= 2:
            scale_votes[float(span)] = "Type-I"
        elif int(counts.get("Type-II", 0)) >= 2:
            scale_votes[float(span)] = "Type-II"
        else:
            scale_votes[float(span)] = "ambiguous"

    tertiary_scales = int(
        sum(
            bool(group["tertiary_acceleration_evidence"].sum() >= 2)
            for _, group in sensitivity.groupby("smoothing_target_span_ns")
        )
    )
    right_censored = (
        curve.endpoint_reason == "simulation_end_right_censored"
        or tertiary_scales < 2
    )
    type_i_setting_votes = int((sensitivity["classification_vote"] == "Type-I").sum())
    type_ii_setting_votes = int((sensitivity["classification_vote"] == "Type-II").sum())
    ambiguous_setting_votes = int((sensitivity["classification_vote"] == "ambiguous").sum())
    if right_censored:
        classification = "right-censored"
    elif list(scale_votes.values()).count("Type-I") >= 2 and type_i_setting_votes >= 5:
        classification = "Type-I"
    elif list(scale_votes.values()).count("Type-II") >= 2 and type_ii_setting_votes >= 5:
        classification = "Type-II"
    else:
        classification = "transitional/ambiguous"

    primary = sensitivity[
        np.isclose(sensitivity["smoothing_target_span_ns"], PRIMARY_SPAN_NS)
        & np.isclose(sensitivity["tolerance_fraction"], PRIMARY_TOLERANCE)
    ].iloc[0]
    p_i = float(sensitivity["type_I_evidence_probability"].mean())
    p_ii = float(sensitivity["type_II_evidence_probability"].mean())
    if classification == "Type-I":
        scale_fraction = list(scale_votes.values()).count("Type-I") / 3.0
        setting_fraction = type_i_setting_votes / len(sensitivity)
        algorithmic_component = p_i
    elif classification == "Type-II":
        scale_fraction = list(scale_votes.values()).count("Type-II") / 3.0
        setting_fraction = type_ii_setting_votes / len(sensitivity)
        algorithmic_component = p_ii
    elif classification == "transitional/ambiguous":
        scale_fraction = list(scale_votes.values()).count("ambiguous") / 3.0
        setting_fraction = ambiguous_setting_votes / len(sensitivity)
        algorithmic_component = 1.0 - max(p_i, p_ii)
    else:
        scale_fraction = 1.0 - tertiary_scales / 3.0
        setting_fraction = 1.0 - float(sensitivity["tertiary_acceleration_evidence"].mean())
        algorithmic_component = 1.0 if curve.endpoint_reason == "simulation_end_right_censored" else scale_fraction
    evidence_score = float(np.mean([scale_fraction, setting_fraction, algorithmic_component]))
    strength = "strong" if evidence_score >= 0.75 else "moderate" if evidence_score >= 0.50 else "weak"

    tc_reference = tc_or_censor_reference_time(curve)
    candidate_width = float(primary["delta_t_II_ns"])
    if classification == "Type-II":
        platform_start = float(primary["t_mcr_ns"])
        platform_end = platform_start
        platform_start_low = float(primary["t_mcr_ci95_low_ns"])
        platform_start_high = float(primary["t_mcr_ci95_high_ns"])
        platform_end_low = platform_start_low
        platform_end_high = platform_start_high
        platform_width = 0.0
        platform_width_low = 0.0
        platform_width_high = float(primary["smoothing_actual_span_ns"])
        width_interpretation = "HII boundary estimate; upper bound is smoothing resolution"
    else:
        platform_start = float(primary["platform_start_ns"])
        platform_end = float(primary["platform_end_ns"])
        platform_start_low = float(primary["platform_start_ci95_low_ns"])
        platform_start_high = float(primary["platform_start_ci95_high_ns"])
        platform_end_low = float(primary["platform_end_ci95_low_ns"])
        platform_end_high = float(primary["platform_end_ci95_high_ns"])
        platform_width = candidate_width
        platform_width_low = float(primary["delta_t_II_ci95_low_ns"])
        platform_width_high = float(primary["delta_t_II_ci95_high_ns"])
        width_interpretation = (
            "confirmed finite low-rate platform"
            if classification == "Type-I"
            else "near-MCR candidate width; not a confirmed stage duration"
        )
    effective_endpoint_reason = (
        "physical_QC_censored_before_input_endpoint"
        if curve.qc_truncated
        else curve.endpoint_reason
    )

    return {
        "condition": curve.condition,
        "temperature_K": curve.temperature_K,
        "stress_MPa": curve.stress_MPa,
        "classification": classification,
        "classification_probability_or_support": evidence_score,
        "classification_evidence_strength": strength,
        "estimated_type_I_probability": p_i,
        "estimated_type_II_probability": p_ii,
        "classification_scale_vote_fraction": scale_fraction,
        "classification_setting_vote_fraction": setting_fraction,
        "classification_algorithmic_component": algorithmic_component,
        "scale_vote_40ps": scale_votes.get(0.040, ""),
        "scale_vote_60ps": scale_votes.get(0.060, ""),
        "scale_vote_80ps": scale_votes.get(0.080, ""),
        "type_I_vote_count": type_i_setting_votes,
        "type_II_vote_count": type_ii_setting_votes,
        "ambiguous_vote_count": ambiguous_setting_votes,
        "tertiary_supported_scale_count": tertiary_scales,
        "mcr_per_ns": float(primary["mcr_per_ns"]),
        "mcr_ci95_low_per_ns": float(primary["mcr_ci95_low_per_ns"]),
        "mcr_ci95_high_per_ns": float(primary["mcr_ci95_high_per_ns"]),
        "mcr_across_scale_min_per_ns": float(sensitivity[np.isclose(sensitivity["tolerance_fraction"], PRIMARY_TOLERANCE)]["mcr_per_ns"].min()),
        "mcr_across_scale_max_per_ns": float(sensitivity[np.isclose(sensitivity["tolerance_fraction"], PRIMARY_TOLERANCE)]["mcr_per_ns"].max()),
        "t_mcr_ns": float(primary["t_mcr_ns"]),
        "t_mcr_ci95_low_ns": float(primary["t_mcr_ci95_low_ns"]),
        "t_mcr_ci95_high_ns": float(primary["t_mcr_ci95_high_ns"]),
        "platform_start_ns": platform_start,
        "platform_start_ci95_low_ns": platform_start_low,
        "platform_start_ci95_high_ns": platform_start_high,
        "platform_end_ns": platform_end,
        "platform_end_ci95_low_ns": platform_end_low,
        "platform_end_ci95_high_ns": platform_end_high,
        "delta_t_II_ns": platform_width,
        "delta_t_II_ci95_low_ns": platform_width_low,
        "delta_t_II_ci95_high_ns": platform_width_high,
        "delta_t_II_over_tc": platform_width / max(tc_reference, 1.0e-12),
        "delta_t_II_interpretation": width_interpretation,
        "platform_confirmed": classification == "Type-I",
        "near_mcr_candidate_start_ns": float(primary["platform_start_ns"]),
        "near_mcr_candidate_end_ns": float(primary["platform_end_ns"]),
        "near_mcr_candidate_width_ns": candidate_width,
        "near_mcr_candidate_width_ci95_low_ns": float(primary["delta_t_II_ci95_low_ns"]),
        "near_mcr_candidate_width_ci95_high_ns": float(primary["delta_t_II_ci95_high_ns"]),
        "mechanical_analysis_end_ns": float(curve.time_ns[-1]),
        "analysis_end_or_tc_ns": float(curve.time_ns[-1]),
        "effective_censor_time_ns": float(curve.time_ns[-1]),
        "tc_or_censor_time_ns": tc_reference,
        "endpoint_reason": effective_endpoint_reason,
        "input_endpoint_reason": curve.endpoint_reason,
        "accepted_endpoint_time_ns": curve.accepted_endpoint_time_ns,
        "load_completion_time_ns": curve.load_completion_time_ns,
        "load_completion_strain": curve.load_completion_strain,
        "smoothing_primary_actual_span_ns": float(primary["smoothing_actual_span_ns"]),
        "smoothing_scales_actual_ps": ";".join(f"{1000.0*x:.6g}" for x in sorted(sensitivity.groupby("smoothing_target_span_ns")["smoothing_actual_span_ns"].first())),
        "primary_tolerance_fraction": PRIMARY_TOLERANCE,
        "HI_bic": float(primary["HI_bic"]),
        "HII_bic": float(primary["HII_bic"]),
        "delta_bic_HII_minus_HI": float(primary["delta_bic_HII_minus_HI"]),
        "model_score_block_count": int(primary["model_score_block_count"]),
        "model_score_valid": bool(primary["model_score_block_count"] > 7),
        "HI_aicc": float(primary["HI_aicc"]) if np.isfinite(primary["HI_aicc"]) else np.nan,
        "HII_aicc": float(primary["HII_aicc"]) if np.isfinite(primary["HII_aicc"]) else np.nan,
        "bootstrap_replicates": int(primary["bootstrap_replicates"]),
        "bootstrap_block_span_ns": float(primary["bootstrap_block_span_ns"]),
        "source_file": str(curve.source.resolve()),
        "boundary_source": curve.boundary_source,
        "qc_truncated": curve.qc_truncated,
        "qc_truncation_reason": curve.qc_truncation_reason,
        "qc_truncation_trigger_time_ns": curve.qc_truncation_trigger_time_ns,
        "qc_truncation_trigger_time_ns": curve.qc_truncation_trigger_time_ns,
        "probability_note": "equal-weight algorithmic evidence score from scale consistency, setting consistency, and class-specific BIC/bootstrap or censoring component; not a material-population probability",
    }


def steady_state_table(classification: pd.DataFrame) -> pd.DataFrame:
    """Steady-state creep rates plotted in Fig. 3.

    The rate is the median local slope of the creep-strain curve over its
    approximately linear, low-rate segment (``mcr_per_ns``). The local slope is
    the smoothed derivative from ``analyze_scale``; the segment is selected by
    ``near_minimum_interval``.
    """

    columns = {
        "condition": "condition",
        "temperature_K": "temperature_K",
        "stress_MPa": "stress_MPa",
        "load_completion_time_ns": "load_completion_time_ns",
        "load_completion_strain": "load_completion_strain",
        "mcr_per_ns": "steady_state_creep_rate_per_ns",
        "near_mcr_candidate_start_ns": "low_rate_interval_start_ns",
        "near_mcr_candidate_end_ns": "low_rate_interval_end_ns",
    }
    return classification[list(columns)].rename(columns=columns)


def check_inputs() -> tuple[pd.DataFrame, list[dict]]:
    conditions = pd.read_csv(CONDITIONS_FILE)
    required = {
        "temperature_K",
        "stress_MPa",
        "selected_source",
        "endpoint_reason",
        "accepted_endpoint_time_ns",
    }
    missing = required - set(conditions.columns)
    if missing:
        raise ValueError(f"Condition table missing columns: {sorted(missing)}")
    audit = []
    for row in conditions.itertuples(index=False):
        source = WORKSPACE / Path(str(row.selected_source))
        if not source.is_file():
            raise FileNotFoundError(source)
        head = read_raw_thermo(source).head(3)
        audit.append({"path": str(source.resolve()), "exists": True, "sample_rows": len(head), "size_bytes": source.stat().st_size})
    return conditions, audit


def run(n_boot: int, seed: int) -> None:
    conditions, _ = check_inputs()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_sensitivity: list[pd.DataFrame] = []
    all_curves: list[pd.DataFrame] = []
    classifications: list[dict] = []

    for index, row in conditions.iterrows():
        curve = load_curve(row)
        condition_rows: list[dict] = []
        primary_timeseries = None
        for scale_index, target_span in enumerate(SMOOTHING_TARGET_SPANS_NS):
            rows, timeseries = analyze_scale(curve, target_span, n_boot, seed + index * 1000 + scale_index * 100)
            condition_rows.extend(rows)
            if np.isclose(target_span, PRIMARY_SPAN_NS):
                primary_timeseries = timeseries
        sensitivity = pd.DataFrame(condition_rows)
        all_sensitivity.append(sensitivity)
        assert primary_timeseries is not None
        all_curves.append(primary_timeseries)
        classifications.append(aggregate_classification(curve, sensitivity))
        print(f"{curve.condition}: {classifications[-1]['classification']}")

    classification_frame = pd.DataFrame(classifications).sort_values(["temperature_K", "stress_MPa"])
    sensitivity_frame = pd.concat(all_sensitivity, ignore_index=True).sort_values(
        ["temperature_K", "stress_MPa", "smoothing_target_span_ns", "tolerance_fraction"]
    )
    timeseries_frame = pd.concat(all_curves, ignore_index=True).sort_values(
        ["temperature_K", "stress_MPa", "time_ns"]
    )
    classification_frame.to_csv(DATA_DIR / "curve_classification.csv", index=False, float_format="%.10g")
    sensitivity_frame.to_csv(DATA_DIR / "classification_sensitivity.csv", index=False, float_format="%.10g")
    timeseries_frame.to_csv(DATA_DIR / "curve_timeseries.csv", index=False, float_format="%.10g")
    steady_state_table(classification_frame).to_csv(
        DATA_DIR / "steady_state_creep_rates.csv", index=False, float_format="%.10g"
    )

    metadata = {
        "analysis": "mechanics-only Type-I/Type-II classification",
        "conditions_file": str(CONDITIONS_FILE.resolve()),
        "conditions_sha256": sha256_file(CONDITIONS_FILE),
        "raw_thermo_count": int(len(conditions)),
        "load_fraction": LOAD_FRACTION,
        "stress_smoothing_span_ns": STRESS_SMOOTHING_SPAN_NS,
        "analysis_grid_ns": ANALYSIS_GRID_NS,
        "analysis_grid_note": "raw 0.1 ps thermo used for load zero and endpoint interpolation; derivatives evaluated on a 0.5 ps uniform interpolation grid",
        "smoothing_target_spans_ns": SMOOTHING_TARGET_SPANS_NS,
        "tolerances": TOLERANCES,
        "polyorder": POLYORDER,
        "bootstrap_replicates": n_boot,
        "random_seed": seed,
        "bootstrap": "moving-block residual bootstrap; block is the residual first-nonpositive ACF lag bounded to 5-20 ps",
        "plateau_resolution_rule": "finite platform requires bootstrap lower width bound greater than the full 40/60/80 ps rate-filter support",
        "steady_state_rate_rule": "median local slope of the creep-strain curve over the approximately linear low-rate segment (60 ps filter, 5% tolerance)",
        "linearity_rule": "p95 deviation of robust smoothed strain from a line, normalized by local excursion/fitted change/noise floor, with R2 >= 0.95",
        "tertiary_rule": "fully interior derivative samples only; late rate must exceed MCR by two times max(10% MCR, 95% rate noise band) and late acceleration must be positive",
        "model_HI": "continuous integrated rate with finite constant-rate interval",
        "model_HII": "same nested model with zero-width minimum-rate interval",
        "model_fit_and_score": "same non-overlapping residual-correlation block means; HI initialized at exact nested HII boundary plus finite-width starts",
        "type_II_confirmation_rule": "sub-resolution empirical low-rate interval plus strong BIC support for zero-width HII; sub-resolution alone remains ambiguous",
        "effective_endpoint_rule": "accepted tc or simulation end, shortened to the last valid point when sustained physical-QC censoring occurs",
        "strong_bic_delta": STRONG_BIC_DELTA,
        "forbidden_classification_inputs": ["void metrics", "chain metrics", "t12", "t23", "machine-learning labels"],
        "output_hashes": {
            name: sha256_file(DATA_DIR / name)
            for name in (
                "curve_classification.csv",
                "classification_sensitivity.csv",
                "curve_timeseries.csv",
                "steady_state_creep_rates.csv",
            )
        },
    }
    (DATA_DIR / "classification_run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="validate mechanics-only inputs without writing outputs")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    conditions, audit = check_inputs()
    if args.check_only:
        print(json.dumps({"status": "ok", "conditions": len(conditions), "inputs": audit, "writes": 0}, ensure_ascii=False, indent=2))
        return
    if args.bootstrap < 100:
        raise ValueError("At least 100 bootstrap replicates are required")
    run(args.bootstrap, args.seed)


if __name__ == "__main__":
    main()
