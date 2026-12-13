from __future__ import annotations

import csv
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import psutil
from scipy.stats import spearmanr
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import (
    DEFAULT_CONFIG,
    OUTPUT_ROOT,
    PARAMETER_CSV,
    PROJECT_ROOT,
    load_config,
    write_default_config,
)
from .forcefield import parse_lj_self_sigmas, radius_table, validate_atom_types, write_radius_mapping
from .lammps import (
    build_trajectory_index,
    read_frame,
    select_critical_frame_indices,
    select_full_frame_indices,
)
from .manifest import ConditionInput, build_manifest, write_input_hashes
from .tracking import PeriodicVoidTracker, TrackState, attach_event_context
from .voxel import analyze_slices, detect_voids, refilter_detection


def ensure_manifest() -> list[ConditionInput]:
    write_default_config(OUTPUT_ROOT, overwrite=False)
    return build_manifest(PROJECT_ROOT, PARAMETER_CSV, OUTPUT_ROOT)


def load_manifest() -> list[ConditionInput]:
    path = OUTPUT_ROOT / "manifest.json"
    if not path.exists():
        return ensure_manifest()
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [ConditionInput(**row) for row in rows]


def _index_for(item: ConditionInput) -> dict:
    return build_trajectory_index(
        Path(item.trajectory), OUTPUT_ROOT / "work" / item.condition / "trajectory_index.json"
    )


def prepare_atom_type_mapping(manifest: list[ConditionInput] | None = None) -> list[dict]:
    manifest = manifest or load_manifest()
    config = load_config(OUTPUT_ROOT / "analysis_config.json")
    ratio = float(config["radius_definition"]["exclusion_radius_ratio"])
    conditions: list[dict] = []
    for item in manifest:
        if item.status != "ready":
            continue
        index = _index_for(item)
        frame = read_frame(Path(item.trajectory), index, 0)
        mapping = parse_lj_self_sigmas(Path(item.force_field))
        missing = validate_atom_types(frame.types, mapping)
        if missing:
            raise ValueError(f"{item.condition}: unmapped atom types {missing}")
        conditions.append(
            {
                "condition": item.condition,
                "force_field_path": item.force_field,
                "observed_atom_types": sorted(map(int, np.unique(frame.types))),
            }
        )
        del frame
        print(f"radius-map {item.condition}: all atom types mapped", flush=True)
    return write_radius_mapping(
        conditions,
        radius_scale=ratio / 0.5,
        probe_radius_A=float(config["probe_radius_A"]),
    )


def smoke_test(condition: str | None = None, frame_index: int = 0) -> dict:
    manifest = load_manifest()
    ready = [item for item in manifest if item.status == "ready"]
    item = next((x for x in ready if x.condition == condition), ready[0])
    config = load_config(OUTPUT_ROOT / "analysis_config.json")
    index = _index_for(item)
    process = psutil.Process()
    started = time.perf_counter()
    frame = read_frame(Path(item.trajectory), index, frame_index)
    mapping = parse_lj_self_sigmas(Path(item.force_field))
    missing = validate_atom_types(frame.types, mapping)
    if missing:
        raise ValueError(f"Unmapped atom types: {missing}")
    radii = radius_table(mapping, float(config["radius_definition"]["exclusion_radius_ratio"]) / 0.5)
    detection = detect_voids(
        frame.positions,
        frame.types,
        frame.bounds,
        radii,
        float(config["voxel_size_A"]),
        float(config["probe_radius_A"]),
        float(config["minimum_void_volume_A3"]),
    )
    slices, summary = analyze_slices(detection.labels, detection.grid, int(config["slice_count"]))
    result = {
        "condition": item.condition,
        "frame_index": frame_index,
        "timestep": frame.timestep,
        "time_ns": frame.timestep * float(item.timestep_fs or 1.0) / 1.0e6,
        "atom_count": frame.atom_count,
        "observed_atom_types": sorted(map(int, np.unique(frame.types))),
        "unmapped_atom_types": missing,
        **detection.statistics_3d,
        **summary,
        **detection.timings,
        "total_seconds": time.perf_counter() - started,
        "rss_bytes": process.memory_info().rss,
        "omega_range_valid": 0.0 <= summary["omega"] < 1.0,
    }
    smoke_dir = OUTPUT_ROOT / "smoke_test"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    (smoke_dir / "smoke_test_result.json").write_text(
        json.dumps(result, indent=2, allow_nan=True) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        smoke_dir / "void_projection.npz",
        xy_void_fraction=np.mean(detection.labels > 0, axis=2).astype(np.float32),
        bounds=frame.bounds,
    )
    return result


def _critical_frame_labels(item: ConditionInput, index: dict) -> dict[int, str]:
    timestep_fs = float(item.timestep_fs or 1.0)
    steps = np.asarray([row["timestep"] for row in index["frames"]], dtype=np.int64)
    times = steps * timestep_fs / 1.0e6
    targets = {
        "initial": 0.0,
        "t12": item.t12_ns,
        "t23": item.t23_ns,
        "0.95tc": 0.95 * item.tc_ns,
        "tc": item.tc_ns,
    }
    labels: dict[int, list[str]] = {}
    for name, target in targets.items():
        frame_index = int(np.argmin(np.abs(times - target)))
        labels.setdefault(frame_index, []).append(name)
    return {key: ";".join(value) for key, value in labels.items()}


def _sensitivity_record(
    item: ConditionInput,
    frame,
    target_label: str,
    setting_id: str,
    varied_parameter: str,
    voxel_size: float,
    probe: float,
    threshold: float,
    slice_count: int,
    detection,
) -> dict:
    _, slice_summary = analyze_slices(detection.labels, detection.grid, slice_count)
    return {
        "condition": item.condition,
        "T_K": item.T_K,
        "sigma_MPa": item.sigma_MPa,
        "frame_index": frame.frame_index,
        "timestep": frame.timestep,
        "time_ns": frame.timestep * float(item.timestep_fs or 1.0) / 1.0e6,
        "critical_target": target_label,
        "setting_id": setting_id,
        "varied_parameter": varied_parameter,
        "voxel_size_A": voxel_size,
        "probe_radius_A": probe,
        "minimum_void_volume_A3": threshold,
        "slice_count": slice_count,
        "N_A_per_A2": slice_summary["N_A_per_A2"],
        "r_v_A": slice_summary["r_v_A"],
        "omega": slice_summary["omega"],
        "omega_identity_abs_error": slice_summary["identity_abs_error"],
        "phi_v": detection.statistics_3d["phi_v"],
        "void_count_3d": detection.statistics_3d["void_count"],
        "largest_void_equivalent_radius_A": detection.statistics_3d["max_void_equivalent_radius_A"],
        "pbc_crossing_void_count": detection.statistics_3d["pbc_crossing_void_count"],
        "nx": detection.statistics_3d["nx"],
        "ny": detection.statistics_3d["ny"],
        "nz": detection.statistics_3d["nz"],
        "detection_seconds": detection.timings["void_detection_seconds"],
    }


def run_sensitivity(manifest: list[ConditionInput] | None = None) -> Path:
    manifest = manifest or load_manifest()
    config = load_config(OUTPUT_ROOT / "analysis_config.json")
    sensitivity = config["sensitivity"]
    base_voxel = float(config["voxel_size_A"])
    base_probe = float(config["probe_radius_A"])
    base_threshold = float(config["minimum_void_volume_A3"])
    base_slices = int(config["slice_count"])
    voxel_values = sorted(map(float, sensitivity["voxel_size_A"]))
    probe_values = sorted(map(float, sensitivity["probe_radius_A"]))
    threshold_values = sorted(map(float, sensitivity["minimum_void_volume_A3"]))
    slice_values = sorted(map(int, sensitivity["slice_count"]))
    ratio_scale = float(config["radius_definition"]["exclusion_radius_ratio"]) / 0.5
    parts_dir = OUTPUT_ROOT / "work" / "sensitivity_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    for item in manifest:
        if item.status != "ready":
            continue
        part_path = parts_dir / f"{item.condition}.csv"
        if part_path.exists():
            with part_path.open(newline="", encoding="utf-8-sig") as existing_handle:
                existing_rows = list(csv.DictReader(existing_handle))
            # Older interrupted runs included a post-tc endpoint. That can be an
            # enormous, already-failed box and is outside the declared critical
            # sensitivity scope, so such parts are deliberately regenerated.
            if existing_rows and not any("endpoint" in row.get("critical_target", "") for row in existing_rows):
                print(f"sensitivity {item.condition}: resume skip completed part", flush=True)
                continue
            print(f"sensitivity {item.condition}: regenerate obsolete endpoint-containing part", flush=True)
        index = _index_for(item)
        frame_labels = _critical_frame_labels(item, index)
        mapping = parse_lj_self_sigmas(Path(item.force_field))
        radii = radius_table(mapping, ratio_scale)
        rows: list[dict] = []
        for frame_index, target_label in sorted(frame_labels.items()):
            frame = read_frame(Path(item.trajectory), index, frame_index)
            missing = validate_atom_types(frame.types, mapping)
            if missing:
                raise ValueError(f"{item.condition}: unmapped atom types {missing}")
            # The smallest threshold preserves every component needed by stricter refilters.
            source = detect_voids(
                frame.positions, frame.types, frame.bounds, radii,
                base_voxel, base_probe, threshold_values[0],
            )
            baseline = refilter_detection(source, base_threshold)
            rows.append(_sensitivity_record(
                item, frame, target_label, "baseline", "baseline",
                base_voxel, base_probe, base_threshold, base_slices, baseline,
            ))
            rows.append(_sensitivity_record(
                item, frame, target_label, "threshold_low", "minimum_void_volume_A3",
                base_voxel, base_probe, threshold_values[0], base_slices, source,
            ))
            high_threshold = refilter_detection(source, threshold_values[-1])
            rows.append(_sensitivity_record(
                item, frame, target_label, "threshold_high", "minimum_void_volume_A3",
                base_voxel, base_probe, threshold_values[-1], base_slices, high_threshold,
            ))
            rows.append(_sensitivity_record(
                item, frame, target_label, "slices_low", "slice_count",
                base_voxel, base_probe, base_threshold, slice_values[0], baseline,
            ))
            rows.append(_sensitivity_record(
                item, frame, target_label, "slices_high", "slice_count",
                base_voxel, base_probe, base_threshold, slice_values[-1], baseline,
            ))
            for setting_id, value in (("voxel_low", voxel_values[0]), ("voxel_high", voxel_values[-1])):
                alternate = detect_voids(
                    frame.positions, frame.types, frame.bounds, radii,
                    value, base_probe, base_threshold,
                )
                rows.append(_sensitivity_record(
                    item, frame, target_label, setting_id, "voxel_size_A",
                    value, base_probe, base_threshold, base_slices, alternate,
                ))
                del alternate
            for setting_id, value in (("probe_low", probe_values[0]), ("probe_high", probe_values[-1])):
                alternate = detect_voids(
                    frame.positions, frame.types, frame.bounds, radii,
                    base_voxel, value, base_threshold,
                )
                rows.append(_sensitivity_record(
                    item, frame, target_label, setting_id, "probe_radius_A",
                    base_voxel, value, base_threshold, base_slices, alternate,
                ))
                del alternate
            del source, baseline, high_threshold, frame
            print(f"sensitivity {item.condition} frame={frame_index} target={target_label}", flush=True)
        with part_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    output = OUTPUT_ROOT / "parameter_sensitivity.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as destination:
        writer = None
        for item in manifest:
            part_path = parts_dir / f"{item.condition}.csv"
            if not part_path.exists():
                continue
            with part_path.open(newline="", encoding="utf-8-sig") as source:
                reader = csv.DictReader(source)
                if writer is None:
                    writer = csv.DictWriter(destination, fieldnames=reader.fieldnames)
                    writer.writeheader()
                writer.writerows(reader)
    return output


def freeze_parameters(sensitivity_path: Path | None = None) -> dict:
    sensitivity_path = sensitivity_path or OUTPUT_ROOT / "parameter_sensitivity.csv"
    with sensitivity_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    config = load_config(OUTPUT_ROOT / "analysis_config.json")
    baseline = {(r["condition"], r["frame_index"]): r for r in rows if r["setting_id"] == "baseline"}
    diagnostics: dict[str, dict] = {}
    metrics = ("omega", "phi_v", "N_A_per_A2", "r_v_A", "largest_void_equivalent_radius_A")
    for parameter in ("voxel_size_A", "probe_radius_A", "minimum_void_volume_A3", "slice_count"):
        alternatives = [r for r in rows if r["varied_parameter"] == parameter]
        by_setting: dict[str, list[dict]] = {}
        for row in alternatives:
            by_setting.setdefault(row["setting_id"], []).append(row)
        parameter_result: dict[str, dict] = {}
        for metric in metrics:
            relative_changes: list[float] = []
            correlations: list[float] = []
            for setting_id, setting_rows in by_setting.items():
                paired = [(baseline.get((r["condition"], r["frame_index"])), r) for r in setting_rows]
                paired = [(b, a) for b, a in paired if b is not None]
                bvalues = np.asarray([float(b[metric]) for b, _ in paired])
                avalues = np.asarray([float(a[metric]) for _, a in paired])
                scale = np.maximum(np.abs(bvalues), 1.0e-12)
                relative_changes.extend(np.abs(avalues - bvalues) / scale)
                if len(paired) >= 3:
                    correlation = spearmanr(bvalues, avalues).statistic
                    if np.isfinite(correlation):
                        correlations.append(float(correlation))
            values = np.asarray(relative_changes, dtype=np.float64)
            parameter_result[metric] = {
                "median_absolute_relative_change": float(np.median(values)) if values.size else math.nan,
                "p95_absolute_relative_change": float(np.quantile(values, 0.95)) if values.size else math.nan,
                "maximum_absolute_relative_change": float(np.max(values)) if values.size else math.nan,
                "minimum_spearman_rank_correlation": min(correlations) if correlations else math.nan,
            }
        diagnostics[parameter] = parameter_result

    omega_stable = all(
        diagnostics[p]["omega"]["p95_absolute_relative_change"] <= 0.50
        and diagnostics[p]["omega"]["minimum_spearman_rank_correlation"] >= 0.80
        for p in diagnostics
    )
    frozen = {
        "schema_version": 1,
        "frozen": True,
        "selection_scope": "all 21 development conditions; critical frames across all temperatures and stresses",
        "selection_rule": "a-priori central member of each symmetric sensitivity range; no constitutive-fit error used",
        "voxel_size_A": float(config["voxel_size_A"]),
        "probe_radius_A": float(config["probe_radius_A"]),
        "minimum_void_volume_A3": float(config["minimum_void_volume_A3"]),
        "slice_count": int(config["slice_count"]),
        "exclusion_radius_ratio": float(config["radius_definition"]["exclusion_radius_ratio"]),
        "connectivity_3d": int(config["connectivity_3d"]),
        "connectivity_2d": int(config["connectivity_2d"]),
        "formal_frame_stride": int(config["frame_stride"]),
        "formal_time_window": "start_through_frame_nearest_tc",
        "parameter_stability_pass": omega_stable,
        "evidence_assessment": "stable" if omega_stable else "insufficient_parameter_stability",
        "sensitivity_diagnostics": diagnostics,
        "constitutive_fit_used_for_selection": False,
        "temperature_multiplier_model_used": False,
    }
    path = OUTPUT_ROOT / "frozen_void_detection_config.json"
    path.write_text(json.dumps(frozen, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    return frozen


def _json_bytes(value) -> np.ndarray:
    return np.frombuffer(json.dumps(value, separators=(",", ":"), allow_nan=True).encode("utf-8"), dtype=np.uint8)


def _decode_json(array: np.ndarray):
    return json.loads(array.tobytes().decode("utf-8"))


def save_frame_artifact(path: Path, metadata: dict, objects: list[dict], slices: list[dict], events: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        temporary,
        metadata=_json_bytes(metadata),
        objects=_json_bytes(objects),
        slices=_json_bytes(slices),
        events=_json_bytes(events),
    )
    temporary.replace(path)


def load_frame_artifact(path: Path) -> tuple[dict, list[dict], list[dict], list[dict]]:
    with np.load(path, allow_pickle=False) as data:
        return tuple(_decode_json(data[key]) for key in ("metadata", "objects", "slices", "events"))


def _config_digest(frozen: dict) -> str:
    payload = json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def process_condition(item: ConditionInput, frozen: dict) -> dict:
    condition_dir = OUTPUT_ROOT / "work" / item.condition
    frames_dir = condition_dir / "formal_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    status_path = condition_dir / "formal_status.json"
    digest = _config_digest(frozen)
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("status") == "completed" and status.get("frozen_config_sha256") == digest:
            print(f"formal {item.condition}: resume skip completed", flush=True)
            return status

    index = _index_for(item)
    selected = select_full_frame_indices(
        index,
        int(frozen["formal_frame_stride"]),
        float(item.timestep_fs or 1.0),
        item.t12_ns,
        item.t23_ns,
        item.tc_ns,
    )
    available_times = np.asarray(
        [row["timestep"] for row in index["frames"]], dtype=np.float64
    ) * float(item.timestep_fs or 1.0) / 1.0e6
    at_or_after_tc = np.flatnonzero(available_times >= item.tc_ns)
    first_at_or_after_tc = int(at_or_after_tc[0]) if at_or_after_tc.size else index["frame_count"] - 1
    selected = [frame_index for frame_index in selected if frame_index <= first_at_or_after_tc]
    terminal_frame = selected[-1]
    mapping = parse_lj_self_sigmas(Path(item.force_field))
    radii = radius_table(mapping, float(frozen["exclusion_radius_ratio"]) / 0.5)
    checkpoint = condition_dir / "tracking_checkpoint.npz"
    state = TrackState.load(checkpoint) if checkpoint.exists() else TrackState()
    tracker_config = load_config(OUTPUT_ROOT / "analysis_config.json")["tracking"]
    tracker = PeriodicVoidTracker(tracker_config, state)
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    processed_now = 0
    max_omega_path = condition_dir / "representative_projection.json"
    max_omega = -1.0
    if max_omega_path.exists():
        max_omega = float(json.loads(max_omega_path.read_text())["omega"])
    run_started = time.perf_counter()

    for frame_index in selected:
        if frame_index <= tracker.state.previous_frame_index:
            continue
        frame_started = time.perf_counter()
        parse_started = time.perf_counter()
        frame = read_frame(Path(item.trajectory), index, frame_index)
        parse_seconds = time.perf_counter() - parse_started
        missing = validate_atom_types(frame.types, mapping)
        if missing:
            raise ValueError(f"{item.condition}: unmapped atom types {missing}")
        time_ns = frame.timestep * float(item.timestep_fs or 1.0) / 1.0e6
        detection = detect_voids(
            frame.positions,
            frame.types,
            frame.bounds,
            radii,
            float(frozen["voxel_size_A"]),
            float(frozen["probe_radius_A"]),
            float(frozen["minimum_void_volume_A3"]),
        )
        slice_rows, slice_summary = analyze_slices(
            detection.labels, detection.grid, int(frozen["slice_count"])
        )
        events = tracker.update(
            detection.objects,
            detection.labels,
            detection.grid.box_lengths,
            frame_index,
            time_ns,
        )
        context = {
            "condition": item.condition,
            "T_K": item.T_K,
            "sigma_MPa": item.sigma_MPa,
            "frame_index": frame_index,
            "timestep": frame.timestep,
            "time_ns": time_ns,
        }
        objects = [{**context, **obj} for obj in detection.objects]
        slices = [{**context, "record_type": "slice", **row} for row in slice_rows]
        slices.append({**context, "record_type": "summary", **slice_summary})
        events = attach_event_context(events, item.condition, frame_index, time_ns)
        peak_rss = max(peak_rss, process.memory_info().rss)
        total_seconds = time.perf_counter() - frame_started
        metadata = {
            **context,
            "atom_count": frame.atom_count,
            "lx_A": float(detection.grid.box_lengths[0]),
            "ly_A": float(detection.grid.box_lengths[1]),
            "lz_A": float(detection.grid.box_lengths[2]),
            "parse_seconds": parse_seconds,
            **detection.timings,
            "slice_seconds_included_in_total": True,
            "frame_processing_seconds": total_seconds,
            "rss_bytes": process.memory_info().rss,
            "peak_rss_bytes": peak_rss,
            **detection.statistics_3d,
            **slice_summary,
        }
        artifact = frames_dir / f"frame_{frame_index:06d}.npz"
        save_frame_artifact(artifact, metadata, objects, slices, events)
        tracker.state.save(checkpoint)
        if slice_summary["omega"] > max_omega:
            projection = np.mean(detection.labels > 0, axis=2).astype(np.float32)
            projection_path = condition_dir / "representative_projection.npz"
            temporary = condition_dir / "representative_projection.tmp.npz"
            np.savez_compressed(
                temporary,
                xy_void_fraction=projection,
                bounds=frame.bounds,
                frame_index=frame_index,
                time_ns=time_ns,
                omega=slice_summary["omega"],
            )
            temporary.replace(projection_path)
            max_omega = slice_summary["omega"]
            max_omega_path.write_text(
                json.dumps({"frame_index": frame_index, "time_ns": time_ns, "omega": max_omega}),
                encoding="utf-8",
            )
        processed_now += 1
        print(
            f"formal {item.condition} frame={frame_index}/{selected[-1]} time_ns={time_ns:.6g} "
            f"omega={slice_summary['omega']:.6g} phi={detection.statistics_3d['phi_v']:.6g} "
            f"voids={len(detection.objects)} seconds={total_seconds:.2f}",
            flush=True,
        )
        del frame, detection, objects, slices, events

    status = {
        "condition": item.condition,
        "status": "completed",
        "available_frame_count": index["frame_count"],
        "selected_frame_count": len(selected),
        "terminal_frame_index": terminal_frame,
        "first_at_or_after_tc_frame_index": first_at_or_after_tc,
        "excluded_post_tc_frame_count": index["frame_count"] - terminal_frame - 1,
        "completed_frame_count": len(list(frames_dir.glob("frame_*.npz"))),
        "processed_this_invocation": processed_now,
        "last_frame_index": tracker.state.previous_frame_index,
        "peak_rss_bytes": peak_rss,
        "wall_seconds_this_invocation": time.perf_counter() - run_started,
        "frozen_config_sha256": digest,
    }
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return status


def run_formal(manifest: list[ConditionInput] | None = None) -> list[dict]:
    manifest = manifest or load_manifest()
    frozen_path = OUTPUT_ROOT / "frozen_void_detection_config.json"
    if not frozen_path.exists():
        raise FileNotFoundError("Run sensitivity and freeze parameters before formal extraction")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    statuses: list[dict] = []
    for item in manifest:
        if item.status != "ready":
            statuses.append({"condition": item.condition, "status": "missing_input", "missing_items": item.missing_kinds})
            continue
        statuses.append(process_condition(item, frozen))
    return statuses


def _all_frame_artifacts(manifest: list[ConditionInput]) -> list[Path]:
    paths: list[Path] = []
    for item in manifest:
        paths.extend(sorted((OUTPUT_ROOT / "work" / item.condition / "formal_frames").glob("frame_*.npz")))
    return paths


def _write_rows(path: Path, fieldnames: list[str], rows) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _aggregate_outputs_unlocked(manifest: list[ConditionInput] | None = None) -> dict:
    manifest = manifest or load_manifest()
    artifacts = _all_frame_artifacts(manifest)
    if not artifacts:
        raise FileNotFoundError("No formal frame artifacts found")
    first_meta, first_objects, first_slices, first_events = load_frame_artifact(artifacts[0])

    metadata_fields = list(first_meta)
    fields_3d = [
        "condition", "T_K", "sigma_MPa", "frame_index", "timestep", "time_ns",
        "lx_A", "ly_A", "lz_A", "box_volume_A3", "voxel_volume_A3", "nx", "ny", "nz",
        "raw_void_component_count", "void_count", "void_volume_A3", "phi_v",
        "max_void_volume_A3", "max_void_equivalent_radius_A", "pbc_crossing_void_count",
    ]
    object_fields = list(first_objects[0]) if first_objects else [
        "condition", "T_K", "sigma_MPa", "frame_index", "timestep", "time_ns", "void_id", "track_id"
    ]
    slice_fields: list[str] = []
    for row in first_slices:
        for key in row:
            if key not in slice_fields:
                slice_fields.append(key)
    event_fields = list(first_events[0]) if first_events else ["condition", "frame_index", "time_ns", "event_type"]

    targets = {
        "time": OUTPUT_ROOT / "void_time_series.csv",
        "three_d": OUTPUT_ROOT / "three_dimensional_void_statistics.csv",
        "objects": OUTPUT_ROOT / "void_objects.csv",
        "slices": OUTPUT_ROOT / "slice_statistics.csv",
        "events": OUTPUT_ROOT / "void_tracking_events.csv",
    }
    temporary = {
        key: path.with_name(path.stem + ".tmp.csv") for key, path in targets.items()
    }
    fieldnames = {
        "time": metadata_fields,
        "three_d": fields_3d,
        "objects": object_fields,
        "slices": slice_fields,
        "events": event_fields,
    }
    with ExitStack() as stack:
        writers = {}
        for key, path in temporary.items():
            handle = stack.enter_context(path.open("w", newline="", encoding="utf-8-sig"))
            writer = csv.DictWriter(handle, fieldnames=fieldnames[key], extrasaction="ignore")
            writer.writeheader()
            writers[key] = writer
        for ordinal, artifact in enumerate(artifacts, start=1):
            metadata, objects, slices, events = load_frame_artifact(artifact)
            writers["time"].writerow(metadata)
            writers["three_d"].writerow(metadata)
            writers["objects"].writerows(objects)
            writers["slices"].writerows(slices)
            writers["events"].writerows(events)
            if ordinal % 100 == 0 or ordinal == len(artifacts):
                print(f"aggregate frame artifacts {ordinal}/{len(artifacts)}", flush=True)
    for key, path in targets.items():
        temporary[key].replace(path)

    status_rows: list[dict] = []
    for item in manifest:
        status_path = OUTPUT_ROOT / "work" / item.condition / "formal_status.json"
        if status_path.exists():
            status_rows.append(json.loads(status_path.read_text(encoding="utf-8")))
        else:
            status_rows.append({"condition": item.condition, "status": item.status, "missing_items": item.missing_kinds})
    status_fields: list[str] = []
    for row in status_rows:
        for key in row:
            if key not in status_fields:
                status_fields.append(key)
    _write_rows(OUTPUT_ROOT / "processing_status.csv", status_fields, status_rows)
    return {"artifact_count": len(artifacts), "status_rows": status_rows}


def aggregate_outputs(manifest: list[ConditionInput] | None = None) -> dict:
    """Single-writer atomic aggregation; duplicate long-task retries exit safely."""
    lock_path = OUTPUT_ROOT / "work" / "aggregate.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError(f"Aggregation is already running; lock={lock_path}") from error
    try:
        os.write(descriptor, str(os.getpid()).encode("ascii"))
        os.close(descriptor)
        descriptor = -1
        return _aggregate_outputs_unlocked(manifest)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        lock_path.unlink(missing_ok=True)


def hash_selected_inputs(manifest: list[ConditionInput] | None = None) -> Path:
    """Hash only files selected by the development-only manifest."""
    return write_input_hashes(manifest or load_manifest(), OUTPUT_ROOT)


def _condition_and_comparison_figures(time_series: pd.DataFrame) -> None:
    condition_root = OUTPUT_ROOT / "condition_outputs"
    condition_root.mkdir(parents=True, exist_ok=True)
    fields = [
        ("N_A_per_A2", r"$N_A$ (A$^{-2}$)"),
        ("r_v_A", r"$r_v$ (A)"),
        ("omega", r"$\omega$"),
        ("phi_v", r"$\phi_v$"),
        ("max_void_equivalent_radius_A", "largest void radius (A)"),
        ("void_count", "3D void count"),
    ]
    for condition, curve in time_series.groupby("condition"):
        curve = curve.sort_values("time_ns")
        destination = condition_root / condition
        destination.mkdir(parents=True, exist_ok=True)
        curve.to_csv(destination / f"{condition}_damage_time_series.csv", index=False, encoding="utf-8-sig")
        fig, axes = plt.subplots(3, 2, figsize=(10, 9), sharex=True, constrained_layout=True)
        for ax, (field, ylabel) in zip(axes.ravel(), fields, strict=True):
            ax.plot(curve["time_ns"], curve[field], lw=1.4)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
        axes[-1, 0].set_xlabel("time (ns)")
        axes[-1, 1].set_xlabel("time (ns)")
        fig.suptitle(condition)
        fig.savefig(destination / f"{condition}_damage_time_series.png", dpi=180)
        plt.close(fig)

        projection_path = OUTPUT_ROOT / "work" / condition / "representative_projection.npz"
        if projection_path.exists():
            with np.load(projection_path, allow_pickle=False) as data:
                projection = data["xy_void_fraction"]
                bounds = data["bounds"]
                time_ns = float(data["time_ns"])
            fig, ax = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
            image = ax.imshow(
                projection.T,
                origin="lower",
                extent=(bounds[0, 0], bounds[0, 1], bounds[1, 0], bounds[1, 1]),
                cmap="magma",
                interpolation="nearest",
                aspect="equal",
            )
            ax.set(title=f"{condition}: void z-projection at {time_ns:.4g} ns", xlabel="x (A)", ylabel="y (A)")
            fig.colorbar(image, ax=ax, label="void fraction along z")
            fig.savefig(destination / f"{condition}_void_spatial_distribution.png", dpi=180)
            plt.close(fig)

    temperatures = sorted(time_series["T_K"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True, constrained_layout=True)
    for ax, temperature in zip(axes.ravel(), temperatures, strict=True):
        subset = time_series[time_series["T_K"] == temperature]
        for stress, curve in subset.groupby("sigma_MPa"):
            curve = curve.sort_values("time_ns")
            ax.plot(curve["time_ns"], curve["omega"], label=f"{stress:g} MPa", lw=1.25)
        ax.set_title(f"{temperature:g} K")
        ax.set_xlabel("time (ns)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel(r"2D damage $\omega$")
    axes[1, 0].set_ylabel(r"2D damage $\omega$")
    fig.savefig(OUTPUT_ROOT / "temperature_stress_omega_comparison.png", dpi=190)
    plt.close(fig)

    final = time_series.sort_values("time_ns").groupby("condition", as_index=False).tail(1)
    fig, ax = plt.subplots(figsize=(8.4, 5.6), constrained_layout=True)
    image = ax.scatter(final["sigma_MPa"], final["T_K"], c=final["omega"], s=75,
                       cmap="viridis", edgecolor="black", linewidth=0.4)
    for row in final.itertuples():
        ax.annotate(f"{row.omega:.3g}", (row.sigma_MPa, row.T_K), xytext=(3, 3),
                    textcoords="offset points", fontsize=7)
    ax.set(xlabel="stress (MPa)", ylabel="temperature (K)",
           title="Final sampled 2D damage: 21 development conditions")
    fig.colorbar(image, ax=ax, label=r"$\omega$")
    fig.savefig(OUTPUT_ROOT / "temperature_stress_final_damage_map.png", dpi=190)
    plt.close(fig)


def _thermo_box_error(item: ConditionInput, condition_rows: pd.DataFrame) -> float:
    path = Path(item.thermo)
    header = None
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("# step "):
                header = line[2:].split()
                break
    if not header:
        return math.nan
    thermo = pd.read_csv(path, sep=r"\s+", comment="#", names=header, engine="c")
    if thermo.empty or not {"time_fs", "lx_A", "ly_A", "lz_A"}.issubset(thermo.columns):
        return math.nan
    errors = []
    times = thermo["time_fs"].to_numpy(float)
    for row in condition_rows.itertuples():
        nearest = thermo.iloc[int(np.argmin(np.abs(times - row.time_ns * 1.0e6)))]
        volume = float(nearest.lx_A * nearest.ly_A * nearest.lz_A)
        errors.append(abs(volume - row.box_volume_A3) / row.box_volume_A3)
    return max(errors, default=math.nan)


def finalize_analysis(manifest: list[ConditionInput] | None = None) -> dict:
    manifest = manifest or load_manifest()
    aggregate = aggregate_outputs(manifest)
    series = pd.read_csv(OUTPUT_ROOT / "void_time_series.csv")
    objects = pd.read_csv(OUTPUT_ROOT / "void_objects.csv")
    events = pd.read_csv(OUTPUT_ROOT / "void_tracking_events.csv")
    three_d = pd.read_csv(OUTPUT_ROOT / "three_dimensional_void_statistics.csv")
    statuses = pd.read_csv(OUTPUT_ROOT / "processing_status.csv")
    frozen = json.loads((OUTPUT_ROOT / "frozen_void_detection_config.json").read_text(encoding="utf-8"))
    sensitivity = pd.read_csv(OUTPUT_ROOT / "parameter_sensitivity.csv")
    _condition_and_comparison_figures(series)

    completed = int((statuses["status"] == "completed").sum())
    missing = statuses.loc[statuses["status"] == "missing_input", "condition"].tolist()
    identity_error = float(series["identity_abs_error"].max())
    omega_min, omega_max = float(series["omega"].min()), float(series["omega"].max())
    phi_min, phi_max = float(series["phi_v"].min()), float(series["phi_v"].max())
    internal_volume_error = np.abs(
        series["lx_A"] * series["ly_A"] * series["lz_A"] - series["box_volume_A3"]
    ) / series["box_volume_A3"]
    retained_volume_valid = bool((series["void_volume_A3"] <= series["box_volume_A3"]).all())
    pbc_count = int(series["pbc_crossing_void_count"].sum())

    temporal_rows = []
    thermo_errors = []
    for item in manifest:
        if item.status != "ready":
            continue
        index = _index_for(item)
        steps = np.asarray([row["timestep"] for row in index["frames"]], dtype=np.int64)
        timestep_fs = float(item.timestep_fs or 1.0)
        dt_ns = float(np.median(np.diff(steps)) * timestep_fs / 1.0e6) if len(steps) > 1 else math.nan
        stage_scale = min(item.t12_ns, item.t23_ns - item.t12_ns, item.tc_ns - item.t23_ns)
        temporal_rows.append({
            "condition": item.condition,
            "frame_interval_ns": dt_ns,
            "minimum_stage_scale_ns": stage_scale,
            "well_resolved": bool(np.isfinite(dt_ns) and dt_ns <= stage_scale / 3.0),
        })
        error = _thermo_box_error(item, series[series["condition"] == item.condition])
        if np.isfinite(error):
            thermo_errors.append(error)
    temporal = pd.DataFrame(temporal_rows)
    unresolved = temporal.loc[~temporal["well_resolved"], "condition"].tolist()

    if not events.empty and "event_type" in events:
        first_time = series.groupby("condition")["time_ns"].min()
        nucleation = sorted({
            row.condition for row in events[events["event_type"] == "appearance"].itertuples()
            if row.time_ns > first_time[row.condition] + 1e-12
        })
        rapid = sorted(events.loc[
            (events["event_type"] == "growth") & (events["volume_ratio"] >= 1.5), "condition"
        ].unique().tolist())
        mergers = sorted(events.loc[events["event_type"] == "merge", "condition"].unique().tolist())
        event_counts = events.groupby("event_type").size().astype(int).to_dict()
    else:
        nucleation, rapid, mergers, event_counts = [], [], [], {}

    sensitivity_levels = {}
    for parameter in ("voxel_size_A", "probe_radius_A", "minimum_void_volume_A3", "slice_count"):
        sensitivity_levels[parameter] = int(sensitivity[parameter].nunique())
    selected_names = [Path(getattr(item, field)).name.lower() for item in manifest
                      for field in ("trajectory", "thermo", "lammps_input") if getattr(item, field)]
    forbidden_patterns = ("293k_z_175mpa", "313k_z_168mpa", "333k_z_160mpa",
                          "343k_z_155mpa", "353k_z_160mpa", "373k_z_135mpa")
    forbidden_hits = [name for name in selected_names if any(pattern in name for pattern in forbidden_patterns)]
    stable = bool(frozen.get("parameter_stability_pass", False))
    validation_passed = bool(
        completed + len(missing) == 21
        and identity_error <= 1e-12
        and (series["omega"] >= 0).all() and (series["omega"] < 1).all()
        and series["phi_v"].between(0, 1, inclusive="both").all()
        and retained_volume_valid
        and float(internal_volume_error.max()) <= 1e-12
        and sensitivity["condition"].nunique() == 21
        and all(value >= 3 for value in sensitivity_levels.values())
        and not forbidden_hits
    )
    summary = {
        "development_conditions_expected": 21,
        "development_conditions_completed": completed,
        "all_21_successfully_processed": completed == 21,
        "missing_input_conditions": missing,
        "void_identification_stable": stable,
        "evidence_assessment": frozen.get("evidence_assessment"),
        "formal_validation_passed": validation_passed,
        "omega_identity_max_abs_error": identity_error,
        "omega_range": [omega_min, omega_max],
        "phi_v_range": [phi_min, phi_max],
        "periodic_crossing_void_observations": pbc_count,
        "box_volume_max_internal_relative_error": float(internal_volume_error.max()),
        "box_volume_max_relative_error_vs_thermo": max(thermo_errors, default=None),
        "temporally_underresolved_conditions": unresolved,
        "conditions_with_post_initial_nucleation": nucleation,
        "conditions_with_rapid_growth_ratio_ge_1_5": rapid,
        "conditions_with_merger_events": mergers,
        "event_counts": event_counts,
        "sensitivity_condition_count": int(sensitivity["condition"].nunique()),
        "sensitivity_levels": sensitivity_levels,
        "forbidden_holdout_selected_path_count": len(forbidden_hits),
        "peak_rss_bytes": int(series["peak_rss_bytes"].max()),
        "maximum_frame_processing_seconds": float(series["frame_processing_seconds"].max()),
        "mean_frame_processing_seconds": float(series["frame_processing_seconds"].mean()),
        "formal_frame_artifact_count": aggregate["artifact_count"],
        "outputs": {
            name: str((OUTPUT_ROOT / name).resolve()) for name in (
                "condition_input_manifest.csv", "atom_type_radius_mapping.csv", "void_time_series.csv",
                "void_objects.csv", "void_tracking_events.csv", "slice_statistics.csv",
                "three_dimensional_void_statistics.csv", "parameter_sensitivity.csv",
                "frozen_void_detection_config.json", "analysis_config.json", "input_file_hashes.csv",
                "processing_status.csv", "validation_report.md", "run_summary.json",
            )
        },
    }
    (OUTPUT_ROOT / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True) + "\n", encoding="utf-8"
    )
    _write_validation_markdown(summary, frozen, temporal)
    return summary


def _write_validation_markdown(summary: dict, frozen: dict, temporal: pd.DataFrame) -> None:
    lines = [
        "# PMMA periodic void analysis validation report",
        "",
        "## Outcome",
        "",
        f"- Completed development conditions: {summary['development_conditions_completed']}/21.",
        f"- Missing inputs: {', '.join(summary['missing_input_conditions']) if summary['missing_input_conditions'] else 'none'}.",
        f"- Fixed holdout trajectory/thermo/input selections: {summary['forbidden_holdout_selected_path_count']} (required: 0).",
        "- Geometry and damage were extracted without constitutive fitting and without an external temperature multiplier.",
        "",
        "## Frozen method and sensitivity",
        "",
        f"- Grid {frozen['voxel_size_A']} A; probe {frozen['probe_radius_A']} A; minimum void {frozen['minimum_void_volume_A3']} A^3; slices {frozen['slice_count']}.",
        f"- Atom exclusion radius is actual force-field LJ sigma/2 times scale; all observed types were checked.",
        f"- Stability: {'PASS' if summary['void_identification_stable'] else 'INSUFFICIENT EVIDENCE'}.",
        "- The central physical settings were declared before sensitivity and were not selected using constitutive-fit error.",
        "",
        "## Numerical checks",
        "",
        f"- max abs[omega - pi N_A r_v^2] = {summary['omega_identity_max_abs_error']:.6e}.",
        f"- omega range = [{summary['omega_range'][0]:.6g}, {summary['omega_range'][1]:.6g}); required 0 <= omega < 1.",
        f"- phi_v diagnostic range = [{summary['phi_v_range'][0]:.6g}, {summary['phi_v_range'][1]:.6g}]. It is not mixed with 2D omega.",
        f"- box volume max internal relative error = {summary['box_volume_max_internal_relative_error']:.6e}.",
        f"- periodic-crossing void observations = {summary['periodic_crossing_void_observations']}.",
        "",
        "## Temporal resolution",
        "",
        "Time uses trajectory timestep times the LAMMPS input timestep in fs, divided by 1e6. Critical nearest frames are retained regardless of stride.",
        "",
        "| condition | frame interval ns | minimum stage scale ns | well resolved |",
        "|---|---:|---:|:---:|",
    ]
    for row in temporal.itertuples():
        lines.append(f"| {row.condition} | {row.frame_interval_ns:.6g} | {row.minimum_stage_scale_ns:.6g} | {'yes' if row.well_resolved else 'no'} |")
    lines.extend([
        "",
        "## Detected event classes",
        "",
        "- Post-initial nucleation: " + (", ".join(summary["conditions_with_post_initial_nucleation"]) or "none detected"),
        "- Rapid growth (single-frame ratio >= 1.5): " + (", ".join(summary["conditions_with_rapid_growth_ratio_ge_1_5"]) or "none detected"),
        "- Merge/aggregation: " + (", ".join(summary["conditions_with_merger_events"]) or "none detected"),
        "",
        "## Limitations",
        "",
        "- Original dump cadence limits transition timing. A nearest critical frame does not create information between saved frames.",
        "- Absolute accessible void size is voxel/probe dependent; parameter_sensitivity.csv quantifies this dependence.",
        "- Merge/split ordering within one saved-frame interval is not recoverable.",
        "- The authoritative damage measure is pooled equal-area z-normal 2D omega; phi_v remains diagnostic.",
        "",
        f"Overall extraction validation: **{'PASS' if summary['formal_validation_passed'] else 'FAIL'}**.",
    ])
    (OUTPUT_ROOT / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
