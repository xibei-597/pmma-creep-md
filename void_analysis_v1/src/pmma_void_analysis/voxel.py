from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
from numba import njit
from scipy import ndimage
from scipy.spatial import cKDTree


@dataclass(slots=True)
class VoxelGrid:
    bounds: np.ndarray
    shape: tuple[int, int, int]
    spacing: np.ndarray
    voxel_volume_A3: float

    @property
    def box_lengths(self) -> np.ndarray:
        return self.bounds[:, 1] - self.bounds[:, 0]


@dataclass(slots=True)
class VoidDetectionResult:
    grid: VoxelGrid
    labels: np.ndarray
    objects: list[dict]
    statistics_3d: dict
    timings: dict


@njit(cache=True, nogil=True)
def _rasterize_spheres(
    positions: np.ndarray,
    atom_types: np.ndarray,
    radius_by_type: np.ndarray,
    probe_radius: float,
    lo: np.ndarray,
    lengths: np.ndarray,
    spacing: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
) -> np.ndarray:
    occupied = np.zeros(nx * ny * nz, dtype=np.uint8)
    for atom in range(positions.shape[0]):
        atom_type = atom_types[atom]
        if atom_type < 0 or atom_type >= radius_by_type.size:
            continue
        radius = radius_by_type[atom_type] + probe_radius
        if radius <= 0.0:
            continue
        x = positions[atom, 0]
        y = positions[atom, 1]
        z = positions[atom, 2]
        x = lo[0] + ((x - lo[0]) % lengths[0])
        y = lo[1] + ((y - lo[1]) % lengths[1])
        z = lo[2] + ((z - lo[2]) % lengths[2])
        i0 = int((x - lo[0]) / spacing[0])
        j0 = int((y - lo[1]) / spacing[1])
        k0 = int((z - lo[2]) / spacing[2])
        mi = int(math.ceil(radius / spacing[0])) + 1
        mj = int(math.ceil(radius / spacing[1])) + 1
        mk = int(math.ceil(radius / spacing[2])) + 1
        radius2 = radius * radius
        for ii in range(i0 - mi, i0 + mi + 1):
            dx = lo[0] + (ii + 0.5) * spacing[0] - x
            dx2 = dx * dx
            if dx2 > radius2:
                continue
            iw = ii % nx
            for jj in range(j0 - mj, j0 + mj + 1):
                dy = lo[1] + (jj + 0.5) * spacing[1] - y
                dxy2 = dx2 + dy * dy
                if dxy2 > radius2:
                    continue
                jw = jj % ny
                base = (iw * ny + jw) * nz
                for kk in range(k0 - mk, k0 + mk + 1):
                    dz = lo[2] + (kk + 0.5) * spacing[2] - z
                    if dxy2 + dz * dz <= radius2:
                        occupied[base + (kk % nz)] = 1
    return occupied


def make_grid(bounds: np.ndarray, target_spacing_A: float) -> VoxelGrid:
    lengths = bounds[:, 1] - bounds[:, 0]
    shape_array = np.maximum(4, np.rint(lengths / target_spacing_A).astype(np.int64))
    spacing = lengths / shape_array
    shape = tuple(int(value) for value in shape_array)
    return VoxelGrid(bounds.copy(), shape, spacing, float(np.prod(spacing)))


def rasterize_occupied(
    positions: np.ndarray,
    atom_types: np.ndarray,
    bounds: np.ndarray,
    radius_by_type: np.ndarray,
    probe_radius_A: float,
    target_spacing_A: float,
) -> tuple[np.ndarray, VoxelGrid]:
    grid = make_grid(bounds, target_spacing_A)
    lengths = grid.box_lengths.astype(np.float64)
    flat = _rasterize_spheres(
        np.ascontiguousarray(positions, dtype=np.float32),
        np.ascontiguousarray(atom_types, dtype=np.int16),
        np.ascontiguousarray(radius_by_type, dtype=np.float64),
        float(probe_radius_A),
        np.ascontiguousarray(bounds[:, 0], dtype=np.float64),
        lengths,
        np.ascontiguousarray(grid.spacing, dtype=np.float64),
        *grid.shape,
    )
    return flat.reshape(grid.shape).astype(bool, copy=False), grid


def _find(parent: np.ndarray, value: int) -> int:
    root = value
    while parent[root] != root:
        root = int(parent[root])
    while parent[value] != value:
        nxt = int(parent[value])
        parent[value] = root
        value = nxt
    return root


def _union(parent: np.ndarray, left: int, right: int) -> None:
    a, b = _find(parent, left), _find(parent, right)
    if a != b:
        if a < b:
            parent[b] = a
        else:
            parent[a] = b


def periodic_label(mask: np.ndarray, connectivity: int = 1) -> tuple[np.ndarray, int]:
    structure = ndimage.generate_binary_structure(mask.ndim, connectivity)
    labels, count = ndimage.label(mask, structure=structure)
    labels = labels.astype(np.int32, copy=False)
    if count == 0:
        return labels, 0
    parent = np.arange(count + 1, dtype=np.int32)
    for axis in range(mask.ndim):
        first = np.take(labels, 0, axis=axis)
        last = np.take(labels, -1, axis=axis)
        valid = (first > 0) & (last > 0) & (first != last)
        if not np.any(valid):
            continue
        pairs = np.unique(np.column_stack((first[valid], last[valid])), axis=0)
        for left, right in pairs:
            _union(parent, int(left), int(right))
    for value in range(1, count + 1):
        parent[value] = _find(parent, value)
    roots = np.unique(parent[1:])
    dense = np.zeros(count + 1, dtype=np.int32)
    dense[roots] = np.arange(1, len(roots) + 1, dtype=np.int32)
    dense_by_old = dense[parent]
    return dense_by_old[labels], len(roots)


def filter_small_components(
    labels: np.ndarray,
    voxel_volume_A3: float,
    min_void_volume_A3: float,
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(labels.ravel())
    keep = counts.astype(np.float64) * voxel_volume_A3 >= min_void_volume_A3
    if keep.size:
        keep[0] = False
    old_ids = np.flatnonzero(keep)
    lut = np.zeros(len(counts), dtype=np.int32)
    lut[old_ids] = np.arange(1, len(old_ids) + 1, dtype=np.int32)
    filtered = lut[labels]
    return filtered, counts[old_ids]


def _face_touch_flags(labels: np.ndarray, component_count: int) -> np.ndarray:
    flags = np.zeros((component_count + 1, 3, 2), dtype=bool)
    for axis in range(3):
        for side, index in enumerate((0, -1)):
            ids = np.unique(np.take(labels, index, axis=axis))
            ids = ids[ids > 0]
            flags[ids, axis, side] = True
    return flags


def component_properties(labels: np.ndarray, grid: VoxelGrid) -> list[dict]:
    component_count = int(labels.max())
    if component_count == 0:
        return []
    flat = labels.ravel()
    indices = np.flatnonzero(flat)
    labs = flat[indices]
    ny, nz = grid.shape[1], grid.shape[2]
    ix = indices // (ny * nz)
    remainder = indices - ix * ny * nz
    iy = remainder // nz
    iz = remainder - iy * nz
    count = np.bincount(labs, minlength=component_count + 1).astype(np.float64)

    centroids_frac = np.empty((component_count + 1, 3), dtype=np.float64)
    for axis, coordinate, size in zip(range(3), (ix, iy, iz), grid.shape):
        theta = 2.0 * np.pi * (coordinate + 0.5) / size
        sin_sum = np.bincount(labs, weights=np.sin(theta), minlength=component_count + 1)
        cos_sum = np.bincount(labs, weights=np.cos(theta), minlength=component_count + 1)
        angle = np.arctan2(sin_sum, cos_sum)
        centroids_frac[:, axis] = np.mod(angle, 2.0 * np.pi) / (2.0 * np.pi)

    coordinates = (ix, iy, iz)
    delta: list[np.ndarray] = []
    for axis, (coordinate, size) in enumerate(zip(coordinates, grid.shape)):
        frac = (coordinate + 0.5) / size
        dfrac = frac - centroids_frac[labs, axis]
        dfrac -= np.rint(dfrac)
        delta.append(dfrac * grid.box_lengths[axis])
    covariance = np.zeros((component_count + 1, 3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(a, 3):
            total = np.bincount(
                labs, weights=delta[a] * delta[b], minlength=component_count + 1
            )
            covariance[:, a, b] = total / np.maximum(count, 1.0)
            covariance[:, b, a] = covariance[:, a, b]
    eigenvalues = np.linalg.eigvalsh(covariance[1:])
    eigenvalues = np.maximum(eigenvalues, 0.0)
    full_axis_lengths = 2.0 * np.sqrt(5.0 * eigenvalues)
    trace = eigenvalues.sum(axis=1)
    pair_sum = (
        eigenvalues[:, 0] * eigenvalues[:, 1]
        + eigenvalues[:, 1] * eigenvalues[:, 2]
        + eigenvalues[:, 2] * eigenvalues[:, 0]
    )
    normalized_pair_sum = np.zeros_like(trace)
    np.divide(3.0 * pair_sum, trace * trace, out=normalized_pair_sum, where=trace > 0)
    anisotropy = np.where(trace > 0, 1.0 - normalized_pair_sum, 0.0)
    volumes = count[1:] * grid.voxel_volume_A3
    radii = np.cbrt(3.0 * volumes / (4.0 * np.pi))
    centroids = grid.bounds[:, 0] + centroids_frac[1:] * grid.box_lengths
    face_flags = _face_touch_flags(labels, component_count)

    nearest_center = np.full(component_count, np.nan)
    nearest_surface = np.full(component_count, np.nan)
    if component_count > 1:
        shifted = np.mod(centroids - grid.bounds[:, 0], grid.box_lengths)
        distances, neighbors = cKDTree(shifted, boxsize=grid.box_lengths).query(shifted, k=2)
        nearest_center = distances[:, 1]
        nearest_surface = np.maximum(0.0, nearest_center - radii - radii[neighbors[:, 1]])

    objects: list[dict] = []
    for idx in range(component_count):
        component_id = idx + 1
        axes = full_axis_lengths[idx]
        objects.append({
            "void_id": component_id,
            "voxel_count": int(count[component_id]),
            "volume_A3": float(volumes[idx]),
            "centroid_x_A": float(centroids[idx, 0]),
            "centroid_y_A": float(centroids[idx, 1]),
            "centroid_z_A": float(centroids[idx, 2]),
            "centroid_x_fractional": float(centroids_frac[component_id, 0]),
            "centroid_y_fractional": float(centroids_frac[component_id, 1]),
            "centroid_z_fractional": float(centroids_frac[component_id, 2]),
            "pbc_cross_x": bool(face_flags[component_id, 0].all()),
            "pbc_cross_y": bool(face_flags[component_id, 1].all()),
            "pbc_cross_z": bool(face_flags[component_id, 2].all()),
            "equivalent_radius_A": float(radii[idx]),
            "principal_axis_short_A": float(axes[0]),
            "principal_axis_middle_A": float(axes[1]),
            "principal_axis_long_A": float(axes[2]),
            "shape_relative_anisotropy": float(np.clip(anisotropy[idx], 0.0, 1.0)),
            "nearest_void_centroid_distance_A": float(nearest_center[idx]),
            "nearest_void_surface_distance_A": float(nearest_surface[idx]),
        })
    return objects


def detect_voids(
    positions: np.ndarray,
    atom_types: np.ndarray,
    bounds: np.ndarray,
    radius_by_type: np.ndarray,
    target_spacing_A: float,
    probe_radius_A: float,
    min_void_volume_A3: float,
) -> VoidDetectionResult:
    started = time.perf_counter()
    occupied, grid = rasterize_occupied(
        positions, atom_types, bounds, radius_by_type, probe_radius_A, target_spacing_A
    )
    raster_seconds = time.perf_counter() - started
    label_started = time.perf_counter()
    labels, raw_count = periodic_label(~occupied, connectivity=1)
    del occupied
    labels, kept_counts = filter_small_components(
        labels, grid.voxel_volume_A3, min_void_volume_A3
    )
    label_seconds = time.perf_counter() - label_started
    property_started = time.perf_counter()
    objects = component_properties(labels, grid)
    property_seconds = time.perf_counter() - property_started
    box_volume = float(np.prod(grid.box_lengths))
    void_volume = float(kept_counts.sum() * grid.voxel_volume_A3)
    statistics = {
        "nx": grid.shape[0],
        "ny": grid.shape[1],
        "nz": grid.shape[2],
        "dx_A": float(grid.spacing[0]),
        "dy_A": float(grid.spacing[1]),
        "dz_A": float(grid.spacing[2]),
        "box_volume_A3": box_volume,
        "voxel_volume_A3": grid.voxel_volume_A3,
        "raw_void_component_count": raw_count,
        "void_count": len(objects),
        "void_volume_A3": void_volume,
        "phi_v": void_volume / box_volume,
        "max_void_volume_A3": max((o["volume_A3"] for o in objects), default=0.0),
        "max_void_equivalent_radius_A": max((o["equivalent_radius_A"] for o in objects), default=0.0),
        "pbc_crossing_void_count": sum(
            o["pbc_cross_x"] or o["pbc_cross_y"] or o["pbc_cross_z"] for o in objects
        ),
    }
    timings = {
        "raster_seconds": raster_seconds,
        "label_seconds": label_seconds,
        "property_seconds": property_seconds,
        "void_detection_seconds": time.perf_counter() - started,
    }
    return VoidDetectionResult(grid, labels, objects, statistics, timings)


def refilter_detection(
    source: VoidDetectionResult,
    min_void_volume_A3: float,
) -> VoidDetectionResult:
    """Apply a stricter physical-volume threshold without rerasterizing atoms."""
    started = time.perf_counter()
    labels, kept_counts = filter_small_components(
        source.labels, source.grid.voxel_volume_A3, min_void_volume_A3
    )
    objects = component_properties(labels, source.grid)
    box_volume = float(np.prod(source.grid.box_lengths))
    void_volume = float(kept_counts.sum() * source.grid.voxel_volume_A3)
    statistics = {
        **{key: source.statistics_3d[key] for key in ("nx", "ny", "nz", "dx_A", "dy_A", "dz_A", "box_volume_A3", "voxel_volume_A3")},
        "raw_void_component_count": source.statistics_3d["raw_void_component_count"],
        "void_count": len(objects),
        "void_volume_A3": void_volume,
        "phi_v": void_volume / box_volume,
        "max_void_volume_A3": max((o["volume_A3"] for o in objects), default=0.0),
        "max_void_equivalent_radius_A": max((o["equivalent_radius_A"] for o in objects), default=0.0),
        "pbc_crossing_void_count": sum(
            o["pbc_cross_x"] or o["pbc_cross_y"] or o["pbc_cross_z"] for o in objects
        ),
    }
    return VoidDetectionResult(
        source.grid,
        labels,
        objects,
        statistics,
        {**source.timings, "refilter_seconds": time.perf_counter() - started},
    )


def uniform_slice_indices(nz: int, count: int) -> np.ndarray:
    indices = np.floor((np.arange(count, dtype=np.float64) + 0.5) * nz / count).astype(int)
    return np.unique(np.clip(indices, 0, nz - 1))


def analyze_slices(labels: np.ndarray, grid: VoxelGrid, slice_count: int) -> tuple[list[dict], dict]:
    indices = uniform_slice_indices(grid.shape[2], slice_count)
    area_cell = float(grid.spacing[0] * grid.spacing[1])
    slice_area = float(grid.box_lengths[0] * grid.box_lengths[1])
    rows: list[dict] = []
    total_holes = 0
    total_area = 0.0
    for ordinal, z_index in enumerate(indices):
        regions, component_count = periodic_label(labels[:, :, z_index] > 0, connectivity=1)
        counts = np.bincount(regions.ravel())[1:]
        areas = counts.astype(np.float64) * area_cell
        area_sum = float(areas.sum())
        n_void = int(component_count)
        n_a = n_void / slice_area
        rv2 = area_sum / (np.pi * n_void) if n_void else 0.0
        omega = area_sum / slice_area
        identity = float(abs(omega - np.pi * n_a * rv2))
        rows.append({
            "slice_ordinal": ordinal,
            "z_voxel_index": int(z_index),
            "z_fractional": float((z_index + 0.5) / grid.shape[2]),
            "z_A": float(grid.bounds[2, 0] + (z_index + 0.5) * grid.spacing[2]),
            "A_slice_A2": slice_area,
            "n_void": n_void,
            "N_A_per_A2": n_a,
            "r_v2_A2": rv2,
            "r_v_A": math.sqrt(rv2),
            "omega": omega,
            "identity_abs_error": identity,
        })
        total_holes += n_void
        total_area += area_sum
    actual_count = len(rows)
    pooled_n_a = total_holes / (actual_count * slice_area) if actual_count else 0.0
    pooled_rv2 = total_area / (np.pi * total_holes) if total_holes else 0.0
    mean_omega = total_area / (actual_count * slice_area) if actual_count else 0.0
    summary = {
        "slice_count_requested": slice_count,
        "slice_count_actual": actual_count,
        "A_slice_A2": slice_area,
        "total_slice_void_count": total_holes,
        "N_A_per_A2": pooled_n_a,
        "r_v2_A2": pooled_rv2,
        "r_v_A": math.sqrt(pooled_rv2),
        "omega": mean_omega,
        "identity_abs_error": abs(mean_omega - np.pi * pooled_n_a * pooled_rv2),
    }
    for metric in ("N_A_per_A2", "r_v_A", "omega"):
        values = np.asarray([row[metric] for row in rows], dtype=np.float64)
        if values.size:
            summary.update({
                f"{metric}_slice_mean": float(np.mean(values)),
                f"{metric}_slice_std": float(np.std(values, ddof=0)),
                f"{metric}_slice_median": float(np.median(values)),
                f"{metric}_slice_q05": float(np.quantile(values, 0.05)),
                f"{metric}_slice_q25": float(np.quantile(values, 0.25)),
                f"{metric}_slice_q75": float(np.quantile(values, 0.75)),
                f"{metric}_slice_q95": float(np.quantile(values, 0.95)),
            })
    return rows, summary


def normalized_overlap_pairs(previous: np.ndarray, current: np.ndarray) -> dict[tuple[int, int], int]:
    """Overlap labels after nearest-neighbor resampling in fractional coordinates."""
    if previous.shape == current.shape:
        sampled_previous = previous
    else:
        maps = [
            np.minimum(
                previous.shape[axis] - 1,
                np.floor((np.arange(current.shape[axis]) + 0.5) * previous.shape[axis] / current.shape[axis]).astype(int),
            )
            for axis in range(3)
        ]
        sampled_previous = previous[np.ix_(maps[0], maps[1], maps[2])]
    valid = (sampled_previous > 0) & (current > 0)
    if not np.any(valid):
        return {}
    previous_ids = sampled_previous[valid].astype(np.int64)
    current_ids = current[valid].astype(np.int64)
    multiplier = int(current.max()) + 1
    encoded = previous_ids * multiplier + current_ids
    values, counts = np.unique(encoded, return_counts=True)
    return {
        (int(value // multiplier), int(value % multiplier)): int(count)
        for value, count in zip(values, counts)
    }
