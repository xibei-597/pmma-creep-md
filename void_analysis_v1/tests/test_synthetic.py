from __future__ import annotations

import numpy as np

from pmma_void_analysis.tracking import PeriodicVoidTracker
from pmma_void_analysis.voxel import VoxelGrid, analyze_slices, component_properties, periodic_label


def test_periodic_3d_faces_are_one_component():
    mask = np.zeros((7, 6, 5), dtype=bool)
    mask[0, 2, 3] = True
    mask[-1, 2, 3] = True
    labels, count = periodic_label(mask)
    assert count == 1
    assert labels[0, 2, 3] == labels[-1, 2, 3] == 1


def test_periodic_2d_faces_and_damage_identity():
    labels = np.zeros((8, 8, 4), dtype=np.int32)
    labels[0, 3, :] = 1
    labels[-1, 3, :] = 1
    grid = VoxelGrid(
        bounds=np.asarray([[0.0, 8.0], [0.0, 8.0], [0.0, 4.0]]),
        shape=(8, 8, 4),
        spacing=np.ones(3),
        voxel_volume_A3=1.0,
    )
    rows, summary = analyze_slices(labels, grid, 4)
    assert all(row["n_void"] == 1 for row in rows)
    assert summary["identity_abs_error"] < 1.0e-15
    assert 0.0 <= summary["omega"] < 1.0


def _objects(labels: np.ndarray, lengths: tuple[float, float, float]) -> list[dict]:
    grid = VoxelGrid(
        bounds=np.asarray([[0.0, lengths[0]], [0.0, lengths[1]], [0.0, lengths[2]]]),
        shape=labels.shape,
        spacing=np.asarray(lengths) / np.asarray(labels.shape),
        voxel_volume_A3=float(np.prod(np.asarray(lengths) / np.asarray(labels.shape))),
    )
    return component_properties(labels, grid)


def test_tracker_keeps_id_across_periodic_boundary():
    previous = np.zeros((10, 4, 4), dtype=np.int32)
    current = np.zeros_like(previous)
    previous[0, 2, 2] = 1
    current[-1, 2, 2] = 1
    config = {
        "minimum_overlap_fraction": 0.08,
        "maximum_centroid_distance_A": 3.0,
        "centroid_radius_factor": 2.5,
        "minimum_size_ratio": 0.15,
        "maximum_size_ratio": 6.67,
    }
    tracker = PeriodicVoidTracker(config)
    first_objects = _objects(previous, (10.0, 4.0, 4.0))
    tracker.update(first_objects, previous, np.asarray([10.0, 4.0, 4.0]), 0, 0.0)
    original_track = first_objects[0]["track_id"]
    second_objects = _objects(current, (10.0, 4.0, 4.0))
    events = tracker.update(second_objects, current, np.asarray([10.0, 4.0, 4.0]), 1, 0.1)
    assert second_objects[0]["track_id"] == original_track
    assert any(event["event_type"] in {"persistence", "growth", "shrinkage"} for event in events)


def test_merge_event_is_detected_from_overlap_topology():
    previous = np.zeros((8, 5, 5), dtype=np.int32)
    previous[2, 2, 2] = 1
    previous[4, 2, 2] = 2
    current = np.zeros_like(previous)
    current[2:5, 2, 2] = 1
    config = {
        "minimum_overlap_fraction": 0.08,
        "maximum_centroid_distance_A": 4.0,
        "centroid_radius_factor": 2.5,
        "minimum_size_ratio": 0.10,
        "maximum_size_ratio": 10.0,
    }
    tracker = PeriodicVoidTracker(config)
    tracker.update(_objects(previous, (8.0, 5.0, 5.0)), previous, np.asarray([8.0, 5.0, 5.0]), 0, 0.0)
    events = tracker.update(_objects(current, (8.0, 5.0, 5.0)), current, np.asarray([8.0, 5.0, 5.0]), 1, 0.1)
    assert any(event["event_type"] == "merge" for event in events)

