from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree

from .voxel import normalized_overlap_pairs


def _centroid_fractional(objects: list[dict]) -> np.ndarray:
    if not objects:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(
        [
            [
                obj["centroid_x_fractional"],
                obj["centroid_y_fractional"],
                obj["centroid_z_fractional"],
            ]
            for obj in objects
        ],
        dtype=np.float64,
    )


def _periodic_distance(left: np.ndarray, right: np.ndarray, lengths: np.ndarray) -> float:
    delta = (left - right) * lengths
    delta -= np.rint(delta / lengths) * lengths
    return float(np.linalg.norm(delta))


@dataclass(slots=True)
class TrackState:
    previous_labels: np.ndarray | None = None
    previous_objects: list[dict] | None = None
    next_track_id: int = 1
    previous_frame_index: int = -1
    previous_time_ns: float = float("nan")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.stem + ".tmp.npz")
        labels = self.previous_labels if self.previous_labels is not None else np.empty((0,), dtype=np.int32)
        payload = json.dumps(self.previous_objects or [], separators=(",", ":"), allow_nan=True)
        np.savez_compressed(
            temporary,
            previous_labels=labels,
            previous_objects_json=np.asarray(payload),
            next_track_id=np.asarray(self.next_track_id, dtype=np.int64),
            previous_frame_index=np.asarray(self.previous_frame_index, dtype=np.int64),
            previous_time_ns=np.asarray(self.previous_time_ns, dtype=np.float64),
        )
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> "TrackState":
        with np.load(path, allow_pickle=False) as data:
            labels = data["previous_labels"].astype(np.int32, copy=True)
            objects = json.loads(str(data["previous_objects_json"]))
            return cls(
                previous_labels=None if labels.size == 0 else labels,
                previous_objects=objects,
                next_track_id=int(data["next_track_id"]),
                previous_frame_index=int(data["previous_frame_index"]),
                previous_time_ns=float(data["previous_time_ns"]),
            )


class PeriodicVoidTracker:
    def __init__(self, config: dict, state: TrackState | None = None):
        self.config = config
        self.state = state or TrackState()

    def _new_track(self) -> int:
        value = self.state.next_track_id
        self.state.next_track_id += 1
        return value

    def _initialise(self, objects: list[dict], labels: np.ndarray, frame_index: int, time_ns: float) -> list[dict]:
        events: list[dict] = []
        for obj in objects:
            obj["track_id"] = self._new_track()
            events.append({
                "event_type": "appearance",
                "track_id": obj["track_id"],
                "void_id": obj["void_id"],
                "related_track_ids": "",
                "related_void_ids": "",
                "volume_before_A3": 0.0,
                "volume_after_A3": obj["volume_A3"],
                "volume_ratio": float("nan"),
                "centroid_distance_A": float("nan"),
                "overlap_fraction": 0.0,
                "reason": "first_observed_frame",
            })
        self.state.previous_labels = labels.copy()
        self.state.previous_objects = objects
        self.state.previous_frame_index = frame_index
        self.state.previous_time_ns = time_ns
        return events

    def update(
        self,
        objects: list[dict],
        labels: np.ndarray,
        box_lengths: np.ndarray,
        frame_index: int,
        time_ns: float,
    ) -> list[dict]:
        if self.state.previous_labels is None or self.state.previous_objects is None:
            return self._initialise(objects, labels, frame_index, time_ns)

        previous = self.state.previous_objects
        previous_by_id = {int(obj["void_id"]): obj for obj in previous}
        current_by_id = {int(obj["void_id"]): obj for obj in objects}
        overlaps = normalized_overlap_pairs(self.state.previous_labels, labels)
        previous_counts = {key: int(value["voxel_count"]) for key, value in previous_by_id.items()}
        current_counts = {key: int(value["voxel_count"]) for key, value in current_by_id.items()}

        prev_frac = _centroid_fractional(previous)
        curr_frac = _centroid_fractional(objects)
        max_distance = float(self.config["maximum_centroid_distance_A"])
        min_size_ratio = float(self.config["minimum_size_ratio"])
        max_size_ratio = float(self.config["maximum_size_ratio"])
        radius_factor = float(self.config.get("centroid_radius_factor", 2.5))
        minimum_topology = float(self.config["minimum_overlap_fraction"])

        candidates: dict[tuple[int, int], tuple[float, float, float]] = {}
        for (prev_id, curr_id), intersection in overlaps.items():
            pcount, ccount = previous_counts.get(prev_id, 1), current_counts.get(curr_id, 1)
            overlap_fraction = intersection / max(1, min(pcount, ccount))
            iou = intersection / max(1, pcount + ccount - intersection)
            pidx, cidx = prev_id - 1, curr_id - 1
            distance = _periodic_distance(prev_frac[pidx], curr_frac[cidx], box_lengths)
            ratio = current_by_id[curr_id]["volume_A3"] / previous_by_id[prev_id]["volume_A3"]
            cost = 0.40 * (1.0 - iou) + 0.45 * min(distance / max_distance, 2.0) + 0.15 * abs(np.log(ratio))
            candidates[(prev_id, curr_id)] = (float(cost), distance, overlap_fraction)

        if previous and objects:
            previous_scaled = np.mod(prev_frac * box_lengths, box_lengths)
            current_scaled = np.mod(curr_frac * box_lengths, box_lengths)
            tree = cKDTree(previous_scaled, boxsize=box_lengths)
            neighbor_lists = tree.query_ball_point(current_scaled, r=max_distance)
            for curr_index, neighbors in enumerate(neighbor_lists):
                curr_id = curr_index + 1
                current_volume = current_by_id[curr_id]["volume_A3"]
                current_radius = current_by_id[curr_id]["equivalent_radius_A"]
                for prev_index in neighbors:
                    prev_id = int(prev_index) + 1
                    if (prev_id, curr_id) in candidates:
                        continue
                    previous_volume = previous_by_id[prev_id]["volume_A3"]
                    ratio = current_volume / previous_volume
                    if ratio < min_size_ratio or ratio > max_size_ratio:
                        continue
                    distance = _periodic_distance(prev_frac[prev_index], curr_frac[curr_index], box_lengths)
                    adaptive_limit = max(
                        max_distance,
                        radius_factor * (current_radius + previous_by_id[prev_id]["equivalent_radius_A"]),
                    )
                    if distance > adaptive_limit:
                        continue
                    cost = 0.40 + 0.45 * min(distance / adaptive_limit, 2.0) + 0.15 * abs(np.log(ratio))
                    candidates[(prev_id, curr_id)] = (float(cost), distance, 0.0)

        matched_previous: set[int] = set()
        matched_current: set[int] = set()
        matches: dict[int, tuple[int, float, float]] = {}
        for (prev_id, curr_id), (cost, distance, overlap_fraction) in sorted(
            candidates.items(), key=lambda item: (item[1][0], -item[1][2])
        ):
            if prev_id in matched_previous or curr_id in matched_current:
                continue
            if cost > 1.35 and overlap_fraction == 0.0:
                continue
            matched_previous.add(prev_id)
            matched_current.add(curr_id)
            matches[curr_id] = (prev_id, distance, overlap_fraction)

        significant_prev_to_curr: dict[int, list[int]] = {}
        significant_curr_to_prev: dict[int, list[int]] = {}
        for (prev_id, curr_id), intersection in overlaps.items():
            fraction = intersection / max(1, min(previous_counts[prev_id], current_counts[curr_id]))
            if fraction >= minimum_topology:
                significant_prev_to_curr.setdefault(prev_id, []).append(curr_id)
                significant_curr_to_prev.setdefault(curr_id, []).append(prev_id)

        for curr_id, obj in current_by_id.items():
            if curr_id in matches:
                prev_id = matches[curr_id][0]
                obj["track_id"] = int(previous_by_id[prev_id]["track_id"])
            else:
                obj["track_id"] = self._new_track()

        events: list[dict] = []
        growth_threshold = float(self.config.get("growth_relative_threshold", 0.05))
        for curr_id, obj in current_by_id.items():
            if curr_id not in matches:
                parent_ids = significant_curr_to_prev.get(curr_id, [])
                events.append({
                    "event_type": "appearance",
                    "track_id": obj["track_id"],
                    "void_id": curr_id,
                    "related_track_ids": ";".join(str(previous_by_id[p]["track_id"]) for p in parent_ids),
                    "related_void_ids": ";".join(map(str, parent_ids)),
                    "volume_before_A3": 0.0,
                    "volume_after_A3": obj["volume_A3"],
                    "volume_ratio": float("nan"),
                    "centroid_distance_A": float("nan"),
                    "overlap_fraction": 0.0,
                    "reason": "split_child" if parent_ids else "new_nucleation_candidate",
                })
                continue
            prev_id, distance, overlap_fraction = matches[curr_id]
            prev_obj = previous_by_id[prev_id]
            ratio = obj["volume_A3"] / prev_obj["volume_A3"]
            relative = ratio - 1.0
            event_type = "growth" if relative > growth_threshold else "shrinkage" if relative < -growth_threshold else "persistence"
            events.append({
                "event_type": event_type,
                "track_id": obj["track_id"],
                "void_id": curr_id,
                "related_track_ids": "",
                "related_void_ids": str(prev_id),
                "volume_before_A3": prev_obj["volume_A3"],
                "volume_after_A3": obj["volume_A3"],
                "volume_ratio": ratio,
                "centroid_distance_A": distance,
                "overlap_fraction": overlap_fraction,
                "reason": "matched_periodic_overlap_distance_size",
            })

        for curr_id, parent_ids in significant_curr_to_prev.items():
            if len(parent_ids) < 2:
                continue
            obj = current_by_id[curr_id]
            events.append({
                "event_type": "merge",
                "track_id": obj["track_id"],
                "void_id": curr_id,
                "related_track_ids": ";".join(str(previous_by_id[p]["track_id"]) for p in parent_ids),
                "related_void_ids": ";".join(map(str, parent_ids)),
                "volume_before_A3": sum(previous_by_id[p]["volume_A3"] for p in parent_ids),
                "volume_after_A3": obj["volume_A3"],
                "volume_ratio": obj["volume_A3"] / sum(previous_by_id[p]["volume_A3"] for p in parent_ids),
                "centroid_distance_A": float("nan"),
                "overlap_fraction": float("nan"),
                "reason": "multiple_significant_parents",
            })

        for prev_id, child_ids in significant_prev_to_curr.items():
            if len(child_ids) < 2:
                continue
            prev_obj = previous_by_id[prev_id]
            events.append({
                "event_type": "split",
                "track_id": prev_obj["track_id"],
                "void_id": prev_id,
                "related_track_ids": ";".join(str(current_by_id[c]["track_id"]) for c in child_ids),
                "related_void_ids": ";".join(map(str, child_ids)),
                "volume_before_A3": prev_obj["volume_A3"],
                "volume_after_A3": sum(current_by_id[c]["volume_A3"] for c in child_ids),
                "volume_ratio": sum(current_by_id[c]["volume_A3"] for c in child_ids) / prev_obj["volume_A3"],
                "centroid_distance_A": float("nan"),
                "overlap_fraction": float("nan"),
                "reason": "multiple_significant_children",
            })

        for prev_id, prev_obj in previous_by_id.items():
            if prev_id in matched_previous:
                continue
            merged_into = [curr for curr, parents in significant_curr_to_prev.items() if prev_id in parents]
            events.append({
                "event_type": "disappearance",
                "track_id": prev_obj["track_id"],
                "void_id": prev_id,
                "related_track_ids": ";".join(str(current_by_id[c]["track_id"]) for c in merged_into),
                "related_void_ids": ";".join(map(str, merged_into)),
                "volume_before_A3": prev_obj["volume_A3"],
                "volume_after_A3": 0.0,
                "volume_ratio": 0.0,
                "centroid_distance_A": float("nan"),
                "overlap_fraction": 0.0,
                "reason": "merged" if merged_into else "no_valid_successor",
            })

        self.state.previous_labels = labels.copy()
        self.state.previous_objects = objects
        self.state.previous_frame_index = frame_index
        self.state.previous_time_ns = time_ns
        return events


def attach_event_context(events: Iterable[dict], condition: str, frame_index: int, time_ns: float) -> list[dict]:
    output = []
    for event in events:
        output.append({"condition": condition, "frame_index": frame_index, "time_ns": time_ns, **event})
    return output

