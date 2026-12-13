from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


MARKER = b"ITEM: TIMESTEP"


@dataclass
class TrajectoryFrame:
    frame_index: int
    timestep: int
    atom_count: int
    bounds: np.ndarray
    types: np.ndarray
    positions: np.ndarray
    columns: tuple[str, ...]

    @property
    def lengths(self) -> np.ndarray:
        return self.bounds[:, 1] - self.bounds[:, 0]


def build_trajectory_index(trajectory: Path, index_path: Path, chunk_size: int = 32 * 1024 * 1024) -> dict:
    stat = trajectory.stat()
    if index_path.is_file():
        cached = json.loads(index_path.read_text(encoding="utf-8"))
        if cached.get("size_bytes") == stat.st_size and cached.get("mtime_ns") == stat.st_mtime_ns:
            return cached

    offsets: list[int] = []
    carry = b""
    bytes_read = 0
    with trajectory.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            data = carry + chunk
            origin = bytes_read - len(carry)
            start = 0
            while True:
                found = data.find(MARKER, start)
                if found < 0:
                    break
                absolute = origin + found
                if absolute == 0 or (found > 0 and data[found - 1] in (10, 13)):
                    offsets.append(absolute)
                start = found + len(MARKER)
            bytes_read += len(chunk)
            carry = data[-(len(MARKER) + 2):]
    offsets = sorted(set(offsets))

    frames: list[dict] = []
    with trajectory.open("rb") as handle:
        for frame_index, offset in enumerate(offsets):
            handle.seek(offset)
            if handle.readline().strip() != MARKER:
                raise ValueError(f"Invalid frame marker at byte {offset} in {trajectory}")
            timestep = int(handle.readline())
            frames.append({"frame_index": frame_index, "offset": offset, "timestep": timestep})
    result = {
        "trajectory": str(trajectory.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "frame_count": len(frames),
        "frames": frames,
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    return result


def read_frame(trajectory: Path, index: dict, frame_index: int) -> TrajectoryFrame:
    record = index["frames"][frame_index]
    with trajectory.open("rb") as handle:
        handle.seek(record["offset"])
        if handle.readline().strip() != MARKER:
            raise ValueError(f"Frame {frame_index} marker mismatch")
        timestep = int(handle.readline())
        if handle.readline().strip() != b"ITEM: NUMBER OF ATOMS":
            raise ValueError(f"Frame {frame_index} lacks atom-count header")
        atom_count = int(handle.readline())
        box_header = handle.readline().decode("ascii", errors="strict").strip().split()
        if box_header[:3] != ["ITEM:", "BOX", "BOUNDS"]:
            raise ValueError(f"Frame {frame_index} lacks box header")
        if any(token in {"xy", "xz", "yz"} for token in box_header[3:]):
            raise NotImplementedError("Triclinic boxes are not present in the declared data and are rejected explicitly")
        bounds = np.empty((3, 2), dtype=np.float64)
        for axis in range(3):
            values = handle.readline().split()
            if len(values) < 2:
                raise ValueError(f"Malformed box bound in frame {frame_index}")
            bounds[axis] = (float(values[0]), float(values[1]))
        atom_header = handle.readline().decode("ascii", errors="strict").strip().split()
        if atom_header[:2] != ["ITEM:", "ATOMS"]:
            raise ValueError(f"Frame {frame_index} lacks atom table header")
        columns = tuple(atom_header[2:])
        required = ("type", "x", "y", "z")
        if not all(name in columns for name in required):
            raise ValueError(f"Frame columns {columns} do not contain {required}")
        usecols = tuple(columns.index(name) for name in required)
        table = np.loadtxt(handle, dtype=np.float32, usecols=usecols, max_rows=atom_count)
    if table.shape != (atom_count, 4):
        raise EOFError(f"Frame {frame_index} is truncated: expected {atom_count} atoms, got {table.shape}")
    types = table[:, 0].astype(np.uint8, copy=True)
    positions = np.ascontiguousarray(table[:, 1:4], dtype=np.float32)
    del table
    return TrajectoryFrame(frame_index, timestep, atom_count, bounds, types, positions, columns)


def select_critical_frame_indices(index: dict, timestep_fs: float, t12_ns: float, t23_ns: float, tc_ns: float) -> list[int]:
    steps = np.asarray([row["timestep"] for row in index["frames"]], dtype=np.int64)
    times_ns = steps.astype(np.float64) * timestep_fs / 1.0e6
    targets = (0.0, t12_ns, t23_ns, 0.95 * tc_ns, tc_ns)
    chosen = {int(np.argmin(np.abs(times_ns - target))) for target in targets}
    return sorted(chosen)


def select_full_frame_indices(
    index: dict,
    stride: int,
    timestep_fs: float,
    t12_ns: float,
    t23_ns: float,
    tc_ns: float,
) -> list[int]:
    if stride < 1:
        raise ValueError("Frame stride must be at least one")
    steps = np.asarray([row["timestep"] for row in index["frames"]], dtype=np.int64)
    times_ns = steps.astype(np.float64) * timestep_fs / 1.0e6
    tc_frame = int(np.argmin(np.abs(times_ns - tc_ns)))
    # The fitted tc is the end of the three-stage creep evidence window. Some
    # raw trajectories continue into catastrophic post-tc box expansion; those
    # frames are outside this extraction scope and can create physically
    # meaningless, extremely large grids.
    chosen = set(range(0, tc_frame + 1, stride))
    chosen.update(select_critical_frame_indices(index, timestep_fs, t12_ns, t23_ns, tc_ns))
    chosen.add(tc_frame)
    return sorted(chosen)
