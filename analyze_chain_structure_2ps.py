#!/usr/bin/env python3
"""Analyze local density, backbone orientation, and backbone bond angles.

The script is tailored to orthogonal LAMMPS ``dump custom`` trajectories with
columns ``id mol type x y z``.  It streams frames through a memory map, so the
multi-GB trajectories are never loaded as a whole.

Definitions
-----------
* Local density: mass density in approximately 20 A cubic voxels, plus a
  40-slab profile along the tensile z direction.
* Chain orientation: second Legendre order parameter of main-chain bonds,
  P2 = (3 cos(theta)^2 - 1) / 2, relative to z.  PMMA main-chain bonds are
  identified as bond type 1 from the LAMMPS topology.
* Bond angle: angle formed by consecutive main-chain bonds.  The triplets are
  reconstructed from the bond-type-1 graph instead of selecting all force-
  field angles of a given type.
"""

from __future__ import annotations

import argparse
import csv
import io
import mmap
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import pyarrow.csv as pyarrow_csv
except ImportError:  # pragma: no cover - portable fallback for lean environments
    pyarrow_csv = None


AMU_A3_TO_G_CM3 = 1.66053906660
DEFAULT_TRAJECTORIES = {
    150: Path(
        "373Ktensile/creep150mpa2000buyizhen/"
        "creep_373K_z_150MPa_dump2000.lammpstrj"
    ),
    165: Path(
        "373Ktensile/creep165mpa2000buyizhen/"
        "creep_373K_z_165MPa_dump2000.lammpstrj"
    ),
}
DEFAULT_THERMO = {
    150: Path(
        "373Ktensile/creep150mpa2000buyizhen/"
        "creep_373K_z_150MPa_dump2000_creep.dat"
    ),
    165: Path(
        "373Ktensile/creep165mpa2000buyizhen/"
        "creep_373K_z_165MPa_dump2000_creep.dat"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--topology",
        type=Path,
        default=Path("373Ktensile/chiyu1ns/equil_373K_1ns.data"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("chain_structure_373K_150_165_2ps"),
    )
    parser.add_argument("--voxel-size", type=float, default=20.0)
    parser.add_argument("--z-bins", type=int, default=40)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args()


def section_bounds(mm: mmap.mmap, name: bytes, next_name: bytes) -> tuple[int, int]:
    start_marker = b"\n" + name + b"\n"
    end_marker = b"\n" + next_name + b"\n"
    marker_pos = mm.find(start_marker)
    if marker_pos < 0:
        raise ValueError(f"Topology section {name.decode()} not found")
    start = marker_pos + len(start_marker)
    while start < len(mm) and mm[start : start + 1] in (b"\r", b"\n", b" "):
        start += 1
    end = mm.find(end_marker, start)
    if end < 0:
        raise ValueError(f"End of topology section {name.decode()} not found")
    return start, end


def load_topology(path: Path) -> dict[str, np.ndarray | int | dict[int, float]]:
    """Load only masses and main-chain bonds from a LAMMPS data file."""
    with path.open("rb") as handle:
        mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        header = mm[: min(len(mm), 20000)].decode("ascii", errors="replace")
        atom_match = re.search(r"(?m)^\s*(\d+)\s+atoms\s*$", header)
        if atom_match is None:
            raise ValueError("Atom count not found in topology header")
        n_atoms = int(atom_match.group(1))

        masses_match = re.search(
            r"(?ms)^Masses(?:\s*#.*)?\s*\n\s*\n(.*?)\n\s*\nPair Coeffs", header
        )
        if masses_match is None:
            raise ValueError("Masses section not found in topology header")
        masses: dict[int, float] = {}
        for line in masses_match.group(1).splitlines():
            fields = line.split()
            if len(fields) >= 2:
                masses[int(fields[0])] = float(fields[1])

        start, end = section_bounds(mm, b"Bonds", b"Angles")
        bond_values = np.fromstring(mm[start:end], dtype=np.int64, sep=" ")
        mm.close()

    if bond_values.size % 4:
        raise ValueError(f"Malformed Bonds section: {bond_values.size} integer values")
    bond_table = bond_values.reshape(-1, 4)
    main_bonds = bond_table[bond_table[:, 1] == 1, 2:4].astype(np.int64) - 1
    if not len(main_bonds):
        raise ValueError("No bond-type-1 main-chain bonds found")

    degree = np.bincount(main_bonds.ravel(), minlength=n_atoms)
    if np.max(degree) > 2:
        raise ValueError("Bond type 1 is not a linear-chain graph (degree > 2)")
    adjacency = np.full((n_atoms, 2), -1, dtype=np.int64)
    fill = np.zeros(n_atoms, dtype=np.int8)
    for atom_a, atom_b in main_bonds:
        adjacency[atom_a, fill[atom_a]] = atom_b
        fill[atom_a] += 1
        adjacency[atom_b, fill[atom_b]] = atom_a
        fill[atom_b] += 1
    centers = np.flatnonzero(degree == 2)
    main_angles = np.column_stack((adjacency[centers, 0], centers, adjacency[centers, 1]))
    backbone_atoms = np.flatnonzero(degree > 0)
    endpoints = np.flatnonzero(degree == 1)

    return {
        "n_atoms": n_atoms,
        "masses": masses,
        "bonds": main_bonds,
        "angles": main_angles,
        "backbone_atoms": backbone_atoms,
        "endpoints": endpoints,
        "adjacency": adjacency,
    }


def ordered_chain_paths(
    molecule_ids: np.ndarray, endpoints: np.ndarray, adjacency: np.ndarray
) -> np.ndarray:
    """Walk every linear main chain from one endpoint to the other."""
    paths: list[np.ndarray] = []
    endpoint_mols = molecule_ids[endpoints]
    for mol in np.unique(endpoint_mols):
        ends = endpoints[endpoint_mols == mol]
        if len(ends) != 2:
            raise ValueError(f"Molecule {mol} has {len(ends)} backbone endpoints, expected 2")
        path: list[int] = [int(ends[0])]
        previous = -1
        current = int(ends[0])
        while current != int(ends[1]):
            candidates = adjacency[current]
            next_atoms = candidates[(candidates >= 0) & (candidates != previous)]
            if len(next_atoms) != 1:
                raise ValueError(f"Cannot continue linear chain for molecule {mol}")
            previous, current = current, int(next_atoms[0])
            path.append(current)
        paths.append(np.asarray(path, dtype=np.int64))
    lengths = {len(path) for path in paths}
    if len(lengths) != 1:
        raise ValueError(f"Backbone chain lengths differ: {sorted(lengths)}")
    return np.stack(paths)


def iter_dump(
    path: Path,
    stride: int = 1,
    max_frames: int | None = None,
    selected_steps: set[int] | None = None,
):
    """Yield parsed orthogonal LAMMPS dump frames using memory-mapped slices."""
    marker = b"ITEM: TIMESTEP"
    with path.open("rb") as handle:
        mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        position = mm.find(marker)
        raw_index = 0
        yielded = 0
        try:
            while position >= 0:
                mm.seek(position)
                if mm.readline().strip() != marker:
                    raise ValueError(f"Malformed timestep marker near byte {position}")
                step = int(mm.readline())
                if not mm.readline().startswith(b"ITEM: NUMBER OF ATOMS"):
                    raise ValueError(f"Missing atom-count header at step {step}")
                n_atoms = int(mm.readline())
                bounds_header = mm.readline().decode("ascii").split()
                if bounds_header[:3] != ["ITEM:", "BOX", "BOUNDS"]:
                    raise ValueError(f"Missing box-bounds header at step {step}")
                bounds = np.asarray(
                    [[float(x) for x in mm.readline().split()[:2]] for _ in range(3)],
                    dtype=np.float64,
                )
                atom_header = mm.readline().decode("ascii").split()
                columns = atom_header[2:]
                expected = ["id", "mol", "type", "x", "y", "z"]
                if columns != expected:
                    raise ValueError(f"Expected atom columns {expected}, got {columns}")
                atom_start = mm.tell()
                next_position = mm.find(marker, atom_start)
                atom_end = len(mm) if next_position < 0 else next_position

                if raw_index % stride == 0 and (
                    selected_steps is None or step in selected_steps
                ):
                    atom_block = mm[atom_start:atom_end]
                    if pyarrow_csv is not None:
                        table = pyarrow_csv.read_csv(
                            io.BytesIO(atom_block),
                            read_options=pyarrow_csv.ReadOptions(column_names=columns),
                            parse_options=pyarrow_csv.ParseOptions(delimiter=" "),
                        )
                        if table.num_rows != n_atoms or table.num_columns != len(columns):
                            raise ValueError(
                                f"Step {step}: expected {n_atoms} atom rows, got {table.shape}"
                            )
                        values = np.column_stack(
                            [table.column(name).to_numpy() for name in columns]
                        )
                    else:
                        values = np.fromstring(atom_block, dtype=np.float64, sep=" ")
                        expected_values = n_atoms * len(columns)
                        if values.size != expected_values:
                            raise ValueError(
                                f"Step {step}: expected {expected_values} atom values, got {values.size}"
                            )
                        values = values.reshape(n_atoms, len(columns))
                    yield step, bounds, values
                    yielded += 1
                    if max_frames is not None and yielded >= max_frames:
                        break
                raw_index += 1
                position = next_position
        finally:
            mm.close()


def minimum_image(vectors: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    return vectors - lengths * np.rint(vectors / lengths)


def append_profile_rows(
    rows: list[dict[str, float | int]],
    stress: int,
    step: int,
    time_ps: float,
    rho: np.ndarray,
    backbone_number_density: np.ndarray,
    p2: np.ndarray,
    angle_mean: np.ndarray,
) -> None:
    n_bins = len(rho)
    for index in range(n_bins):
        rows.append(
            {
                "stress_MPa": stress,
                "step": step,
                "time_ps": time_ps,
                "z_fraction": (index + 0.5) / n_bins,
                "mass_density_g_cm3": rho[index],
                "backbone_number_density_nm3": backbone_number_density[index],
                "backbone_P2": p2[index],
                "backbone_angle_mean_deg": angle_mean[index],
            }
        )


def analyze_frame(
    stress: int,
    step: int,
    bounds: np.ndarray,
    atom_table: np.ndarray,
    topology: dict,
    atom_masses: np.ndarray | None,
    molecule_ids: np.ndarray | None,
    chain_paths: np.ndarray | None,
    z_bins: int,
    voxel_size: float,
) -> tuple[dict, list[dict], list[dict], list[dict], np.ndarray, np.ndarray, np.ndarray]:
    n_atoms = int(topology["n_atoms"])
    atom_ids = atom_table[:, 0].astype(np.int64) - 1
    if len(atom_ids) != n_atoms or np.unique(atom_ids).size != n_atoms:
        raise ValueError(f"Step {step}: atom IDs are incomplete or duplicated")

    coordinates = np.empty((n_atoms, 3), dtype=np.float64)
    coordinates[atom_ids] = atom_table[:, 3:6]
    if atom_masses is None:
        atom_types = np.empty(n_atoms, dtype=np.int16)
        molecule_ids = np.empty(n_atoms, dtype=np.int32)
        atom_types[atom_ids] = atom_table[:, 2].astype(np.int16)
        molecule_ids[atom_ids] = atom_table[:, 1].astype(np.int32)
        mass_lookup = np.zeros(max(topology["masses"]) + 1, dtype=np.float64)
        for atom_type, mass in topology["masses"].items():
            mass_lookup[atom_type] = mass
        atom_masses = mass_lookup[atom_types]
        chain_paths = ordered_chain_paths(
            molecule_ids, topology["endpoints"], topology["adjacency"]
        )

    lo = bounds[:, 0]
    lengths = bounds[:, 1] - bounds[:, 0]
    volume = float(np.prod(lengths))
    fractions = ((coordinates - lo) / lengths) % 1.0

    bonds = topology["bonds"]
    bond_vectors = minimum_image(coordinates[bonds[:, 1]] - coordinates[bonds[:, 0]], lengths)
    bond_lengths = np.linalg.norm(bond_vectors, axis=1)
    valid_bonds = bond_lengths > 1.0e-12
    cos_z = np.divide(
        bond_vectors[:, 2],
        bond_lengths,
        out=np.zeros_like(bond_lengths),
        where=valid_bonds,
    )
    bond_p2 = 0.5 * (3.0 * cos_z**2 - 1.0)
    bond_midpoints = (coordinates[bonds[:, 0]] + 0.5 * bond_vectors - lo) / lengths
    bond_z_bin = np.minimum((bond_midpoints[:, 2] % 1.0 * z_bins).astype(int), z_bins - 1)

    angles = topology["angles"]
    v1 = minimum_image(coordinates[angles[:, 0]] - coordinates[angles[:, 1]], lengths)
    v2 = minimum_image(coordinates[angles[:, 2]] - coordinates[angles[:, 1]], lengths)
    norm1 = np.linalg.norm(v1, axis=1)
    norm2 = np.linalg.norm(v2, axis=1)
    angle_cos = np.divide(
        np.einsum("ij,ij->i", v1, v2),
        norm1 * norm2,
        out=np.zeros_like(norm1),
        where=(norm1 * norm2) > 1.0e-12,
    )
    backbone_angles = np.degrees(np.arccos(np.clip(angle_cos, -1.0, 1.0)))
    angle_z_bin = np.minimum((fractions[angles[:, 1], 2] * z_bins).astype(int), z_bins - 1)

    z_atom_bin = np.minimum((fractions[:, 2] * z_bins).astype(int), z_bins - 1)
    slab_volume = volume / z_bins
    slab_mass = np.bincount(z_atom_bin, weights=atom_masses, minlength=z_bins)
    slab_rho = slab_mass / slab_volume * AMU_A3_TO_G_CM3
    backbone_atoms = topology["backbone_atoms"]
    z_backbone_bin = np.minimum(
        (fractions[backbone_atoms, 2] * z_bins).astype(int), z_bins - 1
    )
    slab_backbone_density = (
        np.bincount(z_backbone_bin, minlength=z_bins) / slab_volume * 1000.0
    )
    p2_count = np.bincount(bond_z_bin, minlength=z_bins)
    slab_p2 = np.divide(
        np.bincount(bond_z_bin, weights=bond_p2, minlength=z_bins),
        p2_count,
        out=np.full(z_bins, np.nan),
        where=p2_count > 0,
    )
    angle_count = np.bincount(angle_z_bin, minlength=z_bins)
    slab_angle = np.divide(
        np.bincount(angle_z_bin, weights=backbone_angles, minlength=z_bins),
        angle_count,
        out=np.full(z_bins, np.nan),
        where=angle_count > 0,
    )

    voxel_counts = np.maximum(1, np.ceil(lengths / voxel_size).astype(int))
    voxel_indices = np.minimum((fractions * voxel_counts).astype(int), voxel_counts - 1)
    linear_voxel = (
        (voxel_indices[:, 0] * voxel_counts[1] + voxel_indices[:, 1])
        * voxel_counts[2]
        + voxel_indices[:, 2]
    )
    n_voxels = int(np.prod(voxel_counts))
    voxel_volume = volume / n_voxels
    voxel_rho = (
        np.bincount(linear_voxel, weights=atom_masses, minlength=n_voxels)
        / voxel_volume
        * AMU_A3_TO_G_CM3
    )

    ordered_vectors = minimum_image(
        coordinates[chain_paths[:, 1:]] - coordinates[chain_paths[:, :-1]], lengths
    )
    end_to_end = ordered_vectors.sum(axis=1)
    end_to_end_length = np.linalg.norm(end_to_end, axis=1)
    e2e_cos_z = np.divide(
        end_to_end[:, 2],
        end_to_end_length,
        out=np.zeros_like(end_to_end_length),
        where=end_to_end_length > 1.0e-12,
    )
    chain_p2 = 0.5 * (3.0 * e2e_cos_z**2 - 1.0)

    time_ps = step * 0.001
    quantiles = np.quantile(backbone_angles, [0.05, 0.25, 0.5, 0.75, 0.95])
    rho_quantiles = np.quantile(voxel_rho, [0.05, 0.25, 0.5, 0.75, 0.95])
    global_density = float(atom_masses.sum() / volume * AMU_A3_TO_G_CM3)
    metrics = {
        "stress_MPa": stress,
        "step": step,
        "time_ps": time_ps,
        "lx_A": lengths[0],
        "ly_A": lengths[1],
        "lz_A": lengths[2],
        "volume_A3": volume,
        "global_density_g_cm3": global_density,
        "voxel_size_target_A": voxel_size,
        "voxel_nx": voxel_counts[0],
        "voxel_ny": voxel_counts[1],
        "voxel_nz": voxel_counts[2],
        "voxel_density_mean_g_cm3": np.mean(voxel_rho),
        "voxel_density_std_g_cm3": np.std(voxel_rho),
        "voxel_density_cv": np.std(voxel_rho) / max(np.mean(voxel_rho), 1.0e-15),
        "voxel_density_q05_g_cm3": rho_quantiles[0],
        "voxel_density_q25_g_cm3": rho_quantiles[1],
        "voxel_density_median_g_cm3": rho_quantiles[2],
        "voxel_density_q75_g_cm3": rho_quantiles[3],
        "voxel_density_q95_g_cm3": rho_quantiles[4],
        "voxel_fraction_below_0p1": np.mean(voxel_rho < 0.1),
        "voxel_fraction_below_half_global": np.mean(voxel_rho < 0.5 * global_density),
        "backbone_P2": np.mean(bond_p2),
        "backbone_abs_cos_z": np.mean(np.abs(cos_z)),
        "chain_end_to_end_P2": np.mean(chain_p2),
        "chain_end_to_end_mean_A": np.mean(end_to_end_length),
        "chain_end_to_end_z_abs_mean_A": np.mean(np.abs(end_to_end[:, 2])),
        "backbone_bond_mean_A": np.mean(bond_lengths),
        "backbone_bond_q99_A": np.quantile(bond_lengths, 0.99),
        "backbone_bond_max_A": np.max(bond_lengths),
        "backbone_bond_fraction_gt_2A": np.mean(bond_lengths > 2.0),
        "backbone_angle_mean_deg": np.mean(backbone_angles),
        "backbone_angle_std_deg": np.std(backbone_angles),
        "backbone_angle_q05_deg": quantiles[0],
        "backbone_angle_q25_deg": quantiles[1],
        "backbone_angle_median_deg": quantiles[2],
        "backbone_angle_q75_deg": quantiles[3],
        "backbone_angle_q95_deg": quantiles[4],
    }

    profile_rows: list[dict] = []
    append_profile_rows(
        profile_rows,
        stress,
        step,
        time_ps,
        slab_rho,
        slab_backbone_density,
        slab_p2,
        slab_angle,
    )

    chain_rows = [
        {
            "stress_MPa": stress,
            "step": step,
            "time_ps": time_ps,
            "chain_index": i + 1,
            "molecule_id": int(molecule_ids[chain_paths[i, 0]]),
            "end_to_end_A": end_to_end_length[i],
            "end_to_end_abs_z_A": abs(end_to_end[i, 2]),
            "end_to_end_P2": chain_p2[i],
        }
        for i in range(len(chain_paths))
    ]

    angle_edges = np.linspace(0.0, 180.0, 91)
    angle_hist, _ = np.histogram(backbone_angles, bins=angle_edges, density=True)
    angle_rows = [
        {
            "stress_MPa": stress,
            "step": step,
            "time_ps": time_ps,
            "angle_center_deg": 0.5 * (angle_edges[i] + angle_edges[i + 1]),
            "probability_density_per_deg": angle_hist[i],
        }
        for i in range(len(angle_hist))
    ]
    return (
        metrics,
        profile_rows,
        chain_rows,
        angle_rows,
        atom_masses,
        molecule_ids,
        chain_paths,
    )


def load_thermo(path: Path) -> np.ndarray:
    return np.loadtxt(path, comments="#")


def add_thermo_columns(metrics: list[dict], stress: int, thermo_path: Path) -> None:
    data = load_thermo(thermo_path)
    steps = data[:, 0]
    condition_rows = [row for row in metrics if row["stress_MPa"] == stress]
    for row in condition_rows:
        step = row["step"]
        row["axial_strain"] = float(np.interp(step, steps, data[:, 2]))
        row["axial_stress_GPa"] = float(np.interp(step, steps, data[:, 3]))
        row["temperature_K"] = float(np.interp(step, steps, data[:, 4]))
        row["thermo_density_g_cm3"] = float(np.interp(step, steps, data[:, 11]))


def write_dict_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rows_by_stress(rows: list[dict], stress: int) -> list[dict]:
    return [row for row in rows if row["stress_MPa"] == stress]


def array(rows: list[dict], key: str) -> np.ndarray:
    return np.asarray([row[key] for row in rows], dtype=float)


def plot_time_series(metrics: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
    colors = {150: "#2878B5", 165: "#D95319"}
    for stress in (150, 165):
        rows = rows_by_stress(metrics, stress)
        t = array(rows, "time_ps")
        label = f"{stress} MPa"
        color = colors[stress]
        axes[0, 0].plot(t, array(rows, "global_density_g_cm3"), color=color, label=label)
        axes[0, 1].plot(t, array(rows, "voxel_fraction_below_0p1"), color=color)
        axes[1, 0].plot(t, array(rows, "backbone_P2"), color=color)
        axes[1, 0].plot(
            t,
            array(rows, "chain_end_to_end_P2"),
            color=color,
            linestyle="--",
            alpha=0.75,
        )
        q25 = array(rows, "backbone_angle_q25_deg")
        q75 = array(rows, "backbone_angle_q75_deg")
        axes[1, 1].plot(t, array(rows, "backbone_angle_median_deg"), color=color)
        axes[1, 1].fill_between(t, q25, q75, color=color, alpha=0.15)
        axes[2, 0].plot(t, array(rows, "axial_strain"), color=color)
        axes[2, 1].semilogy(
            t,
            np.maximum(array(rows, "backbone_bond_fraction_gt_2A"), 1.0e-8),
            color=color,
        )
    axes[0, 0].set_ylabel("Global density (g cm$^{-3}$)")
    axes[0, 1].set_ylabel("20 A voxel fraction, density < 0.1")
    axes[1, 0].set_ylabel("Orientation $P_2$")
    axes[1, 0].text(0.02, 0.92, "solid: bonds; dashed: end-to-end", transform=axes[1, 0].transAxes)
    axes[1, 1].set_ylabel("Backbone angle (deg)\nmedian and IQR")
    axes[2, 0].set_ylabel("Axial engineering strain")
    axes[2, 1].set_ylabel("Fraction backbone bonds > 2 A")
    axes[2, 0].set_xlabel("Time (ps)")
    axes[2, 1].set_xlabel("Time (ps)")
    axes[0, 0].legend(frameon=False)
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.suptitle("373 K PMMA: local density, chain orientation, and bond-angle response")
    fig.tight_layout()
    fig.savefig(output / "time_series_comparison.png", dpi=220)
    plt.close(fig)


def plot_heatmaps(profile_rows: list[dict], output: Path, z_bins: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True)
    density_image = None
    p2_image = None
    for column, stress in enumerate((150, 165)):
        rows = rows_by_stress(profile_rows, stress)
        times = np.unique(array(rows, "time_ps"))
        rho = array(rows, "mass_density_g_cm3").reshape(len(times), z_bins).T
        p2 = array(rows, "backbone_P2").reshape(len(times), z_bins).T
        extent = [times[0], times[-1], 0.0, 1.0]
        density_image = axes[0, column].imshow(
            rho,
            origin="lower",
            aspect="auto",
            extent=extent,
            vmin=0.0,
            vmax=1.5,
            cmap="magma",
            interpolation="nearest",
        )
        p2_image = axes[1, column].imshow(
            p2,
            origin="lower",
            aspect="auto",
            extent=extent,
            vmin=-0.2,
            vmax=1.0,
            cmap="coolwarm",
            interpolation="nearest",
        )
        axes[0, column].set_title(f"{stress} MPa")
        axes[1, column].set_xlabel("Time (ps)")
    axes[0, 0].set_ylabel("Fractional z")
    axes[1, 0].set_ylabel("Fractional z")
    density_cax = fig.add_axes([0.90, 0.55, 0.015, 0.32])
    p2_cax = fig.add_axes([0.90, 0.12, 0.015, 0.32])
    fig.colorbar(
        density_image,
        cax=density_cax,
        label="Slab density (g cm$^{-3}$)",
    )
    fig.colorbar(p2_image, cax=p2_cax, label="Backbone-bond $P_2$")
    fig.suptitle("Local z profiles (40 fractional slabs)")
    fig.subplots_adjust(
        left=0.08, right=0.87, bottom=0.09, top=0.90, wspace=0.12, hspace=0.20
    )
    fig.savefig(output / "local_z_density_orientation_heatmaps.png", dpi=220)
    plt.close(fig)


def select_matched_states(metrics: list[dict], targets: tuple[float, ...]) -> list[dict]:
    selected: list[dict] = []
    for stress in (150, 165):
        rows = rows_by_stress(metrics, stress)
        densities = array(rows, "global_density_g_cm3")
        for target in targets:
            index = int(np.argmin(np.abs(densities - target)))
            row = dict(rows[index])
            row["target_density_g_cm3"] = target
            selected.append(row)
    return selected


def plot_angle_distributions(
    angle_rows: list[dict], matched: list[dict], output: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    palette = plt.cm.viridis(np.linspace(0.05, 0.95, 4))
    for axis, stress in zip(axes, (150, 165)):
        states = [row for row in matched if row["stress_MPa"] == stress]
        stress_angles = rows_by_stress(angle_rows, stress)
        for color, state in zip(palette, states):
            rows = [row for row in stress_angles if row["step"] == state["step"]]
            axis.plot(
                array(rows, "angle_center_deg"),
                array(rows, "probability_density_per_deg"),
                color=color,
                label=(
                    f"rho={state['global_density_g_cm3']:.2f}, "
                    f"t={state['time_ps']:.0f} ps"
                ),
            )
        axis.axvline(112.7, color="0.3", linestyle=":", label="FF equilibrium 112.7 deg")
        axis.set_title(f"{stress} MPa")
        axis.set_xlabel("Consecutive-backbone angle (deg)")
        axis.set_xlim(70, 160)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Probability density (deg$^{-1}$)")
    fig.suptitle("Backbone bond-angle distributions at matched global densities")
    fig.tight_layout()
    fig.savefig(output / "backbone_angle_distributions.png", dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    print(f"Loading topology: {args.topology}", flush=True)
    topology = load_topology(args.topology)
    print(
        f"Topology: {topology['n_atoms']} atoms, {len(topology['bonds'])} backbone bonds, "
        f"{len(topology['angles'])} consecutive-backbone angles",
        flush=True,
    )

    metrics: list[dict] = []
    profile_rows: list[dict] = []
    chain_rows: list[dict] = []
    angle_rows: list[dict] = []

    for stress, trajectory in DEFAULT_TRAJECTORIES.items():
        atom_masses = None
        molecule_ids = None
        chain_paths = None
        condition_start = time.time()
        for frame_index, (step, bounds, atom_table) in enumerate(
            iter_dump(trajectory, stride=args.stride, max_frames=args.max_frames)
        ):
            (
                frame_metrics,
                frame_profiles,
                frame_chains,
                frame_angles,
                atom_masses,
                molecule_ids,
                chain_paths,
            ) = analyze_frame(
                stress,
                step,
                bounds,
                atom_table,
                topology,
                atom_masses,
                molecule_ids,
                chain_paths,
                args.z_bins,
                args.voxel_size,
            )
            metrics.append(frame_metrics)
            profile_rows.extend(frame_profiles)
            chain_rows.extend(frame_chains)
            angle_rows.extend(frame_angles)
            if frame_index == 0:
                print(
                    f"{stress} MPa: {len(chain_paths)} chains x {chain_paths.shape[1]} backbone atoms",
                    flush=True,
                )
            if frame_index % 10 == 0:
                print(
                    f"{stress} MPa: frame {frame_index + 1}, t={step * 0.001:.1f} ps, "
                    f"rho={frame_metrics['global_density_g_cm3']:.3f}, "
                    f"P2={frame_metrics['backbone_P2']:.3f}",
                    flush=True,
                )
        add_thermo_columns(metrics, stress, DEFAULT_THERMO[stress])
        print(
            f"{stress} MPa complete in {time.time() - condition_start:.1f} s",
            flush=True,
        )

    write_dict_csv(args.output / "frame_metrics.csv", metrics)
    write_dict_csv(args.output / "z_profiles.csv", profile_rows)
    write_dict_csv(args.output / "per_chain_metrics.csv", chain_rows)
    write_dict_csv(args.output / "angle_histograms.csv", angle_rows)
    matched = select_matched_states(metrics, (1.0, 0.8, 0.5, 0.2))
    write_dict_csv(args.output / "matched_density_states.csv", matched)
    plot_time_series(metrics, args.output)
    plot_heatmaps(profile_rows, args.output, args.z_bins)
    plot_angle_distributions(angle_rows, matched, args.output)

    run_metadata = [
        {"key": "topology", "value": str(args.topology)},
        {"key": "voxel_target_size_A", "value": args.voxel_size},
        {"key": "z_bins", "value": args.z_bins},
        {"key": "trajectory_stride", "value": args.stride},
        {"key": "frames_150MPa", "value": len(rows_by_stress(metrics, 150))},
        {"key": "frames_165MPa", "value": len(rows_by_stress(metrics, 165))},
        {"key": "elapsed_seconds", "value": time.time() - start_time},
    ]
    write_dict_csv(args.output / "run_metadata.csv", run_metadata)
    print(f"All outputs written to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise
