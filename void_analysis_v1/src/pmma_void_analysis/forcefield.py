from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

from .config import OUTPUT_ROOT


PAIR_COEFF_RE = re.compile(
    r"^\s*pair_coeff\s+(\d+)\s+(\d+)\s+"
    r"([-+0-9.eE]+)\s+([-+0-9.eE]+)(?:\s*#\s*(.*))?$"
)


def parse_lj_self_sigmas(path: Path) -> dict[int, dict]:
    mapping: dict[int, dict] = {}
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = PAIR_COEFF_RE.match(line)
            if not match:
                continue
            first, second = int(match.group(1)), int(match.group(2))
            if first != second:
                continue
            mapping[first] = {
                "epsilon_kcal_mol": float(match.group(3)),
                "sigma_A": float(match.group(4)),
                "description": (match.group(5) or "").strip(),
            }
    if not mapping:
        raise ValueError(f"No LJ self pair_coeff terms found in {path}")
    return mapping


def radius_table(mapping: dict[int, dict], radius_scale: float = 1.0) -> np.ndarray:
    table = np.zeros(max(mapping) + 1, dtype=np.float64)
    for atom_type, values in mapping.items():
        table[atom_type] = 0.5 * values["sigma_A"] * radius_scale
    return table


def validate_atom_types(atom_types: np.ndarray, mapping: dict[int, dict]) -> list[int]:
    observed = {int(value) for value in np.unique(atom_types)}
    return sorted(observed - set(mapping))


def write_radius_mapping(
    condition_records: list[dict],
    radius_scale: float,
    probe_radius_A: float,
    output_path: Path | None = None,
) -> list[dict]:
    output_path = output_path or OUTPUT_ROOT / "atom_type_radius_mapping.csv"
    rows: list[dict] = []
    for condition in condition_records:
        force_field = Path(condition["force_field_path"])
        mapping = parse_lj_self_sigmas(force_field)
        missing = set(condition.get("observed_atom_types", [])) - set(mapping)
        for atom_type, values in sorted(mapping.items()):
            base = 0.5 * values["sigma_A"]
            rows.append({
                "condition": condition["condition"],
                "force_field_path": str(force_field.resolve()),
                "atom_type": atom_type,
                "description": values["description"],
                "epsilon_kcal_mol": values["epsilon_kcal_mol"],
                "sigma_A": values["sigma_A"],
                "base_exclusion_radius_A": base,
                "radius_definition": "sigma/2",
                "radius_scale": radius_scale,
                "scaled_atom_radius_A": base * radius_scale,
                "probe_radius_A": probe_radius_A,
                "effective_center_exclusion_radius_A": base * radius_scale + probe_radius_A,
                "observed_in_first_frame": atom_type in set(condition.get("observed_atom_types", [])),
                "all_observed_types_mapped": not missing,
                "missing_observed_types": ";".join(map(str, sorted(missing))),
            })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows

