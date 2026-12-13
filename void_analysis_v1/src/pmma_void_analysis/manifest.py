from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .config import EXPECTED_DEVELOPMENT_CONDITIONS, FINAL_TEST_CONDITIONS


CONDITION_RE = re.compile(r"^MD_(?P<T>\d+)K_(?P<stress>\d+(?:\.\d+)?)MPa$")


@dataclass
class ConditionInput:
    condition: str
    role: str
    T_K: float
    sigma_MPa: float
    t12_ns: float
    t23_ns: float
    tc_ns: float
    trajectory: str = ""
    thermo: str = ""
    lammps_input: str = ""
    structure_input: str = ""
    force_field: str = ""
    dump_every_steps: int | None = None
    timestep_fs: float | None = None
    status: str = "missing_input"
    missing_kinds: str = ""


def _rg_files(root: Path, temperature_dirs: Iterable[str]) -> list[Path]:
    command = ["rg", "--files", *temperature_dirs]
    result = subprocess.run(command, cwd=root, check=True, capture_output=True, text=True)
    return [(root / line.strip()).resolve() for line in result.stdout.splitlines() if line.strip()]


def _parse_variables(input_path: Path) -> tuple[dict[str, str], float | None, int | None]:
    variables: dict[str, str] = {}
    timestep_fs: float | None = None
    dump_every: int | None = None
    for raw in input_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if fields[0] == "variable" and len(fields) >= 4 and fields[2] in {"index", "string"}:
            variables[fields[1]] = fields[3]
        elif fields[0] == "timestep" and len(fields) >= 2:
            timestep_fs = float(fields[1])
        elif fields[0] == "dump" and len(fields) >= 5:
            token = fields[4]
            match = re.fullmatch(r"\$\{(.+?)\}", token)
            if match and match.group(1) in variables:
                token = variables[match.group(1)]
            try:
                dump_every = int(float(token))
            except ValueError:
                pass
    return variables, timestep_fs, dump_every


def _resolve_declared_or_search(
    declared: str | None,
    input_path: Path,
    files: list[Path],
    temperature_dir: Path,
) -> Path | None:
    if declared:
        declared = declared.strip("\"'")
        direct = (input_path.parent / declared).resolve()
        if direct.is_file():
            return direct
        basename = Path(declared).name.lower()
        matches = [p for p in files if p.name.lower() == basename and temperature_dir in p.parents]
        if matches:
            return sorted(matches, key=lambda p: (len(p.parts), str(p)))[0]
    return None


def _exact_condition_file(path: Path, T: str, stress: str) -> bool:
    escaped = re.escape(f"_{T}K_z_{stress}MPa")
    return re.search(escaped + r"(?:_|\.|$)", path.name, flags=re.IGNORECASE) is not None


def _select_run_group(candidates: list[Path]) -> tuple[Path | None, Path | None, Path | None, float | None, int | None]:
    trajectories = [p for p in candidates if p.name.lower().endswith(".lammpstrj")]
    scored: list[tuple[int, int, Path, Path | None, Path | None, float | None]] = []
    for traj in trajectories:
        stem = traj.stem
        thermos = [p for p in candidates if p.parent == traj.parent and p.name.lower().endswith("_creep.dat")]
        inputs = [p for p in candidates if p.parent == traj.parent and p.suffix.lower() == ".in"]
        thermo = next((p for p in thermos if p.stem.startswith(stem)), thermos[0] if len(thermos) == 1 else None)
        inp = next((p for p in inputs if stem.lower().replace("creep_", "") in p.stem.lower()), inputs[0] if len(inputs) == 1 else None)
        timestep = None
        dump_every = None
        if inp:
            _, timestep, dump_every = _parse_variables(inp)
        score_dump = dump_every if dump_every is not None else 10**12
        completeness = int(thermo is None) + int(inp is None)
        scored.append((completeness, score_dump, traj, thermo, inp, timestep))
    if not scored:
        return None, None, None, None, None
    completeness, dump_every, traj, thermo, inp, timestep = min(scored, key=lambda x: (x[0], x[1], str(x[2])))
    return traj, thermo, inp, timestep, None if dump_every == 10**12 else dump_every


def build_manifest(root: Path, fit_csv: Path, output_dir: Path) -> list[ConditionInput]:
    with fit_csv.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    dev_rows = [row for row in rows if row.get("role") == "development"]
    dev_names = tuple(row["condition"] for row in dev_rows)
    if set(dev_names) != set(EXPECTED_DEVELOPMENT_CONDITIONS) or len(dev_names) != 21:
        raise ValueError(f"Expected exactly the declared 21 development conditions, got {dev_names}")
    if set(dev_names) & FINAL_TEST_CONDITIONS:
        raise RuntimeError("Development selection overlaps the forbidden final-test set")

    temperature_dirs = sorted({f"{int(float(row['T_K']))}Ktensile" for row in dev_rows})
    all_files = _rg_files(root, temperature_dirs)
    manifest: list[ConditionInput] = []
    for row in dev_rows:
        condition = row["condition"]
        match = CONDITION_RE.match(condition)
        if not match:
            raise ValueError(f"Malformed condition: {condition}")
        T, stress = match.group("T"), match.group("stress")
        temperature_dir = (root / f"{T}Ktensile").resolve()
        candidates = [p for p in all_files if temperature_dir in p.parents and _exact_condition_file(p, T, stress)]
        traj, thermo, inp, timestep, dump_every = _select_run_group(candidates)

        structure: Path | None = None
        force_field: Path | None = None
        if inp:
            variables, parsed_timestep, parsed_dump = _parse_variables(inp)
            timestep = parsed_timestep
            dump_every = parsed_dump
            structure = _resolve_declared_or_search(
                variables.get("restart_in") or variables.get("data_in"), inp, all_files, temperature_dir
            )
            force_field = _resolve_declared_or_search(variables.get("ff_file"), inp, all_files, temperature_dir)
        if structure is None:
            generic = [
                p for p in all_files
                if temperature_dir in p.parents
                and (p.name.lower().startswith("restart.equil_") or p.name.lower().startswith("equil_"))
                and (p.suffix.lower() == ".data" or p.name.lower().startswith("restart."))
            ]
            structure = sorted(generic, key=lambda p: (len(p.parts), str(p)))[0] if generic else None
        if force_field is None:
            ff = [p for p in all_files if temperature_dir in p.parents and p.name.lower() == "ff_params.inc"]
            force_field = sorted(ff, key=lambda p: (len(p.parts), str(p)))[0] if ff else None

        paths = {
            "trajectory": traj,
            "thermo": thermo,
            "lammps_input": inp,
            "structure_input": structure,
            "force_field": force_field,
        }
        missing = [kind for kind, path in paths.items() if path is None or not path.is_file()]
        item = ConditionInput(
            condition=condition,
            role="development",
            T_K=float(row["T_K"]),
            sigma_MPa=float(row["sigma_MPa"]),
            t12_ns=float(row["pred_t12_ns"]),
            t23_ns=float(row["pred_t23_ns"]),
            tc_ns=float(row["pred_tc_ns"]),
            trajectory=str(traj) if traj else "",
            thermo=str(thermo) if thermo else "",
            lammps_input=str(inp) if inp else "",
            structure_input=str(structure) if structure else "",
            force_field=str(force_field) if force_field else "",
            dump_every_steps=dump_every,
            timestep_fs=timestep,
            status="ready" if not missing else "missing_input",
            missing_kinds=";".join(missing),
        )
        manifest.append(item)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = output_dir / "condition_input_manifest.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(manifest[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(item) for item in manifest)
    (output_dir / "manifest.json").write_text(
        json.dumps([asdict(item) for item in manifest], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


PAIR_COEFF_RE = re.compile(
    r"^\s*pair_coeff\s+(\d+)\s+(\d+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)(?:\s*#\s*(.*))?$"
)


def parse_force_field_radii(manifest: list[ConditionInput], output_dir: Path, radius_ratio: float) -> list[dict]:
    rows: list[dict] = []
    for item in manifest:
        if item.status != "ready":
            continue
        path = Path(item.force_field)
        mapped: dict[int, tuple[float, float, str]] = {}
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = PAIR_COEFF_RE.match(line)
            if match and match.group(1) == match.group(2):
                atom_type = int(match.group(1))
                mapped[atom_type] = (float(match.group(3)), float(match.group(4)), match.group(5) or "")
        if not mapped:
            raise ValueError(f"No same-type LJ pair_coeff sigma values found in {path}")
        expected = set(range(1, max(mapped) + 1))
        if set(mapped) != expected:
            raise ValueError(f"Incomplete atom type mapping in {path}: {sorted(mapped)}")
        for atom_type, (epsilon, sigma, comment) in sorted(mapped.items()):
            rows.append(
                {
                    "condition": item.condition,
                    "force_field": str(path),
                    "atom_type": atom_type,
                    "lj_epsilon_kcal_mol": epsilon,
                    "lj_sigma_A": sigma,
                    "exclusion_radius_ratio": radius_ratio,
                    "atom_exclusion_radius_A": sigma * radius_ratio,
                    "mapping_basis": "same-type pair_coeff sigma times frozen exclusion-radius ratio",
                    "description": comment.strip(),
                }
            )
    out = output_dir / "atom_type_radius_mapping.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_input_hashes(manifest: list[ConditionInput], output_dir: Path) -> Path:
    rows: list[dict] = []
    seen: set[Path] = set()
    for item in manifest:
        for kind in ("trajectory", "thermo", "lammps_input", "structure_input", "force_field"):
            value = getattr(item, kind)
            if not value:
                continue
            path = Path(value)
            if path in seen:
                continue
            seen.add(path)
            stat = path.stat()
            rows.append(
                {
                    "input_kind": kind,
                    "path": str(path),
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "sha256": sha256_file(path),
                }
            )
    out = output_dir / "input_file_hashes.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out

