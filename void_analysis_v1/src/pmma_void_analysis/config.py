from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = Path(
    os.environ.get("PMMA_VOID_OUTPUT_ROOT", str(PROJECT_ROOT / "void_analysis_v1"))
).resolve()
PARAMETER_CSV = (
    PROJECT_ROOT
    / "machinelearningv03"
    / "outputs"
    / "md_three_stage_constitutive_feasibility_v2_unified_tc_0413"
    / "fitted_parameters.csv"
)


FINAL_TEST_CONDITIONS = frozenset(
    {
        "MD_293K_175MPa",
        "MD_313K_168MPa",
        "MD_333K_160MPa",
        "MD_343K_155MPa",
        "MD_353K_160MPa",
        "MD_373K_135MPa",
    }
)

EXPECTED_DEVELOPMENT_CONDITIONS = (
    "MD_293K_165MPa", "MD_293K_170MPa", "MD_293K_180MPa",
    "MD_313K_165MPa", "MD_313K_171MPa",
    "MD_333K_150MPa", "MD_333K_155MPa", "MD_333K_165MPa",
    "MD_343K_145MPa", "MD_343K_150MPa", "MD_343K_152.5MPa",
    "MD_343K_157.5MPa", "MD_343K_160MPa", "MD_343K_165MPa",
    "MD_353K_150MPa", "MD_353K_155MPa", "MD_353K_165MPa",
    "MD_373K_130MPa", "MD_373K_140MPa", "MD_373K_150MPa",
    "MD_373K_165MPa",
)

# Backward-compatible set aliases used by the independent validation helpers.
EXPECTED_DEVELOPMENT = frozenset(EXPECTED_DEVELOPMENT_CONDITIONS)
FIXED_HOLDOUT = FINAL_TEST_CONDITIONS


DEFAULT_CONFIG: dict[str, Any] = {
    "schema_version": 1,
    "method": "periodic_type_radius_voxel_probe",
    "authoritative_damage_measure": "mean_of_2d_z_normal_slices",
    "constitutive_parameter_fitting": False,
    "temperature_multiplier_model": False,
    "radius_definition": {
        "formula": "atom_exclusion_radius_A = lj_sigma_A * exclusion_radius_ratio",
        "exclusion_radius_ratio": 0.5,
        "physical_basis": (
            "Half of the same-type Lennard-Jones sigma is used as the atom-centred "
            "exclusion radius; sigma is the zero-crossing separation of the LJ pair "
            "potential. A separate probe radius tests accessible free volume."
        ),
    },
    "voxel_size_A": 1.5,
    "probe_radius_A": 0.5,
    "connectivity_3d": 6,
    "connectivity_2d": 4,
    "minimum_void_volume_A3": 27.0,
    "slice_count": 32,
    "frame_stride": 1,
    "preserve_critical_frames": True,
    "critical_times": ["start", "t12", "t23", "0.95tc", "tc"],
    "tracking": {
        "minimum_overlap_fraction": 0.08,
        "maximum_centroid_distance_A": 8.0,
        "centroid_radius_factor": 2.5,
        "minimum_size_ratio": 0.15,
        "maximum_size_ratio": 6.67,
    },
    "sensitivity": {
        "design": "one_factor_at_a_time_on_all_development_conditions_critical_frames",
        "voxel_size_A": [1.25, 1.5, 1.75],
        "probe_radius_A": [0.35, 0.5, 0.65],
        "minimum_void_volume_A3": [8.0, 27.0, 64.0],
        "slice_count": [16, 32, 64],
    },
    "intermediate_format": "parquet_per_frame_and_compressed_npz_restart_state",
}


def write_default_config(output_dir: Path, overwrite: bool = False) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "analysis_config.json"
    if overwrite or not path.exists():
        path.write_text(json.dumps(DEFAULT_CONFIG, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("temperature_multiplier_model") is not False:
        raise ValueError("temperature_multiplier_model must be false: this code only measures voids")
    if config.get("constitutive_parameter_fitting") is not False:
        raise ValueError("constitutive_parameter_fitting must be false: this code only measures voids")
    return config
