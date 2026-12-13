# Void detection

This package finds voids in periodic LAMMPS frames.

- `voxel.py`: voxel grid, atomic exclusion radii, periodic connected domains and void statistics
- `tracking.py`: matching of void domains between frames
- `lammps.py`, `forcefield.py`: trajectory reader and Lennard-Jones radii
- `pipeline.py`, `manifest.py`, `cli.py`: processing of complete trajectories and the parameter sensitivity test
- `frozen_void_detection_config.json`: settings used in the paper and results of the sensitivity test

Test the algorithm without a trajectory, from the repository root:

```bash
PYTHONPATH=void_analysis_v1/src python -m pytest void_analysis_v1/tests
```

`figure_scripts/void_snapshots.py` shows how to analyse single frames. Processing complete trajectories also needs a table of conditions and stage times (`PARAMETER_CSV` in `config.py`), which is not stored here.
