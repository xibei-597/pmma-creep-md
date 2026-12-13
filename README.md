# MD simulations and analysis of tensile creep in glassy PMMA

LAMMPS inputs, force-field parameters, processed data and Python analysis code for the paper:

> **Scale-dependent geometric contributions to molecular extension during tensile creep of glassy PMMA: insight from molecular dynamics**
> Yaqiang Jia, Jinchang Liu, Tong Xia, Shengyao Xu, Zhenyu Yang, Zixing Lu
> Submitted to *Computational Materials Science*. DOI: `[TO BE ADDED]`

The model contains 50 PMMA chains of 1,000 repeat units each (750,000 atoms). Creep was simulated at 28 temperature–stress combinations (293–373 K, 130–180 MPa). The molecular analysis tracks all 50 chains and 1,000 fixed backbone segments.

## Repository structure

```text
.
├── paper_data/                           Steady-state creep rates plotted in Fig. 3
├── figure_data/                          Data for Figs. 4–7, 9, 10 and Tables 4, 5
├── figure_scripts/                       Post-processing for the same figures and tables
├── relax/                                600 K compression, pressure release and relaxation
├── 533k/                                 Cooling to 533 K and equilibration
├── Tg/                                   First cooling run, 533 → 253 K
├── 293Ktensile/ ... 373Ktensile/         Equilibration and creep runs, one folder per temperature
│                                         (293Ktensile/ also holds the tensile test)
├── type_i_ii_md_mechanism_v1/            Creep strain and creep-rate processing
├── oplsaa_creep_instability_analysis/    Helper functions for the reference-time analysis
├── raw_joint_stage_2ps_v2/               Reference times of the six 2 ps trajectories
├── void_analysis_v1/                     Periodic voxel-based void detection
├── backbone_local_mechanism_steps12_v1/  Backbone geometry kernels
├── sidegroup_motion_step3_v1/            Side-group geometry and atom map
├── atomic_environment_step4_v1/          Nonaffine-motion and contact kernels
├── cross_condition_mechanism_step5_v1/   Condition registry and equal-strain protocol
├── single_chain_373K_150MPa_mol2/        Extraction of one chain from the trajectory
└── all50_chain_research_v1/              Main analysis of all 50 chains
    ├── shared/                           Trajectory reader and atom/chain/segment identities
    ├── steps12/                          Backbone geometry and Shapley decomposition
    ├── step3/                            Side-group activity
    ├── step4/                            Nonaffine motion, contact retention and voids
    └── step5/                            Whole chains and comparison across conditions
```

Folder names are kept as they were during the study because the scripts refer to them. `creeo150mpa` is the 333 K, 150 MPa run. The suffix `2000buyizhen` marks runs that saved a frame every 2,000 steps (2 ps); the other runs saved every 50 ps.

## Software

| Component | Version used |
|---|---|
| LAMMPS | 19 Nov 2024, MPI build with the `KSPACE` and `MOLECULE` packages |
| Python | 3.13 |
| NumPy / SciPy / pandas | 2.1.3 / 1.15.3 / 2.2.3 |
| Numba | 0.61.0 |
| Matplotlib / scikit-image | 3.10.0 / 0.25.0 |
| psutil / pyarrow | 5.9.0 / 19.0.0 |

```bash
pip install numpy==2.1.3 scipy==1.15.3 pandas==2.2.3 numba==0.61.0 matplotlib==3.10.0 scikit-image==0.25.0 psutil pyarrow pytest
```

MATLAB is not required. The production runs used 112–196 MPI ranks. One 2 ps trajectory takes 3–25 GB.

## Simulation inputs

| Stage | Input | Reads | Conditions |
|---|---|---|---|
| Densification | `relax/02a_relax_600K.in` | `restart.melt_600K` | 600 K; 80 atm, then release to 1 atm, then 250 ps at 1 atm |
| 600 K state | `533k/02a_finalize_600K.in` | `restart.chk_equil600K.a` | Writes the relaxed 600 K state |
| Cooling to 533 K | `533k/02b_equil_533K.in` | `restart.equil_600K` | 1 ns cooling, 2 ns equilibration |
| First cooling run | `Tg/03_calc_tg_20K_from_533K.in` | `restart.equil_533K` | 20 K steps; 500 ps ramp, 450 ps hold, 50 ps sampling |
| 293 K tension | `293Ktensile/04_*.in`, then `05_*.in` | `restart.tg_293K` | 1 ns NPT, then tension along *z* at 10⁸ s⁻¹ |
| Equilibration | `<T>Ktensile/**/06_equil_<T>K_1ns.in` | `restart.tg_<T>K` | 1 ns NPT at 1 atm |
| Creep | `<T>Ktensile/**/08*_creep_*.in` | Equilibrated restart | Constant target axial stress, 1 atm target lateral pressure, up to 5 ns |

- The creep configurations at 293, 313, 333, 353 and 373 K come from the first cooling run in `Tg/`. The 343 K configuration was cooled from the 353 K restart over 250 ps.
- The 293 K creep runs start from `restart.tensile_293K_z_equil`, written by `04_tensile_modulus_293K.in` before loading.
- `ff_params.inc` holds the force-field coefficients. All copies contain the same values. Partial charges are read from the restart files and are listed below.
- The 2 ps runs need the equilibrated restart of the same temperature in their own folder.
- Run each input from its own folder, for example:

```bash
cd 373Ktensile/creep150mpa2000buyizhen
mpirun -np 168 lmp -in 08s_creep_373K_z_150MPa_dump2000.in
```

### Atom types and partial charges

| Type | Atom | Atoms per repeat unit | Charge (*e*) | OPLS-AA type |
|---|---|---|---|---|
| 1 | Backbone CH₂ carbon | 1 | −0.12 | 136 |
| 2 | Quaternary backbone carbon | 1 | 0.00 | 139 |
| 3 | α-Methyl carbon | 1 | −0.18 | 135 |
| 4 | Carbonyl carbon | 1 | +0.51 | 465 |
| 5 | Carbonyl oxygen | 1 | −0.43 | 466 |
| 6 | Ester oxygen | 1 | −0.33 | 467 |
| 7 | Methoxy carbon | 1 | +0.16 | 468 |
| 8 | Hydrogen on backbone CH₂ | 2 | +0.06 | 140 |
| 9 | Hydrogen on α-methyl | 3 | +0.06 | 140 |
| 10 | Hydrogen on methoxy | 3 | +0.03 | 469 (Lennard-Jones terms of 140) |

Each repeat unit and each chain is electrically neutral. The terminal carbon atoms keep the types and charges of the corresponding internal atoms. The OPLS-AA type gives the source of the charge and Lennard-Jones terms only. The bonded coefficients used in this study are those in `ff_params.inc`.

### Creep output

Each creep run writes `*_creep.dat` with block averages every 0.1 ps. The columns are step, time (fs), axial strain, axial stress (GPa), temperature (K), three normal pressures (atm), three box lengths (Å), density (g cm⁻³) and two lateral strains. These raw files are not stored here.

**Target and measured stress.** The stresses in the folder names and tables are target values. The creep inputs use `fix npt` with its default fixed reference cell (no `nreset`), so the box-averaged true stress differs from the target as the box deforms. In the low-rate intervals, the mean axial true stress is 6–9% above the target, the stress based on the initial cross-section is 3–4% above it, and the lateral stresses are 3–4 MPa in tension rather than 1 atm in compression.

## Processed data

| File | Content |
|---|---|
| `paper_data/steady_state_creep_rates.csv` | Loading origin, steady-state creep rate and low-rate time interval for the 11 conditions in Fig. 3(c) and (d) |
| `figure_data/fig04_void_and_orientation.csv` | Void fraction, largest-domain share and backbone orientation, 0–396 ps |
| `figure_data/fig05_box_and_strain.csv` | Box lengths and creep strain, 0–450 ps |
| `figure_data/fig05_void_statistics.csv` | Void statistics for states (a)–(g) |
| `figure_data/fig06_chain_affine.csv` | Axial radius of gyration, *Q*<sub>z</sub>, *λ*<sub>z</sub> and *A*<sub>z</sub> of every chain |
| `figure_data/fig07_backbone_coordinates.csv` | Backbone coordinates of chains 13 and 41 at the times shown in Figs. 5, 7 and 10 |
| `figure_data/fig09_segment_endpoints.csv` | Segment end points in the 20–40 and 376–396 ps windows |
| `figure_data/fig09_segment_affine_residuals.csv` | Observed, affine and residual changes of 1,000 segments |
| `figure_data/table4_equal_strain_chains.csv` | Chain values averaged in Table 4 |
| `figure_data/table5_angular_activity_chains.csv` | Chain values averaged in Table 5 |

All files in `figure_data/` refer to the 373 K, 150 MPa run, except the Table 4 file. Times are raw times from the loading switch, and strain is measured from 0 ps. Coordinates are in Å, with each chain centred at the origin in every frame.

The steady-state creep rate is the slope of the approximately linear, low-rate segment of the post-loading creep strain curve. It is calculated as the median of the local slopes within that segment. The local slope comes from Savitzky–Golay differentiation (cubic, 30 ps) followed by a 30 ps moving average, and the segment is the longest continuous period in which this slope stays close to its minimum. See `near_minimum_interval` and `steady_state_table` in `classify_creep_types.py`.

Creep rates were evaluated up to the point where sustained runaway deformation was confirmed, or up to the time when the measured axial stress stayed below 70% of the target, if that came first. The end points were located with the same set of criteria for 27 conditions and then checked by eye for each curve. For 373 K, 155 MPa, the end point comes from the reference-time analysis of the 2 ps trajectory. The end point marks mechanical instability of the fixed-topology model, not bond breaking.

Void measures depend on the detection settings. The preset stability check, which allows a 95th-percentile change of 50% in the slice void fraction, was not passed because of the probe radius (`parameter_stability_pass` is false in `void_analysis_v1/frozen_void_detection_config.json`). Changing the probe radius from 0.50 to 0.35 or 0.65 Å changed the void fraction by a median of 44%, while the ranking of the tested frames stayed nearly the same (Spearman correlation above 0.99). The size of the largest connected void is also sensitive to the probe radius. Use these values to compare states under the same settings, not as absolute free volume.

## Code and data for each figure and table

| Item | Data | Code |
|---|---|---|
| Fig. 1(c), *T*<sub>g</sub> | `Tg/tg_scan_533K_to_253K_20K.dat` | Tangent-intersection procedure described in Section 2.2 |
| Fig. 1(d), tension | `293Ktensile/*_stress_strain.dat` | Linear fit described in Section 2.2 |
| Figs. 2, 3(a), (b), S1, creep curves | Available on request | `type_i_ii_md_mechanism_v1/src/classify_creep_types.py` |
| Fig. 3(c), (d), steady-state creep rates | `paper_data/steady_state_creep_rates.csv` | `type_i_ii_md_mechanism_v1/src/classify_creep_types.py` |
| Table 3, reference times | `raw_joint_stage_2ps_v2/joint_physical_detector/stage_times_raw_joint.csv` | `analyze_raw_joint_stages_2ps.py` |
| Fig. 4, voids and orientation | `figure_data/fig04_*.csv` | `void_analysis_v1/`, `analyze_chain_structure_2ps.py` |
| Fig. 5, void snapshots | `figure_data/fig05_*.csv` | `figure_scripts/void_snapshots.py` |
| Fig. 6, whole-chain axial size | `figure_data/fig06_*.csv` | `figure_scripts/compute_chain_affine.py` |
| Fig. 7, chain conformations | `figure_data/fig07_*.csv`, `fig05_box_and_strain.csv` | `figure_scripts/plot_chain_conformations.py` |
| Fig. 8, segment geometry | `all50_chain_research_v1/steps12/tables/segment_ranking.csv` | `all50_chain_research_v1/steps12/src/` |
| Fig. 9, affine residuals | `figure_data/fig09_*.csv` | `figure_scripts/compute_figure_values.py` |
| Fig. 10(a), (c), segment conformations | `figure_data/fig07_backbone_coordinates.csv`, 20 and 396 ps; chain 13, atoms 201–301 (S3) and chain 41, atoms 701–801 (S8) by `backbone_index` | – |
| Figs. 10(b), (d), 11(a), segment Shapley terms | `all50_chain_research_v1/steps12/tables/extension_decomposition.csv` (`role` = `fixed_segment`, `target_window` = `late_pre_onset`) | `all50_chain_research_v1/steps12/src/` |
| Fig. 11(b), whole-chain Shapley terms | `all50_chain_research_v1/step5/tables/MD_373K_150MPa/extension_decomposition.csv` (`segment_id` = 0, `window` = `late_pre_onset`) | `all50_chain_research_v1/step5/src/` |
| Window means of void fraction, *D*²<sub>loc</sub> and contact retention | `all50_chain_research_v1/step4/conditions/MD_373K_150MPa/tables/stage_environment_statistics.csv` | `all50_chain_research_v1/step4/src/`, `void_analysis_v1/` |
| Fig. 12, time evolution | `all50_chain_research_v1/step4/conditions/MD_373K_150MPa/tables/chain_timeseries.csv` | `all50_chain_research_v1/step4/src/` |
| Table 4, equal-strain comparison | `figure_data/table4_*.csv` | `figure_scripts/compute_figure_values.py`, `all50_chain_research_v1/step5/src/` |
| Table 5, angular activity | `figure_data/table5_*.csv` | `figure_scripts/compute_figure_values.py`, `all50_chain_research_v1/step5/src/` |

## Reproducing the analysis

Run all commands from the repository root.

**1. Check the geometry kernels (no trajectories needed)**

```bash
python backbone_local_mechanism_steps12_v1/src/test_kernels.py
python atomic_environment_step4_v1/src/test_kernels.py
python all50_chain_research_v1/steps12/src/test_fast_geometry.py
python all50_chain_research_v1/step3/src/test_kernels.py
python all50_chain_research_v1/step4/src/test_kernels.py
```

**2. Recompute the creep rates (needs files available on request)**

```bash
python type_i_ii_md_mechanism_v1/src/classify_creep_types.py
```

The script reads the `*_creep.dat` files listed in `paper_data/conditions_used.csv`. Neither is stored here; both are available on request. The results are written to `type_i_ii_md_mechanism_v1/data/`. The file `steady_state_creep_rates.csv` there contains all 28 conditions; the copy in `paper_data/` contains the 11 conditions in Fig. 3(c) and (d).

**3. Process the data for Figs. 4–7, Fig. 9 and Tables 4 and 5 (no trajectories needed)**

```bash
python figure_scripts/compute_figure_values.py --output results
python figure_scripts/plot_chain_conformations.py fig07.png
```

The first script computes the window means (Fig. 4), chain quantiles (Fig. 6), segment residuals (Fig. 9) and chain averages (Tables 4 and 5). The second script draws the chain projections of Fig. 7(b) with a simplified layout.

With the 373 K, 150 MPa trajectory in place, `python figure_scripts/void_snapshots.py OUTPUT_FOLDER` computes the void statistics for Fig. 5 and renders the voids.

## Molecular analysis code

These scripts contain the calculations behind Figs. 6–12 and Tables 4 and 5. They work on the 2 ps trajectories, which are too large to store here.

| Calculation | Code | Paper |
|---|---|---|
| Backbone coordinates of one chain | `single_chain_373K_150MPa_mol2/extract_single_chain.py` | Section 2.4.1 |
| Trajectory reader; atom, chain and segment identities | `all50_chain_research_v1/shared/` | Section 2.4 |
| Length and direction terms, Shapley decomposition | `all50_chain_research_v1/steps12/src/kernels.py`, `fast_geometry.py` | Eqs. (4)–(8) |
| Window averages for the 1,000 segments | `all50_chain_research_v1/steps12/src/analyze.py` | Figs. 8, 10, 11(a) |
| Whole-chain decomposition and backbone dihedral activity | `all50_chain_research_v1/step5/src/backbone.py` | Fig. 11(b), Table 5 |
| Side-group angles | `all50_chain_research_v1/step3/src/kernels.py` | Section 2.4.3 |
| Nonaffine residual and contact retention | `all50_chain_research_v1/step4/src/` | Eq. (9), Fig. 12 |
| Angular activity, equal-strain groups and chain averages | `all50_chain_research_v1/step5/src/integrate.py`, `aggregate.py` | Tables 4, 5 |
| Void detection | `void_analysis_v1/src/pmma_void_analysis/voxel.py` | Section 2.4.4, Figs. 4, 5 |

The scripts that scheduled the runs, checked stored results and wrote internal reports are not included, so the molecular analysis cannot be rerun from start to end with this repository alone. The processed values are provided in the tables listed above. Input paths in `condition_registry.csv` and `input_manifest.csv` refer to the original computer and must be changed before use. Stage times that are not used in the paper are left blank in `condition_registry.csv`.

`figure_scripts/compute_chain_affine.py` needs one coordinate file per chain. To create them, run `extract_single_chain.py` for each chain with `--molecule N --output remaining_48_chains_373K_150MPa/chain_NN`.

## What is not included

- **Creep curves of the 28 conditions**: the raw output (`*_creep.dat`), the processed strain and rate curves, and the list of conditions with end times. They are available from the corresponding author on reasonable request.
- **Trajectories, restart files and full topology files** are too large for GitHub. They are available from the corresponding author on reasonable request. Without them, the simulations, the void snapshots and the molecular analysis cannot be rerun.
- **Initial melt structure.** The workflow starts from `restart.melt_600K`. The script and random seed that generated the original structure are not available.
- **Scripts for scheduling, checking and reporting**, and the intermediate files they produced.
- **Final figures** and the scripts that only set their layout, including the all-atom rendering of chain 41 in Fig. 5.

## Citation and license

Please cite the paper above if you use these files. Released under the MIT License; see [LICENSE](LICENSE).
