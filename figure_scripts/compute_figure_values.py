"""Compute the summary values for Figs. 4, 6, 9 and Tables 4, 5 from figure_data/.

    python figure_scripts/compute_figure_values.py [--output FOLDER]

With --output, each table is also written as a CSV file, including the
per-segment affine residuals of Fig. 9. No trajectory is needed.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "figure_data"
WINDOWS = {"baseline": (20, 40), "intermediate": (330, 350), "late": (376, 396)}


def window_means():
    """Fig. 4: mean void and orientation measures in the three time windows."""
    d = pd.read_csv(DATA / "fig04_void_and_orientation.csv")
    d["phi_v"] = d.void_volume_A3 / d.box_volume_A3
    d["C_v"] = d.max_void_volume_A3 / d.void_volume_A3
    rows = {name: d.loc[d.time_raw_ps.between(*limits), ["phi_v", "C_v", "backbone_P2"]].mean()
            for name, limits in WINDOWS.items()}
    return pd.DataFrame(rows).T.rename_axis("window").reset_index()


def chain_affine(time_ps=396):
    """Fig. 6: Q_z, lambda_z and A_z of the 50 chains at one time (Eq. 3)."""
    d = pd.read_csv(DATA / "fig06_chain_affine.csv")
    reference = d[d.time_raw_ps == 0].set_index("chain_id").rgz_A
    d["Q_z"] = d.rgz_A / d.chain_id.map(reference)
    d["A_z"] = d.Q_z / d.lambda_z
    end = d.loc[d.time_raw_ps == time_ps, ["Q_z", "lambda_z", "A_z"]]
    return end.quantile([0.25, 0.5, 0.75]).rename_axis("quantile").reset_index()


def segment_residuals():
    """Fig. 9: observed, affine and residual changes of the 1,000 segments.

    Each value is the mean over all 11 x 11 pairs of baseline and late frames.
    """
    points = pd.read_csv(DATA / "fig09_segment_endpoints.csv")
    points = points.sort_values(["time_raw_ps", "chain_id", "backbone_index"])
    box = pd.read_csv(DATA / "fig05_box_and_strain.csv").set_index("time_raw_ps")
    times = points.time_raw_ps.unique()
    xyz = points[["x_A", "y_A", "z_A"]].to_numpy().reshape(len(times), 50, 21, 3)
    vectors = np.diff(xyz, axis=2).reshape(len(times), 1000, 3)
    lengths = box.loc[times, ["lx_A", "ly_A", "lz_A"]].to_numpy()
    reference = np.flatnonzero((times >= 20) & (times <= 40))
    target = np.flatnonzero((times >= 376) & (times <= 396))

    def size(v):
        """End-to-end distance and absolute axial projection."""
        return np.stack([np.linalg.norm(v, axis=1), np.abs(v[:, 2])], axis=1)

    observed, affine = np.zeros((1000, 2)), np.zeros((1000, 2))
    for i in reference:
        start = size(vectors[i])
        for j in target:
            observed += size(vectors[j]) - start
            affine += size(vectors[i] * lengths[j] / lengths[i]) - start
    pairs = len(reference) * len(target)
    observed, affine = observed / pairs, affine / pairs
    residual = observed - affine
    return pd.DataFrame({
        "chain_id": np.repeat(np.arange(1, 51), 20),
        "segment_id": np.tile(np.arange(1, 21), 50),
        "delta_R_observed_A": observed[:, 0], "delta_z_observed_A": observed[:, 1],
        "delta_R_affine_A": affine[:, 0], "delta_z_affine_A": affine[:, 1],
        "residual_R_A": residual[:, 0], "residual_z_A": residual[:, 1],
    })


def equal_strain_means():
    """Table 4: equal-weight means over the 50 chains of each condition."""
    d = pd.read_csv(DATA / "table4_equal_strain_chains.csv")
    return d.drop(columns="chain_id").groupby("condition").mean().reset_index()


def angular_activity_means():
    """Table 5: equal-weight means over the 50 chains, 10 ps interval, in degrees."""
    d = pd.read_csv(DATA / "table5_angular_activity_chains.csv")
    columns = [c for c in d.columns if c.endswith("_deg")]
    means = d.groupby("window")[columns].mean().T
    return means[["baseline", "late"]].rename_axis("angular_coordinate").reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, help="folder for CSV copies of the tables")
    args = parser.parse_args()
    residuals = segment_residuals()
    means = residuals.drop(columns=["chain_id", "segment_id"]).mean()
    tables = {
        "fig04_window_means": window_means(),
        "fig06_chain_quantiles": chain_affine(),
        "fig09_segment_means": means.rename_axis("quantity").reset_index(name="mean_A"),
        "table4_means": equal_strain_means(),
        "table5_means": angular_activity_means(),
    }
    for name, table in tables.items():
        print(f"\n{name}\n{table.to_string(index=False)}")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        tables["fig09_segment_residuals"] = residuals
        for name, table in tables.items():
            table.to_csv(args.output / f"{name}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
