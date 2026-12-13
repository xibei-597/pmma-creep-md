"""Fig. 6: whole-chain axial size compared with affine box deformation (Eq. 3).

Needs one coordinate file per chain, which is not stored in the repository:
    remaining_48_chains_373K_150MPa/chain_XX/backbone_frames.npz
        times_ps          (frames,)
        coordinates_A     (frames, 2000, 3), unwrapped backbone carbon atoms
        original_boxes_A  (frames, 3, 2), lower and upper box bounds

    python figure_scripts/compute_chain_affine.py [--output FILE]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHAINS = ROOT / "remaining_48_chains_373K_150MPa"


def axial_gyration_radius(coordinates):
    z = coordinates[..., 2]
    return np.sqrt(np.mean((z - z.mean(axis=-1, keepdims=True)) ** 2, axis=-1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "figure_data/fig06_chain_affine.csv")
    args = parser.parse_args()
    tables = []
    for chain in range(1, 51):
        with np.load(CHAINS / f"chain_{chain:02d}/backbone_frames.npz") as data:
            times = data["times_ps"]
            keep = times <= 396
            rg = axial_gyration_radius(data["coordinates_A"][keep])
            box = data["original_boxes_A"][keep]
        length = box[:, 2, 1] - box[:, 2, 0]
        q, stretch = rg / rg[0], length / length[0]
        tables.append(pd.DataFrame({
            "chain_id": chain, "time_raw_ps": times[keep], "rgz_A": rg,
            "Q_z": q, "lambda_z": stretch, "A_z": q / stretch,
        }))
    pd.concat(tables).to_csv(args.output, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
