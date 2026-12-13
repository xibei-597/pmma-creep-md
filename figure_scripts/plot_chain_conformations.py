"""Fig. 7(b): xz projections of chains 41 and 13, coloured by displacement.

Uses figure_data/ only. The layout is simpler than in the published figure.

    python figure_scripts/plot_chain_conformations.py output.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import SymLogNorm

DATA = Path(__file__).resolve().parents[1] / "figure_data"
TIMES = (30, 340, 396, 410, 420, 430)


def main(output):
    table = pd.read_csv(DATA / "fig07_backbone_coordinates.csv")
    norm = SymLogNorm(linthresh=1, linscale=1, vmin=0, vmax=12, base=10)
    fig, axes = plt.subplots(2, 6, figsize=(12, 5), sharex=True, sharey=True, layout="constrained")
    for row, chain in zip(axes, (41, 13)):
        frames = {t: f[["x_A", "y_A", "z_A"]].to_numpy() / 10
                  for t, f in table[table.chain_id == chain].groupby("time_raw_ps")}
        for ax, time in zip(row, TIMES):
            xz = frames[time][:, [0, 2]]
            u = np.linalg.norm(frames[time] - frames[0], axis=1)
            lines = LineCollection(np.stack([xz[:-1], xz[1:]], axis=1), cmap="turbo", norm=norm, lw=1)
            lines.set_array((u[:-1] + u[1:]) / 2)
            ax.add_collection(lines)
            ax.set(xlim=(-20, 20), ylim=(-20, 20), aspect="equal", title=f"Chain {chain}, {time} ps")
            ax.tick_params(direction="in")
    fig.supxlabel("$x$ / nm")
    fig.supylabel("$z$ / nm")
    fig.colorbar(lines, ax=axes, label="$u$ / nm")
    fig.savefig(output, dpi=300)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
