"""Fig. 5: void statistics and rendered void surfaces at seven raw times.

Needs the 373 K, 150 MPa trajectory, which is not stored in the repository.
Statistics include connected domains of at least 27 A^3. Only domains of at
least 1 nm^3 are drawn. Surface smoothing affects the images, not the statistics.

    python figure_scripts/void_snapshots.py OUTPUT_FOLDER [--times 0 328 ...]
"""
import argparse
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "void_analysis_v1/src"))
from pmma_void_analysis.forcefield import parse_lj_self_sigmas, radius_table
from pmma_void_analysis.lammps import build_trajectory_index, read_frame
from pmma_void_analysis.voxel import detect_voids

RUN = ROOT / "373Ktensile/creep150mpa2000buyizhen"
TRAJECTORY = RUN / "creep_373K_z_150MPa_dump2000.lammpstrj"
TIMES_PS = (0, 328, 390, 410, 420, 430, 450)
GRID_A, PROBE_A, MIN_VOLUME_A3, DISPLAY_VOLUME_A3 = 1.5, 0.5, 27.0, 1000.0
VIEW_WIDTH_NM, PIXELS_PER_NM = 32.0, 24

AZIMUTH, ELEVATION = np.deg2rad(-57), np.deg2rad(16)
CAMERA = np.array([
    [-np.sin(AZIMUTH), np.cos(AZIMUTH), 0.0],
    [-np.sin(ELEVATION) * np.cos(AZIMUTH), -np.sin(ELEVATION) * np.sin(AZIMUTH), np.cos(ELEVATION)],
    [np.cos(ELEVATION) * np.cos(AZIMUTH), np.cos(ELEVATION) * np.sin(AZIMUTH), np.sin(ELEVATION)],
])


def surface(mask, spacing_nm, center_nm, color="#78D00C"):
    smooth = gaussian_filter(mask.astype(np.float32), sigma=0.65, mode="wrap")
    vertices, faces, _, _ = marching_cubes(np.pad(smooth, 1), level=0.5, spacing=spacing_nm,
                                           allow_degenerate=False)
    triangles = (vertices - spacing_nm / 2 - center_nm)[faces]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
    light = np.array([-0.25, -0.50, 0.83])
    shade = 0.54 + 0.46 * np.abs(normal @ (light / np.linalg.norm(light)))
    return triangles @ CAMERA.T, np.asarray(to_rgb(color)) * shade[:, None]


def render(mask, spacing_nm, box_nm, output):
    corners = np.array(list(itertools.product((0, 1), repeat=3)))
    edges = [(i, j) for i, j in itertools.combinations(range(8), 2)
             if np.abs(corners[i] - corners[j]).sum() == 1]
    box = ((corners - 0.5) * box_nm) @ CAMERA.T
    bottom, top = box[:, 1].min() - 1, box[:, 1].max() + 1
    fig = plt.figure(figsize=(VIEW_WIDTH_NM * PIXELS_PER_NM / 200, (top - bottom) * PIXELS_PER_NM / 200), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.add_collection(LineCollection([box[[i, j], :2] for i, j in edges], colors="#4F636F", linewidths=0.7))
    if mask.any():
        triangles, colors = surface(mask, spacing_nm, box_nm / 2)
        order = np.argsort(triangles[:, :, 2].mean(axis=1))
        ax.add_collection(PolyCollection(triangles[order, :, :2], facecolors=colors[order],
                                         edgecolors="none", antialiaseds=False))
    ax.set(xlim=(-VIEW_WIDTH_NM / 2, VIEW_WIDTH_NM / 2), ylim=(bottom, top), aspect="equal")
    ax.set_axis_off()
    fig.savefig(output, transparent=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--times", type=int, nargs="+", default=TIMES_PS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    index = build_trajectory_index(TRAJECTORY, args.output / "trajectory_index.json")
    frame_of = {frame["timestep"]: i for i, frame in enumerate(index["frames"])}
    radii = radius_table(parse_lj_self_sigmas(RUN / "ff_params.inc"))
    rows = []
    for time in args.times:
        frame = read_frame(TRAJECTORY, index, frame_of[time * 1000])
        result = detect_voids(frame.positions, frame.types, frame.bounds, radii, GRID_A, PROBE_A, MIN_VOLUME_A3)
        volumes = np.bincount(result.labels.ravel()) * result.grid.voxel_volume_A3
        volumes[0] = 0
        shown = volumes >= DISPLAY_VOLUME_A3
        statistics = result.statistics_3d
        rows.append({
            "time_raw_ps": time, "void_count": statistics["void_count"],
            "void_volume_A3": statistics["void_volume_A3"], "phi_v": statistics["phi_v"],
            "max_void_volume_A3": statistics["max_void_volume_A3"],
            "rendered_void_count": int(shown.sum()), "rendered_void_volume_A3": volumes[shown].sum(),
        })
        render(shown[result.labels], np.asarray(result.grid.spacing) / 10, frame.lengths / 10,
               args.output / f"void_{time:04d}ps.png")
        print(f"{time} ps: phi_v = {statistics['phi_v']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(args.output / "void_statistics.csv", index=False)


if __name__ == "__main__":
    main()
