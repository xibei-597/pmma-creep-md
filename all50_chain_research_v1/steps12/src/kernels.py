"""Backbone geometry in Angstrom/radians; no periodic wrapping of cached chains.

Dihedral convention: planar trans = +/-pi. Geometric decompositions are exact
identities, not kinetic pathways or a decomposition of dissipated work.
"""
from __future__ import annotations

import math
import numpy as np


def circular_difference(a, b):
    return np.arctan2(np.sin(a - b), np.cos(a - b))


def internal_coordinates(x):
    x = np.asarray(x, dtype=float)
    b = np.diff(x, axis=-2)
    lengths = np.linalg.norm(b, axis=-1)
    if not np.isfinite(x).all() or np.any(lengths < 1e-12):
        raise ValueError('Non-finite coordinates or degenerate bond')
    u = b / lengths[..., None]
    angles = np.arccos(np.clip(-np.sum(u[..., :-1, :] * u[..., 1:, :], axis=-1), -1, 1))
    e = u[..., 1:-1, :]
    a, c = -b[..., :-2, :], b[..., 2:, :]
    v = a - np.sum(a * e, axis=-1)[..., None] * e
    w = c - np.sum(c * e, axis=-1)[..., None] * e
    if np.any(np.linalg.norm(v, axis=-1) < 1e-10) or np.any(np.linalg.norm(w, axis=-1) < 1e-10):
        raise ValueError('Collinear triplet: undefined dihedral')
    phi = np.arctan2(np.sum(np.cross(e, v) * w, axis=-1), np.sum(v * w, axis=-1))
    return lengths, angles, phi


def reconstruct(lengths, angles, phi):
    """Construct a canonical chain from internal coordinates, vectorized in batches."""
    lengths, angles, phi = np.asarray(lengths), np.asarray(angles), np.asarray(phi)
    n = lengths.shape[-1] + 1
    if angles.shape != (*lengths.shape[:-1], n - 2) or phi.shape != (*lengths.shape[:-1], n - 3):
        raise ValueError('Inconsistent internal-coordinate shapes')
    out = np.zeros((*lengths.shape[:-1], n, 3))
    out[..., 1, 0] = lengths[..., 0]
    out[..., 2, 0] = lengths[..., 0] - lengths[..., 1] * np.cos(angles[..., 0])
    out[..., 2, 1] = lengths[..., 1] * np.sin(angles[..., 0])
    for i in range(3, n):
        a, b, c = out[..., i - 3, :], out[..., i - 2, :], out[..., i - 1, :]
        e = c - b
        e /= np.linalg.norm(e, axis=-1)[..., None]
        v = a - b
        v -= np.sum(v * e, axis=-1)[..., None] * e
        v /= np.linalg.norm(v, axis=-1)[..., None]
        theta, torsion = angles[..., i - 2], phi[..., i - 3]
        direction = (-np.cos(theta)[..., None] * e + np.sin(theta)[..., None] *
                     (np.cos(torsion)[..., None] * v + np.sin(torsion)[..., None] * np.cross(e, v)))
        out[..., i, :] = c + lengths[..., i - 1, None] * direction
    return out


def chord_decomposition(x0, x1):
    """Exact symmetric bond-length vs bond-direction contributions to chord growth.

    Returns 3D chord and absolute axial chord differences and their two terms.
    This formulation handles sign changes of the axial chord without unwrapping
    an angle. Rigid rotation alone produces zero 3D chord growth.
    """
    b0, b1 = np.diff(x0, axis=-2), np.diff(x1, axis=-2)
    l0, l1 = np.linalg.norm(b0, axis=-1), np.linalg.norm(b1, axis=-1)
    u0, u1 = b0 / l0[..., None], b1 / l1[..., None]
    dl = np.sum((l1 - l0)[..., None] * (u1 + u0) / 2, axis=-2)
    du = np.sum((l1 + l0)[..., None] * (u1 - u0) / 2, axis=-2)
    r0, r1 = np.sum(b0, axis=-2), np.sum(b1, axis=-2)
    norm0, norm1 = np.linalg.norm(r0, axis=-1), np.linalg.norm(r1, axis=-1)
    weight3 = np.divide(r1 + r0, (norm1 + norm0)[..., None],
                        out=np.zeros_like(r1 + r0), where=(norm1 + norm0)[..., None] > 1e-14)
    denomz = np.abs(r0[..., 2]) + np.abs(r1[..., 2])
    weightz = np.divide(r1[..., 2] + r0[..., 2], denomz,
                        out=np.zeros_like(denomz), where=denomz > 1e-14)
    return {
        'delta_R_A': norm1 - norm0,
        'length_R_A': np.sum(dl * weight3, axis=-1),
        'direction_R_A': np.sum(du * weight3, axis=-1),
        'delta_abs_z_A': np.abs(r1[..., 2]) - np.abs(r0[..., 2]),
        'length_abs_z_A': dl[..., 2] * weightz,
        'direction_abs_z_A': du[..., 2] * weightz,
    }


def internal_shapley(before, after):
    """Three-factor Shapley split of change in rotation-invariant 3D chord length.

    All 8 endpoint combinations of lengths/angles/torsions are reconstructed.
    Hybrids need not be physically accessible. Contributions depend on the two
    snapshots and are geometric attributions, never mechanistic proof.
    """
    a, b = internal_coordinates(before), internal_coordinates(after)
    values = []
    for mask in range(8):
        hybrid = [b[j] if mask & (1 << j) else a[j] for j in range(3)]
        xyz = reconstruct(*hybrid)
        values.append(np.linalg.norm(xyz[..., -1, :] - xyz[..., 0, :], axis=-1))
    values = np.stack(values, axis=-1)
    contrib = np.zeros((*values.shape[:-1], 3))
    for j in range(3):
        for mask in range(8):
            if mask & (1 << j):
                continue
            k = mask.bit_count()
            weight = math.factorial(k) * math.factorial(2 - k) / math.factorial(3)
            contrib[..., j] += weight * (values[..., mask | (1 << j)] - values[..., mask])
    return contrib, values[..., -1] - values[..., 0]


def sector_labels(phi):
    """Geometric sectors only: G- [-120,0), G+ [0,120), T otherwise."""
    degrees = np.rad2deg(phi)
    return np.where(np.abs(degrees) >= 120, 2, np.where(degrees < 0, 0, 1)).astype(np.int8)


def persistent_sector_events(phi, halfwidth=45, dwell_frames=3):
    """Observed sustained arrivals in angular cores, without inferring true rates.

    Cores are centered at -60,+60,180 degrees. Three consecutive saved frames
    span 4 ps for 2 ps dumps. Boundary frames interrupt a candidate run. Events
    are accepted only after the full new-core run; the first established core
    initializes the state and is not counted as a transition.
    """
    centers = np.deg2rad(np.array([-60., 60., 180.]))
    distances = np.abs(circular_difference(phi[..., None], centers))
    nearest = distances.argmin(axis=-1)
    core = np.where(distances.min(axis=-1) <= np.deg2rad(halfwidth), nearest, -1)
    events = []
    for j in range(phi.shape[1]):
        state, candidate, count, candidate_start, last_old = -1, -2, 0, -1, -1
        for i, value in enumerate(core[:, j]):
            value = int(value)
            if value == state and state >= 0:
                last_old = i
            if value < 0:
                candidate, count = -2, 0
                continue
            if value == candidate:
                count += 1
            else:
                candidate, count, candidate_start = value, 1, i
            if count >= dwell_frames and value != state:
                if state >= 0:
                    events.append({'dihedral_index0': j, 'from_sector': state, 'to_sector': value,
                                   'last_old_core_frame': last_old, 'arrival_frame': candidate_start,
                                   'confirmation_frame': i})
                state, last_old = value, i
    return events, core


def bonded_energies(lengths, angles, phi, bond_coeff, angle_coeff, dihedral_coeff):
    eb = bond_coeff[0] * (lengths - bond_coeff[1]) ** 2
    ea = angle_coeff[0] * (angles - np.deg2rad(angle_coeff[1])) ** 2
    k1, k2, k3, k4 = dihedral_coeff
    ed = .5 * (k1 * (1 + np.cos(phi)) + k2 * (1 - np.cos(2 * phi)) +
               k3 * (1 + np.cos(3 * phi)) + k4 * (1 - np.cos(4 * phi)))
    return eb, ea, ed
