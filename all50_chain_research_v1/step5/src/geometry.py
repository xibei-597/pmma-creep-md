"""Efficient geometric Shapley decomposition, validated against the old kernel.

Hybrid internal-coordinate conformations are geometry, not reaction pathways.
"""
import math
import numpy as np
from numba import njit


@njit(cache=True)
def endpoint_length(lengths, angles, torsion):
    ax, ay, az = 0., 0., 0.
    bx, by, bz = lengths[0], 0., 0.
    cx = lengths[0] - lengths[1] * math.cos(angles[0])
    cy, cz = lengths[1] * math.sin(angles[0]), 0.
    for i in range(3, len(lengths) + 1):
        ex, ey, ez = cx - bx, cy - by, cz - bz
        norm = math.sqrt(ex * ex + ey * ey + ez * ez)
        ex, ey, ez = ex / norm, ey / norm, ez / norm
        vx, vy, vz = ax - bx, ay - by, az - bz
        dot = vx * ex + vy * ey + vz * ez
        vx, vy, vz = vx - dot * ex, vy - dot * ey, vz - dot * ez
        norm = math.sqrt(vx * vx + vy * vy + vz * vz)
        vx, vy, vz = vx / norm, vy / norm, vz / norm
        wx, wy, wz = ey * vz - ez * vy, ez * vx - ex * vz, ex * vy - ey * vx
        ct, st = math.cos(angles[i - 2]), math.sin(angles[i - 2])
        cp, sp = math.cos(torsion[i - 3]), math.sin(torsion[i - 3])
        length = lengths[i - 1]
        nx = cx + length * (-ct * ex + st * (cp * vx + sp * wx))
        ny = cy + length * (-ct * ey + st * (cp * vy + sp * wy))
        nz = cz + length * (-ct * ez + st * (cp * vz + sp * wz))
        ax, ay, az = bx, by, bz
        bx, by, bz = cx, cy, cz
        cx, cy, cz = nx, ny, nz
    return math.sqrt(cx * cx + cy * cy + cz * cz)


@njit(cache=True)
def shapley_internal(l0, a0, p0, l1, a1, p1):
    n = len(l0)
    output = np.zeros((n, 4))
    for i in range(n):
        values = np.empty(8)
        for mask in range(8):
            lengths = l1[i] if mask & 1 else l0[i]
            angles = a1[i] if mask & 2 else a0[i]
            phi = p1[i] if mask & 4 else p0[i]
            values[mask] = endpoint_length(lengths, angles, phi)
        for j in range(3):
            for mask in range(8):
                if mask & (1 << j):
                    continue
                k = int(bool(mask & 1)) + int(bool(mask & 2)) + int(bool(mask & 4))
                weight = 1. / 6. if k == 1 else 1. / 3.
                output[i, j] += weight * (values[mask | (1 << j)] - values[mask])
        output[i, 3] = values[7] - values[0]
    return output
