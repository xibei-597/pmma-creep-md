"""Scalar-loop acceleration of the original fixed-reference definitions (float64)."""
import numpy as np
from numba import njit


@njit(cache=True)
def fit_nonaffine(ref, cur, L, centers, offsets, neighbors, cutoff):
    out = np.full((len(centers), 5), np.nan)
    cut2 = cutoff * cutoff + 1e-10
    for a in range(len(centers)):
        i = centers[a]
        dui = cur[i] - ref[i]; dui -= np.rint(dui)
        xx = np.zeros((3, 3)); xy = np.zeros((3, 3)); count = 0
        for k in range(offsets[a], offsets[a + 1]):
            j = neighbors[k]
            v = ref[j] - ref[i]; v -= np.rint(v); x = v * L
            if x[0]*x[0] + x[1]*x[1] + x[2]*x[2] > cut2: continue
            du = cur[j] - ref[j]; du -= np.rint(du)
            y = (v + du - dui) * L
            for u in range(3):
                for w in range(3):
                    xx[u, w] += x[u] * x[w]
                    xy[u, w] += x[u] * y[w]
            count += 1
        out[a, 2] = count
        if count < 4: continue
        eig = np.linalg.eigvalsh(xx)
        if eig[0] <= 0 or eig[2] / eig[0] > 1e6: continue
        A = np.linalg.solve(xx, xy); rss = 0.
        for k in range(offsets[a], offsets[a + 1]):
            j = neighbors[k]
            v = ref[j] - ref[i]; v -= np.rint(v); x = v * L
            if x[0]*x[0] + x[1]*x[1] + x[2]*x[2] > cut2: continue
            du = cur[j] - ref[j]; du -= np.rint(du)
            y = (v + du - dui) * L
            for w in range(3):
                err = y[w] - (x[0]*A[0, w] + x[1]*A[1, w] + x[2]*A[2, w])
                rss += err * err
        out[a, 0] = rss; out[a, 1] = rss / count
        out[a, 3] = eig[2] / eig[0]; out[a, 4] = np.linalg.det(A)
    return out


@njit(cache=True)
def contact_counts(ref, cur, refL, curL, mol, centers, off, nbr, cuts):
    """Per-center [reference counts, retained physical, retained remapped]."""
    out = np.zeros((3, len(cuts), len(centers)), np.int32)
    for a in range(len(centers)):
        i = centers[a]
        for k in range(off[a], off[a + 1]):
            j = nbr[k]
            if mol[i] == mol[j]: continue
            # The legacy reference contact mask is formed from wrapped Cartesian
            # coordinates; preserve its operation order at exact cutoff ties.
            v = (ref[j]*refL - ref[i]*refL) / refL; v -= np.rint(v)
            w = cur[j] - cur[i]; w -= np.rint(w)
            r2 = np.sum((v * refL)**2)
            phys2 = np.sum((w * curL)**2); aff2 = np.sum((w * refL)**2)
            for ci in range(len(cuts)):
                c2 = cuts[ci] * cuts[ci]
                if r2 <= c2:
                    out[0, ci, a] += 1
                    if np.sqrt(phys2) <= cuts[ci]: out[1, ci, a] += 1
                    if np.sqrt(aff2) <= cuts[ci]: out[2, ci, a] += 1
    return out


@njit(cache=True)
def cooperation_sums(u, anchors, off, nbr):
    out = np.zeros((len(anchors), 3))
    for a in range(len(anchors)):
        v = u[anchors[a]]
        for k in range(off[a], off[a + 1]):
            w = u[nbr[k]]
            for axis in range(3):
                out[a, 0] += v[axis] * w[axis]
                out[a, 1] += v[axis] * v[axis]
                out[a, 2] += w[axis] * w[axis]
    return out


@njit(cache=True)
def local_void_fraction_multi(labels, spacing, centers, radii):
    out = np.empty((len(radii), len(centers)))
    nx, ny, nz = labels.shape; radius = np.max(radii)
    m = int(np.ceil(radius / np.min(spacing))) + 1
    for a in range(len(centers)):
        pos = centers[a]; idx = np.floor(pos / spacing).astype(np.int64)
        nv = np.zeros(len(radii)); nt = np.zeros(len(radii))
        for i in range(idx[0]-m, idx[0]+m+1):
            dx = (i+.5)*spacing[0] - pos[0]
            for j in range(idx[1]-m, idx[1]+m+1):
                dy = (j+.5)*spacing[1] - pos[1]
                if dx*dx + dy*dy > radius*radius: continue
                for k in range(idx[2]-m, idx[2]+m+1):
                    dz = (k+.5)*spacing[2] - pos[2]
                    d2 = dx*dx + dy*dy + dz*dz
                    for ri in range(len(radii)):
                        if d2 <= radii[ri]*radii[ri]:
                            nt[ri] += 1
                            nv[ri] += int(labels[i % nx, j % ny, k % nz] > 0)
        for ri in range(len(radii)):
            out[ri, a] = nv[ri]/nt[ri] if nt[ri] else np.nan
    return out
