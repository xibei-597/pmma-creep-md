"""Verified center-parallel fixed-reference D2; identical arithmetic, no fastmath."""
import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def fit_nonaffine(ref, cur, L, centers, offsets, neighbors, cutoff):
    out = np.full((len(centers), 5), np.nan)
    cut2 = cutoff * cutoff + 1e-10
    for a in prange(len(centers)):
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
