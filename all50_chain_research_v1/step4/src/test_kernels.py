"""Independent algebra/PBC/legacy tests; never writes to source studies."""
from env_common import *
import time
from scipy.spatial import cKDTree
import kernels as K
from neighbors import csr_block, score, group_cooperation


def independent_fit(ref, cur, L, i, j, cut):
    x = mi(ref[j] - ref[i]) * L
    keep = (x*x).sum(axis=1) <= cut*cut + 1e-10; x = x[keep]; j = j[keep]
    y = x + (mi(cur[j] - ref[j]) - mi(cur[i] - ref[i])) * L
    n = len(j)
    if n < 4: return np.array([np.nan, np.nan, n, np.nan, np.nan])
    singular = np.linalg.svd(x, compute_uv=False)
    cond = (singular[0]/singular[-1])**2 if singular[-1] > 0 else np.inf
    if cond > 1e6: return np.array([np.nan, np.nan, n, np.nan, np.nan])
    A = np.linalg.lstsq(x, y, rcond=None)[0]; rss = np.sum((y - x @ A)**2)
    return np.array([rss, rss/n, n, cond, np.linalg.det(A)])


def main(parallel=False):
    if parallel:
        from parallel_kernels import fit_nonaffine
        from numba import set_num_threads
        set_num_threads(4)
        K.fit_nonaffine = fit_nonaffine
    start = time.perf_counter(); old = old_kernels(); checks = []
    def checked(name, condition, **detail):
        if not condition: raise AssertionError(name)
        checks.append({'test': name, 'passed': True, **detail})
    rng = np.random.default_rng(47)
    X = rng.normal(size=(64, 3)); X /= np.linalg.norm(X, axis=1)[:, None]
    X *= rng.uniform(.8, 5.8, (64, 1))
    pos = np.vstack([np.zeros(3), X]); L = np.array([40., 42., 44.])
    ref = (pos + L/2)/L; centers = np.array([0], np.int32)
    off = np.array([0, 64]); nbr = np.arange(1, 65, dtype=np.int32)
    R = np.array([[np.cos(.8), -np.sin(.8), 0], [np.sin(.8), np.cos(.8), 0], [0, 0, 1.]])
    for name, A in [('identity', np.eye(3)), ('rotation', R), ('shear', np.array([[1., .2, 0], [0, 1, .1], [0, 0, 1.]]))]:
        cur = (pos @ A + np.array([.5, -.7, .2]) + L/2)/L % 1.
        fit = K.fit_nonaffine(ref, cur, L, centers, off, nbr, 6.)
        checked(name, fit[0, 0] < 1e-20, rss_A2=float(fit[0, 0]))
    cur = (ref + rng.normal(0, .004, ref.shape)) % 1
    for cut in (5., 6.):
        got = K.fit_nonaffine(ref, cur, L, centers, off, nbr, cut)[0]
        legacy = old.fit_nonaffine(ref, cur, L, centers, off, nbr, cut)[0]
        ls = independent_fit(ref, cur, L, 0, nbr, cut)
        checked(f'legacy_and_lstsq_{cut:g}A', np.allclose(got, legacy, rtol=1e-11, atol=1e-11)
                and np.allclose(got, ls, rtol=1e-11, atol=1e-11), max_error=float(np.max(np.abs(got-ls))))
        checked(f'sum_mean_{cut:g}', abs(got[0] - got[1]*got[2]) < 1e-12)
        for shift in (np.array([.499, .1, -.499]), rng.integers(-3, 4, ref.shape)):
            shifted = K.fit_nonaffine((ref+shift) % 1, (cur+shift) % 1, L, centers, off, nbr, cut)[0]
            checked(f'PBC_images_{cut:g}_{len(checks)}', np.allclose(got, shifted, rtol=1e-10, atol=1e-10))
    deg = np.zeros_like(ref); deg[:, 0] = np.arange(len(deg))*.01
    got = K.fit_nonaffine(deg, deg, L, centers, off, nbr, 6.)[0]
    checked('rank_deficient_rejected', np.isnan(got[0]))
    got = K.fit_nonaffine(ref, cur, L, centers, np.array([0, 3]), nbr[:3], 6.)[0]
    checked('fewer_than_four_rejected', np.isnan(got[0]) and got[2] == 3)
    # An atom exactly on the contact radius is included, same-chain/self excluded.
    p = np.array([[1., 2, 3], [5., 2, 3], [5.5, 2, 3], [6., 2, 3], [4, 2, 3]])
    f = p / 32.; ml = np.array([1, 2, 2, 2, 1]); ll = np.full(3, 32.)
    cc = np.array([4., 4.5, 5.]); o = np.array([0, 4]); nb = np.arange(1, 5, dtype=np.int32)
    con = K.contact_counts(f, f, ll, ll, ml, centers, o, nb, cc)
    checked('contact_threshold_inclusion', np.array_equal(con[:, :, 0], [[1, 2, 3]]*3))
    con = K.contact_counts(f, f, ll, ll*1.2, ml, centers, o, nb, cc)
    checked('physical_vs_affine_expansion', np.array_equal(con[0], con[2]) and np.all(con[1] <= con[2]))
    checked('empty_reference_NaN', np.isnan(ratio(np.array([0]), np.array([0]))[0]))
    labels = (rng.uniform(size=(20, 21, 22)) > .7).astype(np.int32)
    spacing = np.array([1.1, 1.2, 1.3]); box = np.array(labels.shape)*spacing
    probes = np.array([[.1, 5, 6], [21.9, 11, 12], [12., 15, 1.2]])
    radii = np.array([2., 3., 5.])
    result = K.local_void_fraction_multi(labels, spacing, probes, radii)
    expected = np.stack([old.local_void_fraction(labels, spacing, probes, r) for r in radii])
    checked('local_void_exact_legacy', np.array_equal(result, expected))
    vox = (np.indices(labels.shape).reshape(3, -1).T + .5)*spacing
    for a, p0 in enumerate(probes):
        dd = np.sum((mi((vox-p0)/box)*box)**2, axis=1)
        for ri, rad in enumerate(radii):
            keep = dd <= rad**2
            checked(f'void_independent_bruteforce_{a}_{ri}', result[ri, a] == np.mean(labels.ravel()[keep] > 0))
    shifted = K.local_void_fraction_multi(labels, spacing, probes+box, radii)
    checked('void_PBC_translation', np.array_equal(result, shifted))
    pts = rng.uniform(0, 20, size=(120, 3)); tree = cKDTree(pts, boxsize=20)
    c = np.arange(23, dtype=np.int32); a, b = csr_block(tree, pts, c, 6)
    aa = [csr_block(tree, pts, sub, 6) for sub in np.array_split(c, 5)]
    checked('query_block_invariance', np.array_equal(b, np.concatenate([v[1] for v in aa]))
            and np.array_equal(np.diff(a), np.concatenate([np.diff(v[0]) for v in aa])))
    u = rng.normal(size=(12, 3)); u -= u.mean(axis=0)
    anchors = np.array([0, 1]); co = np.array([0, 3, 5]); cn = np.array([3, 4, 5, 4, 6], np.int32)
    s = K.cooperation_sums(u, anchors, co, cn)
    src = np.repeat(anchors, np.diff(co)); v = u[src]; w = u[cn]
    observed = np.sum(v*w)/np.sqrt(np.sum(v*v)*np.sum(w*w))
    checked('cooperation_additive_aggregation', abs(score(s.sum(axis=0))-observed) < 1e-14)
    class FakeCSR:
        def block(self, lo, hi): return co[lo:hi+1]-co[lo], cn[co[lo]:co[hi]]
    g = group_cooperation(u, anchors, FakeCSR(), s, np.zeros(2, int), 1, 789)[0]
    r2 = np.random.default_rng(789); un, inv = np.unique(cn, return_inverse=True); null = []
    for _ in range(32):
        wp = u[un[r2.permutation(len(un))]][inv]
        null.append(np.sum(v*wp)/np.sqrt(np.sum(v*v)*np.sum(wp*wp)))
    checked('permutation_weighted_compression_matches_legacy', np.allclose(g[:3], [observed, *np.quantile(null,[.05,.95])], atol=1e-14))
    jsave(HERE/('qa/parallel_kernel_tests.json' if parallel else 'qa/kernel_tests.json'), {'passed': True, 'checks': checks, 'elapsed_s': time.perf_counter()-start})
    print(f'{len(checks)} kernel/independent/PBC checks passed', flush=True)


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--parallel',action='store_true')
    main(p.parse_args().parallel)
