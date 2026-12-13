"""4096-center query blocks and disk CSR; no whole-system Python neighbor lists."""
from env_common import *
from scipy.spatial import cKDTree
from kernels import contact_counts, cooperation_sums


def blocks(n, size):
    for start in range(0, n, size): yield start, min(start + size, n)


def csr_block(tree, points, centers, cutoff, *, target_ids=None, mol=None):
    lists = tree.query_ball_point(points[centers], cutoff, return_sorted=True, workers=1)
    arrays = []
    for i, row in zip(centers, lists):
        j = np.asarray(row, dtype=np.int32)
        if target_ids is not None: j = target_ids[j]
        j = j[j != i] if mol is None else j[mol[j] != mol[i]]
        arrays.append(j)
    off = np.r_[0, np.cumsum([len(a) for a in arrays])].astype(np.int64)
    nbr = np.concatenate(arrays) if arrays else np.empty(0, np.int32)
    return off, nbr


def write_csr(path, tree, points, centers, cutoff, block_size, target_ids=None, mol=None):
    path = writable(path); path.parent.mkdir(parents=True, exist_ok=True)
    offsets = np.zeros(len(centers) + 1, np.int64)
    with path.with_suffix('.bin').open('wb') as f:
        for start, end in blocks(len(centers), block_size):
            off, nbr = csr_block(tree, points, centers[start:end], cutoff, target_ids=target_ids, mol=mol)
            nbr.tofile(f); offsets[start:end + 1] = off + offsets[start]
        f.flush(); os.fsync(f.fileno())
    np.save(path.with_suffix('.npy'), offsets)
    return int(offsets[-1])


class DiskCSR:
    def __init__(self, path):
        self.off = np.load(Path(path).with_suffix('.npy'), mmap_mode='r')
        n = int(self.off[-1]); p = Path(path).with_suffix('.bin')
        if p.stat().st_size != n * 4: raise ValueError('Truncated CSR neighbor file')
        self.nbr = np.memmap(p, dtype=np.int32, mode='r', shape=(n,)) if n else np.empty(0, np.int32)

    def block(self, start, end):
        lo, hi = int(self.off[start]), int(self.off[end])
        return np.asarray(self.off[start:end + 1]) - lo, np.asarray(self.nbr[lo:hi])

    def close(self):
        for a in (self.off, self.nbr):
            if isinstance(a, np.memmap): a._mmap.close()


def build_reference(path, frac, L, m, fi, time_ps, signature, block_size):
    path = writable(path); done = path / 'ready.json'
    if done.exists():
        meta = jload(done)
        if meta['run_signature'] != signature or meta['time_ps'] != time_ps:
            raise ValueError('Reference identity/signature mismatch')
        for key, value in meta['files'].items():
            if fingerprint(path / key) != value: raise ValueError('Reference checksum mismatch: ' + key)
        return meta
    if path.exists(): safe_remove_reference(path)
    path.mkdir(parents=True)
    np.save(path / 'frac.npy', frac); np.save(path / 'L.npy', L)
    points = frac * L; tree = cKDTree(points, boxsize=L)
    nnz = write_csr(path / 'heavy', tree, points, m['centers'], max(SETTINGS['d2_cutoffs_A']), block_size)
    del tree
    tree = cKDTree(points[m['allqh']], boxsize=L)
    cn = write_csr(path / 'cooperation', tree, points, m['qh'], SETTINGS['cooperation_cutoff_A'],
                   block_size, target_ids=m['allqh'], mol=m['heavy_mol'])
    meta = {'run_signature': signature, 'frame_index': fi, 'time_ps': time_ps,
            'neighbor_entries': nnz, 'cooperation_pairs': cn, 'query_block_max': block_size,
            'files': {p.name: fingerprint(p) for p in sorted(path.iterdir())}}
    jsave(done, meta)
    return meta


def contact_current(reference_path, frac, L, m, block_size):
    csr = DiskCSR(Path(reference_path) / 'heavy'); nc = len(m['centers'])
    atoms = np.zeros((3, nc), np.int32)
    try:
        for start, end in blocks(nc, block_size):
            off, nbr = csr.block(start, end)
            atoms[:, start:end] = contact_counts(frac, frac, L, L, m['heavy_mol'],
                m['centers'][start:end], off, nbr, np.array(SETTINGS['contact_cutoffs_A']))[0]
    finally: csr.close()
    return atoms.reshape(3, -1, 7).sum(axis=-1, dtype=np.int32)


def score(sums):
    den = np.sqrt(sums[..., 1] * sums[..., 2])
    out = np.full(den.shape, np.nan)
    return np.divide(sums[..., 0], den, out=out, where=den > 1e-15)


def group_cooperation(u, qh, csr, sums, groups, ngroup, seed):
    """Exact legacy vector-permutation null using sufficient pair weights."""
    result = np.full((ngroup, 5), np.nan)
    rng = np.random.default_rng(seed)
    for group in range(ngroup):
        sel = np.flatnonzero(groups == group)
        if not len(sel): continue
        # Sites of each chain/segment are contiguous in the shared map.
        if np.any(np.diff(sel) != 1): raise ValueError('Expected contiguous fixed groups')
        off, nbr = csr.block(sel[0], sel[-1] + 1)
        count = np.diff(off); src = np.repeat(sel, count)
        unique, inv, weights = np.unique(nbr, return_inverse=True, return_counts=True)
        s = sums[sel].sum(axis=0); obs = score(s)
        result[group, [0, 3, 4]] = [obs, len(nbr), len(unique)]
        if len(unique) <= 1 or s[1] <= 0: continue
        partner_weighted_v = np.stack([np.bincount(inv, weights=u[qh[src], ax], minlength=len(unique))
                                       for ax in range(3)], axis=1)
        null = []
        for _ in range(SETTINGS['cooperation_permutations']):
            w = u[unique[rng.permutation(len(unique))]]
            den = np.sqrt(s[1] * np.sum(weights * np.sum(w*w, axis=1)))
            if den > 1e-15: null.append(np.sum(partner_weighted_v * w) / den)
        if null: result[group, 1:3] = np.quantile(null, [.05, .95])
    return result


def calculate_cooperation(ref_path, ref_frac, frac, L, m, fi, di):
    u = mi(frac - ref_frac) * L; u -= u.mean(axis=0)
    csr = DiskCSR(Path(ref_path) / 'cooperation')
    try:
        s = cooperation_sums(u, m['qh'], csr.off, csr.nbr)
        counts = np.diff(csr.off).astype(np.int32)
        seed = np.random.SeedSequence([SETTINGS['seed'], fi, di]).generate_state(2)
        chain = group_cooperation(u, m['qh'], csr, s, m['site_mol'] - 1, 50, int(seed[0]))
        seg = group_cooperation(u, m['qh'], csr, s, m['segment_group0'], 1000, int(seed[1]))
        return s, counts, score(s), chain, seg.reshape(50, 20, 5)
    finally: csr.close()
