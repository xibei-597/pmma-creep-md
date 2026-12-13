"""Step-4-only writes and bounded per-frame storage; shared/legacy inputs read-only."""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parents[1]
STUDY = HERE.parent
ROOT = STUDY.parent
sys.dont_write_bytecode = True
os.environ['NUMBA_CACHE_DIR'] = str(HERE / 'runtime_cache')
os.environ['MPLCONFIGDIR'] = str(HERE / 'runtime_cache/matplotlib')
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['NUMBA_NUM_THREADS'] = '4'
import numpy as np

SETTINGS = {
    'schema_version': 1, 'increments_ps': [2, 10], 'd2_cutoffs_A': [5., 6.],
    'contact_cutoffs_A': [4., 4.5, 5.], 'void_local_radii_A': [6., 8., 10.],
    'cooperation_cutoff_A': 10., 'cooperation_permutations': 32, 'seed': 20260928,
    'voxel_A': 1.5, 'probe_A': .5, 'minimum_void_A3': 27., 'large_void_A3': 1000.,
    'center_block': 4096, 'd2_condition_limit': 1e6,
    'd2_kernel': 'parallel_kernels.fit_nonaffine; independent centers; fastmath=False',
    'numba_thread_limit': 4, 'numba_threads': 4, 'blas_threads': 1,
    'segment_edges_index0': np.rint(np.linspace(0, 1999, 21)).astype(int).tolist(),
    'segment_assignment': 'anchor left-closed/right-open, last closed; no duplicate sites',
    'float_storage': 'float32 atom/site metrics; float64 geometry/additive sums',
}


def writable(path):
    p = Path(path).resolve()
    if not p.is_relative_to(HERE.resolve()) or p == HERE.resolve():
        raise ValueError(f'Writes restricted to step4 descendants: {p}')
    return p


def clean(v):
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, np.generic): return clean(v.item())
    if isinstance(v, Path): return str(v)
    if isinstance(v, float) and not np.isfinite(v): return None
    return v


def jsave(path, value):
    p = writable(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(clean(value), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)


def jload(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def savez(path, **arrays):
    p = writable(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def table(path, data):
    p = writable(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = None
        for r in data:
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(r)); w.writeheader()
            w.writerow(clean(r))


def fingerprint(path, digest=True):
    p = Path(path).resolve(); s = p.stat()
    result = {'path': str(p), 'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}
    if digest:
        h = hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
        result['sha256'] = h.hexdigest()
    return result


def digest_object(obj):
    return hashlib.sha256(json.dumps(clean(obj), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def pipeline():
    p = STUDY / 'shared/pipeline.py'
    if not p.exists(): raise RuntimeError('Awaiting shared/pipeline.py; no private fallback mapping.')
    m = module('all50_shared_pipeline_for_step4', p)
    os.environ['NUMBA_CACHE_DIR'] = str(HERE / 'runtime_cache')
    import numba
    numba.config.CACHE_DIR = str(HERE / 'runtime_cache')
    return m


def old_kernels():
    return module('readonly_legacy_step4_kernels', ROOT / 'atomic_environment_step4_v1/src/kernels.py')


def fast_reader(shared):
    """Only use the shared accelerated parser if its exact implementation is verified."""
    import pandas
    path=STUDY/'shared/raw_fast.py';qa=jload(STUDY/'shared/raw_reader_qa.json')
    if not qa.get('passed') or qa['implementation'] != fingerprint(path):
        raise ValueError('Fast reader implementation lacks matching passed QA')
    if qa['reference_implementation'] != fingerprint(STUDY/'shared/pipeline.py'):
        raise ValueError('Fast reader reference implementation has changed')
    if qa['pandas_version'] != pandas.__version__ or qa['float_precision'] != 'round_trip':
        raise ValueError('Fast reader pandas/parser version differs from verified QA')
    sys.modules['pipeline']=shared
    return module('all50_verified_raw_fast_for_step4',path)


def mi(x): return x - np.rint(x)


def safe_remove_reference(path):
    p = writable(path)
    if p.parent.name != 'references' or not p.name.startswith('frame_'):
        raise ValueError(f'Only reference frame directories can be pruned: {p}')
    if p.exists(): shutil.rmtree(p)


def mapping(shared):
    raw = shared.load_mapping()
    required = ('atom_identity', 'backbone_ids', 'site_ids', 'site_mol',
                'site_backbone_index_1based', 'heavy_ids')
    m = {k: np.asarray(raw[k]).copy() for k in required}
    ident = m['atom_identity']; ids = m['heavy_ids']; ns = len(ids)
    assert ident.shape == (750000, 3) and ns == 49950 and ids.shape == (ns, 7)
    assert np.array_equal(ident[:, 0], np.arange(1, 750001))
    assert np.array_equal(np.bincount(m['site_mol'], minlength=51)[1:], np.full(50, 999))
    assert len(np.unique(ids)) == ids.size == 349650
    assert np.array_equal(ids, m['site_ids'][:, [0, 1, 3, 4, 5, 6, 7]])
    assert np.array_equal(ident[ids - 1, 2], np.tile(np.arange(1, 8), (ns, 1)))
    assert np.array_equal(ident[ids - 1, 1], np.repeat(m['site_mol'][:, None], 7, axis=1))
    heavy_idx = np.flatnonzero(ident[:, 2] <= 7).astype(np.int32)
    assert len(heavy_idx) == 350000
    lookup = np.full(750000, -1, np.int32); lookup[heavy_idx] = np.arange(len(heavy_idx))
    m['heavy_atom_ids'] = heavy_idx + 1
    m['centers'] = lookup[ids.ravel() - 1]
    m['qh'] = lookup[m['site_ids'][:, 1] - 1]
    m['allqh'] = np.flatnonzero(ident[heavy_idx, 2] == 2).astype(np.int32)
    m['heavy_mol'] = ident[heavy_idx, 1]
    edges = np.array(SETTINGS['segment_edges_index0'])
    seg = np.minimum(np.searchsorted(edges, m['site_backbone_index_1based'] - 1, side='right') - 1, 19)
    assert seg.min() >= 0
    m['segment_id_1based'] = (seg + 1).astype(np.int32)
    m['segment_edges_index0'] = edges
    m['segment_group0'] = ((m['site_mol'] - 1) * 20 + seg).astype(np.int32)
    m['excluded_heavy_atom_ids'] = np.setdiff1d(m['heavy_atom_ids'], ids.ravel())
    return m


def manifest(shared, condition, m):
    cfg = shared.condition(condition)
    inputs = [STUDY / 'shared/topology.npz', STUDY / 'shared/CONTRACT.md',
              Path(cfg['index_path']), Path(cfg['force_field_file']), STUDY / 'shared/mapping_audit.json',
              STUDY / 'shared/raw_reader_qa.json']
    sources = [STUDY / 'shared/pipeline.py', STUDY / 'shared/raw_fast.py', *[HERE / 'src' / name for name in
                ('env_common.py', 'kernels.py', 'parallel_kernels.py', 'neighbors.py', 'voids.py', 'extract.py')],
               ROOT / 'atomic_environment_step4_v1/src/kernels.py',
               ROOT / 'void_analysis_v1/src/pmma_void_analysis/voxel.py',
               ROOT / 'void_analysis_v1/src/pmma_void_analysis/forcefield.py']
    import scipy, numba, pandas
    body = {'condition': condition, 'registry': cfg, 'settings': SETTINGS,
            'inputs': [fingerprint(p) for p in inputs],
            'source': fingerprint(cfg['trajectory_file'], False),
            'implementation': [fingerprint(p) for p in sources],
            'versions': {'numpy': np.__version__, 'scipy': scipy.__version__, 'numba': numba.__version__, 'pandas': pandas.__version__,
                         'numba_threading_layer': numba.threading_layer(), 'numba_active_threads': numba.get_num_threads()},
            'raw_reader': 'shared/raw_fast.py:load_frame; pandas C float_precision=round_trip; passed bitwise QA required',
            'sites': len(m['site_mol']), 'center_atoms': len(m['centers']),
            'raw_hash_policy': 'size/mtime + indexed headers and complete identity per processed frame'}
    body['run_signature'] = digest_object(body)
    return clean(body)


def ratio(num, den):
    out = np.full(np.broadcast_shapes(np.shape(num), np.shape(den)), np.nan)
    return np.divide(num, den, out=out, where=np.asarray(den) > 0)
