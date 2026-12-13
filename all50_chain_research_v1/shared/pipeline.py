"""Read-only PMMA sources and common identities for the all-chain study.

All atom arrays use actual IDs.  No geometry is inferred from atom proximity.
Coordinates returned by load_frame are wrapped Angstrom coordinates in the
original instantaneous box, not the centered visualization trajectories.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import importlib.util
import json
import mmap
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
os.environ.setdefault('NUMBA_CACHE_DIR', str(STUDY / 'runtime_cache'))
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

import numpy as np

BASE = 'MD_373K_150MPa'
CHAINS = list(range(1, 51))
CONDITIONS = [BASE, 'MD_373K_155MPa', 'MD_373K_165MPa', 'MD_333K_165MPa', 'MD_353K_165MPa', 'MD_343K_150MPa']
NAMES = ['previous_CH2', 'quaternary_C', 'following_CH2', 'alpha_C', 'carbonyl_C', 'carbonyl_O', 'ester_O', 'methoxy_C', 'alpha_H1', 'alpha_H2', 'alpha_H3', 'methoxy_H1', 'methoxy_H2', 'methoxy_H3']


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


BG = module('all50_legacy_backbone_geometry', ROOT / 'backbone_local_mechanism_steps12_v1/src/kernels.py')
SG = module('all50_legacy_sidegroup_geometry', ROOT / 'sidegroup_motion_step3_v1/src/common.py')


def mi(x):
    return x - np.rint(x)


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def jsave(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def table(path, records):
    path = Path(path)
    records = list(records)
    if not records:
        raise ValueError(f'Empty table has no defined schema: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in records for k in r))
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in records:
            w.writerow(clean(row))
    os.replace(tmp, path)


def fingerprint(path, digest=False):
    path = Path(path)
    s = path.stat()
    result = {'path': str(path.resolve()), 'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}
    if digest:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
                h.update(block)
        result['sha256'] = h.hexdigest()
    return result


@lru_cache(maxsize=1)
def registry():
    source = ROOT / 'cross_condition_mechanism_step5_v1/tables/condition_registry.csv'
    result = {}
    for r in rows(source):
        if r['condition'] not in CONDITIONS:
            continue
        for k in ['T_K', 'sigma_MPa', 't12_ps', 't23_ps', 'onset_ps', 'tc_ps', 't23_lower_ps', 't23_upper_ps', 'last_frame_ps']:
            r[k] = float(r[k])
        for k in ['analyzed_frames', 'main_frames']:
            r[k] = int(r[k])
        result[r['condition']] = r
    if set(result) != set(CONDITIONS):
        raise ValueError('The inherited six-condition registry is incomplete')
    return result


def condition(c=BASE):
    return dict(registry()[c])


@lru_cache(maxsize=6)
def trajectory_index(c):
    r = condition(c)
    index = json.loads(Path(r['index_path']).read_text(encoding='utf-8'))
    actual = fingerprint(r['trajectory_file'])
    if index['size_bytes'] != actual['bytes'] or index['mtime_ns'] != actual['mtime_ns']:
        raise ValueError(f'Stale trajectory index: {c}')
    frames = index['frames']
    steps = np.array([f['timestep'] for f in frames])
    if len(steps) < 2 or steps[0] != 0 or not np.all(np.diff(steps) == 2000):
        raise ValueError(f'Unexpected trajectory time grid: {c}')
    return index


def frame_indices(c=BASE):
    r = condition(c)
    ids = [i for i, f in enumerate(trajectory_index(c)['frames']) if f['timestep'] / 1000 <= r['tc_ps']]
    if len(ids) != r['analyzed_frames']:
        raise ValueError(f'Frame coverage differs from inherited stage registry: {c}')
    return ids


def load_frame(c, fi):
    cfg = condition(c)
    index = trajectory_index(c)
    frames = index['frames']
    rec = frames[fi]
    path = Path(cfg['trajectory_file'])
    end = frames[fi + 1]['offset'] if fi + 1 < len(frames) else path.stat().st_size
    with path.open('rb') as f:
        f.seek(rec['offset'])
        header = [f.readline().strip() for _ in range(9)]
        if header[0] != b'ITEM: TIMESTEP' or header[2] != b'ITEM: NUMBER OF ATOMS':
            raise ValueError((c, fi, 'Invalid frame header'))
        if header[4] != b'ITEM: BOX BOUNDS pp pp pp' or header[8] != b'ITEM: ATOMS id mol type x y z':
            raise ValueError((c, fi, 'Unsupported source box/columns'))
        raw = f.read(end - f.tell())
    a = np.fromstring(raw.decode('ascii'), sep=' ').reshape(-1, 6)
    del raw
    if len(a) != int(header[3]) or len(a) != 750000:
        raise ValueError((c, fi, 'Unexpected atom count'))
    ids = a[:, 0].astype(np.int64)
    if ids.min() != 1 or ids.max() != len(a) or not np.all(a[:, 0] == ids):
        raise ValueError((c, fi, 'Atom IDs out of range'))
    count = np.bincount(ids, minlength=len(a) + 1)
    if not np.all(count[1:] == 1):
        raise ValueError((c, fi, 'Duplicate or missing atom IDs'))
    if not np.array_equal(ids, np.arange(1, len(a) + 1)):
        ordered = np.empty_like(a)
        ordered[ids - 1] = a
        a = ordered
    if not np.isfinite(a).all():
        raise ValueError((c, fi, 'Non-finite atom data'))
    bounds = np.array([list(map(float, h.split())) for h in header[5:8]])
    if bounds.shape != (3, 2) or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError((c, fi, 'Invalid box'))
    step = int(header[1])
    if step != rec['timestep']:
        raise ValueError((c, fi, 'Frame index/header mismatch'))
    return a, bounds, step / 1000


def main_mask(times, c=BASE):
    return np.asarray(times) < condition(c)['onset_ps']


def stage_windows(c=BASE):
    r = condition(c)
    last = lambda t: 2 * (int(np.ceil(t / 2)) - 1)
    a, b = last(r['t23_ps']), last(r['onset_ps'])
    return {'baseline': (20., 40.), 'pre_acceleration': (a - 20., float(a)), 'late_pre_onset': (b - 20., float(b))}


def iter_sections(path, names):
    """Read one original topology section at a time, limiting peak memory."""
    with Path(path).open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        heads = list(re.finditer(rb'(?m)^([A-Za-z][A-Za-z ]+)(?: #[^\r\n]*)?\r?\n', mm))
        sec = {m.group(1).decode(): (m.end(), heads[i + 1].start() if i + 1 < len(heads) else len(mm)) for i, m in enumerate(heads)}
        for name in names:
            start, end = sec[name]
            raw = mm[start:end].strip()
            width = len(raw.split(b'\n', 1)[0].split())
            a = np.fromstring(raw.decode('ascii'), sep=' ', dtype=float if name == 'Atoms' else np.int64).reshape(-1, width)
            del raw
            yield name, a


def canonical_interactions(a):
    q = a[:, 2:].astype(np.int32)
    rev = q[:, 0] > q[:, -1]
    q[rev] = q[rev, ::-1]
    result = np.column_stack((q, a[:, 1].astype(np.int32)))
    return result[np.lexsort(result[:, ::-1].T)]


def array_digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def atom_identity(a):
    r = a[:, :3].astype(np.int32)
    r = r[np.argsort(r[:, 0])]
    if r.shape != (750000, 3) or not np.array_equal(r[:, 0], np.arange(1, 750001)):
        raise ValueError('Original topology IDs/count are not the expected 750000 atoms')
    m, n = np.unique(r[:, 1], return_counts=True)
    if not np.array_equal(m, CHAINS) or not np.all(n == 15000):
        raise ValueError('Original topology does not have 50 chains of 15000 atoms')
    return r


def prepare_mapping():
    started = time.monotonic()
    top = Path(condition(BASE)['topology_file'])
    manifest_path = HERE / 'mapping_audit.json'
    cache_path = HERE / 'topology.npz'
    source = fingerprint(top, True)
    version = fingerprint(__file__, True)['sha256']
    if manifest_path.exists() and cache_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        if old.get('passed') and old.get('source') == source and old.get('implementation_sha256') == version and old.get('cache') == fingerprint(cache_path, True):
            print('Common 50-chain mapping already verified', flush=True)
            return old
    identity = None
    bonds = None
    section_hashes = {}
    for name, a in iter_sections(top, ['Atoms', 'Bonds']):
        if name == 'Atoms':
            identity = atom_identity(a)
            section_hashes[name] = array_digest(identity)
        else:
            bonds = a.astype(np.int32)
            section_hashes[name] = array_digest(canonical_interactions(a))
        del a
    types = np.r_[0, identity[:, 2]]
    mols = np.r_[0, identity[:, 1]]
    ends = bonds[:, 2:4]
    if not np.all(mols[ends[:, 0]] == mols[ends[:, 1]]):
        raise ValueError('Unexpected intermolecular covalent bond')
    source_ids = np.concatenate((ends[:, 0], ends[:, 1]))
    dest_ids = np.concatenate((ends[:, 1], ends[:, 0]))
    perm = np.argsort(source_ids, kind='stable')
    adjacency = dest_ids[perm]
    offsets = np.r_[0, np.cumsum(np.bincount(source_ids, minlength=750001))]
    bb = bonds[bonds[:, 1] == 1, 2:4]
    bb_adj = {}
    for x, y in bb:
        bb_adj.setdefault(int(x), []).append(int(y))
        bb_adj.setdefault(int(y), []).append(int(x))
    all_backbone = []
    all_sites, all_mols, all_index, excluded = [], [], [], []
    def neighbor(a, tp, count=1):
        ns = adjacency[offsets[a]:offsets[a + 1]]
        result = np.sort(ns[types[ns] == tp])
        if len(result) != count:
            raise ValueError(f'Unexpected bonded neighbors: atom={a}, type={tp}, count={len(result)}')
        return result.tolist() if count > 1 else int(result[0])
    for mol in CHAINS:
        ids = identity[identity[:, 1] == mol, 0]
        candidates = [int(x) for x in ids if int(x) in bb_adj]
        terminals = sorted(x for x in candidates if len(bb_adj[x]) == 1)
        if len(candidates) != 2000 or len(terminals) != 2:
            raise ValueError((mol, 'Backbone is not a simple 2000-atom chain'))
        order, previous, now = [], None, terminals[0]
        while True:
            order.append(now)
            nxt = [x for x in bb_adj[now] if x != previous]
            if not nxt:
                break
            if len(nxt) != 1 or len(order) > 2000:
                raise ValueError((mol, 'Branched/cyclic backbone'))
            previous, now = now, nxt[0]
        if len(order) != 2000 or len(set(order)) != 2000 or now != terminals[-1]:
            raise ValueError((mol, 'Incomplete backbone traversal'))
        all_backbone.append(order)
        count = 0
        for k, q in enumerate(order):
            if types[q] != 2:
                continue
            if k in (0, len(order) - 1):
                excluded.append({'molecule_id': mol, 'q_atom_id': q, 'backbone_index_1based': k + 1, 'reason': 'Terminal quaternary C lacks two backbone neighbors for the inherited local frame'})
                continue
            prev, following = order[k - 1], order[k + 1]
            if types[prev] != 1 or types[following] != 1:
                raise ValueError((mol, q, 'Nonalternating backbone'))
            ca, cc = neighbor(q, 3), neighbor(q, 4)
            oc, os_ = neighbor(cc, 5), neighbor(cc, 6)
            cm = neighbor(os_, 7)
            ha, hm = neighbor(ca, 9, 3), neighbor(cm, 10, 3)
            all_sites.append([prev, q, following, ca, cc, oc, os_, cm, *ha, *hm])
            all_mols.append(mol)
            all_index.append(k + 1)
            count += 1
        if count != 999:
            raise ValueError((mol, 'Expected 999 internal rotor sites'))
    del bb_adj, adjacency, source_ids, dest_ids, perm, offsets, bonds, bb
    gc.collect()
    backbone_ids = np.asarray(all_backbone, dtype=np.int32)
    site_ids = np.asarray(all_sites, dtype=np.int32)
    site_mol = np.asarray(all_mols, dtype=np.int32)
    site_index = np.asarray(all_index, dtype=np.int32)
    heavy_ids = site_ids[:, [0, 1, 3, 4, 5, 6, 7]]
    if site_ids.shape != (49950, 14) or len(np.unique(heavy_ids)) != heavy_ids.size:
        raise ValueError('Site mapping has duplicate heavy atoms or wrong coverage')
    if not np.array_equal(types[heavy_ids], np.tile(np.arange(1, 8), (49950, 1))):
        raise ValueError('Heavy atom type mapping mismatch')
    kinds = {'ester_root': [0, 1, 4, 6], 'ester_carbonyl': [0, 1, 4, 5], 'ester_plane': [1, 4, 6, 7]}
    for j in range(3):
        kinds['alpha_methyl_' + str(j + 1)] = [0, 1, 3, 8 + j]
        kinds['ester_methyl_' + str(j + 1)] = [4, 6, 7, 11 + j]
    wanted = np.concatenate([site_ids[:, idx] for idx in kinds.values()])
    reverse = wanted[:, 0] > wanted[:, -1]
    wanted[reverse] = wanted[reverse, ::-1]
    keydtype = np.dtype([(x, np.int32) for x in ['a', 'b', 'c', 'd']])
    wanted_keys = np.ascontiguousarray(wanted).view(keydtype).reshape(-1)
    torsion_matches = {}
    for name, a in iter_sections(top, ['Angles', 'Dihedrals']):
        canonical = canonical_interactions(a)
        section_hashes[name] = array_digest(canonical)
        if name == 'Dihedrals':
            keys = np.ascontiguousarray(canonical[:, :4]).view(keydtype).reshape(-1)
            pos = np.searchsorted(keys, wanted_keys)
            if np.any(pos >= len(keys)) or not np.array_equal(keys[pos], wanted_keys):
                raise ValueError('Some measured sidegroup torsions are absent from the original Dihedrals section')
            matched = canonical[pos, -1].reshape(len(kinds), len(site_ids))
            torsion_matches = {kind: {'matched': len(site_ids), 'interaction_types': np.unique(matched[j]).tolist()} for j, kind in enumerate(kinds)}
            del keys, pos, matched
        del a, canonical
        gc.collect()
    regressions = []
    old_map = rows(ROOT / 'sidegroup_motion_step3_v1/tables/sidegroup_atom_map.csv')
    for mol in (41, 13, 27):
        old = [r for r in old_map if int(r['molecule_id']) == mol]
        old_ids = np.array([[int(r[n + '_id']) for n in NAMES] for r in old])
        old_order = np.array([int(r['backbone_index_1based']) for r in old])
        use = site_mol == mol
        if not np.array_equal(old_ids, site_ids[use]) or not np.array_equal(old_order, site_index[use]):
            raise ValueError((mol, 'Legacy sidegroup mapping differs'))
        regressions.append({'molecule_id': mol, 'sites': len(old), 'exact_atom_id_match': True})
    HERE.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name('topology.pending.npz')
    np.savez_compressed(tmp, atom_identity=identity, backbone_ids=backbone_ids, site_ids=site_ids, site_mol=site_mol, site_backbone_index_1based=site_index, heavy_ids=heavy_ids)
    os.replace(tmp, cache_path)
    table(HERE / 'excluded_terminal_sites.csv', excluded)
    audit = {'passed': True, 'source': source, 'implementation_sha256': version, 'cache': fingerprint(cache_path, True), 'chains': CHAINS, 'atom_count': len(identity), 'backbone_atoms_per_chain': 2000, 'internal_sites_per_chain': 999, 'internal_sites': len(site_ids), 'excluded_terminal_sites': len(excluded), 'unique_site_heavy_atoms': heavy_ids.size, 'torsions': torsion_matches, 'legacy_regressions': regressions, 'canonical_section_sha256': section_hashes, 'elapsed_s': time.monotonic() - started}
    jsave(manifest_path, audit)
    load_mapping.cache_clear()
    print(f'Common mapping verified: 50 chains, {len(site_ids)} internal sites; {audit["elapsed_s"]:.1f} s', flush=True)
    return audit


@lru_cache(maxsize=1)
def load_mapping():
    path = HERE / 'topology.npz'
    audit = HERE / 'mapping_audit.json'
    if not path.exists() or not audit.exists():
        raise RuntimeError('Common mapping is not ready; run shared/pipeline.py prepare first')
    record = json.loads(audit.read_text(encoding='utf-8'))
    if not record.get('passed') or record['cache'] != fingerprint(path, True):
        raise ValueError('Common mapping has not passed or has changed since verification')
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def audit_conditions():
    base_audit = json.loads((HERE / 'mapping_audit.json').read_text(encoding='utf-8'))
    mapping = load_mapping()
    topo_audits, results = {}, []
    base_ff = Path(condition(BASE)['force_field_file']).read_text(encoding='utf-8').replace('\r\n', '\n')
    for c in CONDITIONS:
        cfg = condition(c)
        top = cfg['topology_file']
        if top not in topo_audits:
            h = {}
            if Path(top).resolve() == Path(condition(BASE)['topology_file']).resolve():
                h = base_audit['canonical_section_sha256']
            else:
                for name, a in iter_sections(top, ['Atoms', 'Bonds', 'Angles', 'Dihedrals']):
                    value = atom_identity(a) if name == 'Atoms' else canonical_interactions(a)
                    h[name] = array_digest(value)
                    del a, value
                    gc.collect()
            if h != base_audit['canonical_section_sha256']:
                raise ValueError((c, 'Topology identity/interaction mismatch across conditions'))
            topo_audits[top] = {'source': fingerprint(top, True), 'canonical_section_sha256': h, 'matches_reference': True}
        ff = Path(cfg['force_field_file']).read_text(encoding='utf-8').replace('\r\n', '\n')
        if ff != base_ff:
            raise ValueError((c, 'Force-field file differs beyond newline convention'))
        fi = frame_indices(c)
        a, bounds, t = load_frame(c, 0)
        if not np.array_equal(a[:, :3], mapping['atom_identity']):
            raise ValueError((c, 'Initial raw atom identities differ from topology'))
        b = a[mapping['backbone_ids'] - 1, 3:6]
        L = bounds[:, 1] - bounds[:, 0]
        bv = mi(np.diff(b, axis=1) / L) * L
        lengths = np.linalg.norm(bv, axis=-1)
        if not np.isfinite(lengths).all() or lengths.min() <= 0:
            raise ValueError((c, 'Invalid initial backbone bond length'))
        results.append({'condition': c, 'raw_source': fingerprint(cfg['trajectory_file']), 'topology': topo_audits[top]['source'], 'index': fingerprint(cfg['index_path'], True), 'force_field': fingerprint(cfg['force_field_file'], True), 'chains': CHAINS, 'frames_through_tc': len(fi), 'main_frames': int(sum(trajectory_index(c)['frames'][i]['timestep'] / 1000 < cfg['onset_ps'] for i in fi)), 'onset_ps': cfg['onset_ps'], 'tc_ps': cfg['tc_ps'], 'topology_matches_reference': True, 'force_field_matches_reference': True, 'initial_atom_identity_verified': True, 'initial_max_backbone_bond_A': float(lengths.max())})
        del a, b, bv
        print(c, '50-chain identity / source coverage verified', flush=True)
    audit = {'passed': True, 'conditions': results, 'topologies': topo_audits, 'note': 'Initial frame plus original topology verification. Each scientific stage still verifies all processed frame identities/coordinates and records actual coverage.'}
    jsave(HERE / 'condition_audit.json', audit)
    return audit


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'audit-conditions'])
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare_mapping()
    else:
        audit_conditions()
