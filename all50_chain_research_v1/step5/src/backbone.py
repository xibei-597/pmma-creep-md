"""Recoverable full-50-chain backbone measurements for the six fixed conditions."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
STUDY = HERE.parent
sys.path.insert(0, str(STUDY / 'shared'))
import pipeline as P
import numpy as np
from geometry import shapley_internal

EDGES = np.round(np.linspace(0, 1999, 21)).astype(int)
DECOMPOSITION_KEYS = ['delta_R_A', 'length_R_A', 'direction_R_A', 'delta_abs_z_A', 'length_abs_z_A', 'direction_abs_z_A']


def destination(c, limit=None):
    return HERE / ('smoke_backbone' if limit else 'backbone') / c


def extract(c, limit=None):
    started = time.monotonic()
    out = destination(c, limit)
    out.mkdir(parents=True, exist_ok=True)
    cfg = P.condition(c)
    frames = P.frame_indices(c)
    if limit:
        frames = frames[:limit]
    nt = len(frames)
    mapping = P.load_mapping()
    stamp = {'source': P.fingerprint(cfg['trajectory_file']), 'mapping': P.fingerprint(STUDY / 'shared/topology.npz', True), 'implementation': P.fingerprint(__file__, True), 'nt': nt, 'condition': c, 'limit': limit}
    done_path = out / 'extraction_complete.json'
    if done_path.exists():
        old = json.loads(done_path.read_text(encoding='utf-8'))
        if old.get('passed') and old.get('signature') == stamp and all(P.fingerprint(out / name, True) == fp for name, fp in old['files'].items()):
            print(c, 'backbone extraction already verified', flush=True)
            return old
        raise ValueError(f'Completed backbone output differs from its verified signature: {out}')
    checkpoint_path = out / 'progress.json'
    specs = {'coordinates_A.npy': ((nt, 50, 2000, 3), np.float64), 'boxes_A.npy': ((nt, 3, 2), np.float64), 'times_ps.npy': ((nt,), np.float64), 'frame_audit.npy': ((nt, 3), np.float64)}
    count = 0
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding='utf-8'))
        if checkpoint['signature'] != stamp:
            raise ValueError('Backbone checkpoint signature changed; preserve old outputs and use a new run version')
        count = int(checkpoint['completed_frames'])
    arrays = {}
    for name, (shape, dtype) in specs.items():
        path = out / name
        arrays[name] = np.lib.format.open_memmap(path, mode='r+' if count else 'w+', dtype=dtype, shape=shape)
        if arrays[name].shape != shape:
            raise ValueError(f'Checkpoint array shape mismatch: {name}')
    for oi in range(count, nt):
        a, bounds, t = P.load_frame(c, frames[oi])
        if not np.array_equal(a[:, :3], mapping['atom_identity']):
            raise ValueError((c, oi, 'Source identities differ from mapped topology'))
        L = bounds[:, 1] - bounds[:, 0]
        raw = a[mapping['backbone_ids'] - 1, 3:6]
        bv = P.mi(np.diff(raw, axis=1) / L) * L
        lengths = np.linalg.norm(bv, axis=-1)
        if not np.isfinite(lengths).all() or lengths.min() <= 1e-10:
            raise ValueError((c, oi, 'Invalid backbone geometry'))
        x = np.concatenate((np.zeros((50, 1, 3)), np.cumsum(bv, axis=1)), axis=1)
        x -= x.mean(axis=1, keepdims=True)
        error = float(np.max(np.abs(np.diff(x, axis=1) - bv)))
        if error > 1e-8:
            raise ValueError((c, oi, 'Unwrapping failed closure'))
        arrays['coordinates_A.npy'][oi] = x
        arrays['boxes_A.npy'][oi] = bounds
        arrays['times_ps.npy'][oi] = t
        arrays['frame_audit.npy'][oi] = [lengths.min(), lengths.max(), error]
        if oi % 10 == 0 or oi == nt - 1:
            for v in arrays.values():
                v.flush()
            P.jsave(checkpoint_path, {'signature': stamp, 'completed_frames': oi + 1, 'total_frames': nt, 'time_ps': t, 'pid': os.getpid(), 'running': oi != nt - 1, 'elapsed_s_this_invocation': time.monotonic() - started})
            print(c, f'backbones {oi+1}/{nt}, elapsed {time.monotonic()-started:.1f}s', flush=True)
            # Release mapped resident pages on Windows after each checkpoint.
            # Keeping a multi-GB mapping alive can inflate the working set even
            # though each numeric operation processes just one frame.
            if oi != nt - 1:
                for v in arrays.values():
                    v._mmap.close()
                arrays = {name: np.lib.format.open_memmap(out / name, mode='r+') for name in specs}
        del a, raw, bv, lengths, x
    regression = []
    sample = sorted({0, min(15, nt - 1), nt // 2, nt - 1})
    for mol in (41, 13, 27):
        prior = P.ROOT / 'same_chain_cross_conditions_v1/trajectories' / c / f'chain_{mol:02d}/backbone_frames.npz'
        with np.load(prior, allow_pickle=False) as z:
            if not np.array_equal(mapping['backbone_ids'][mol - 1], z['backbone_atom_ids']):
                raise ValueError((c, mol, 'Legacy backbone IDs mismatch'))
            err = float(np.max(np.abs(arrays['coordinates_A.npy'][sample, mol - 1] - z['coordinates_A'][sample])))
            if err > 1e-8:
                raise ValueError((c, mol, 'Legacy centered coordinates mismatch', err))
            regression.append({'molecule_id': mol, 'sample_frame_indices': sample, 'max_error_A': err})
    for v in arrays.values():
        v.flush()
    if P.fingerprint(cfg['trajectory_file']) != stamp['source']:
        raise ValueError('Raw source changed during extraction')
    result = {'passed': True, 'full_run': limit is None, 'signature': stamp, 'files': {n: P.fingerprint(out / n, True) for n in specs}, 'frame_count': nt, 'chains': P.CHAINS, 'legacy_regressions': regression, 'elapsed_s': time.monotonic() - started}
    P.jsave(done_path, result)
    return result


def pair_decomposition(x, first, second):
    total = len(first) * len(second)
    if total == 0:
        return {'snapshot_pairs': 0}
    sums = {k: 0. for k in DECOMPOSITION_KEYS}
    sums.update({f'shapley_{k}_R_A': 0. for k in ['length', 'angle', 'torsion']})
    maxclosure = 0.
    for start in range(0, total, 128):
        flat = np.arange(start, min(start + 128, total))
        x0, x1 = x[first[flat // len(second)]], x[second[flat % len(second)]]
        v = P.BG.chord_decomposition(x0, x1)
        for k in DECOMPOSITION_KEYS:
            sums[k] += float(v[k].sum())
        int0, int1 = P.BG.internal_coordinates(x0), P.BG.internal_coordinates(x1)
        sh = shapley_internal(*int0, *int1)
        err = float(np.max(np.abs(sh[:, :3].sum(axis=1) - v['delta_R_A'])))
        maxclosure = max(maxclosure, err)
        if err > 2e-7:
            raise ValueError(('Geometric Shapley closure', err))
        for j, k in enumerate(['length', 'angle', 'torsion']):
            sums[f'shapley_{k}_R_A'] += float(sh[:, j].sum())
    return {'snapshot_pairs': total, **{k: v / total for k, v in sums.items()}, 'max_closure_error_A': maxclosure}


def analyze_chain(c, mol):
    started = time.monotonic()
    root = destination(c)
    source = json.loads((root / 'extraction_complete.json').read_text(encoding='utf-8'))
    if not source['passed'] or not source['full_run']:
        raise ValueError('A smoke/unfinished extraction cannot be analyzed as full data')
    out = HERE / 'geometry' / c / f'chain_{mol:02d}'
    out.mkdir(parents=True, exist_ok=True)
    signature = {'extraction': P.fingerprint(root / 'extraction_complete.json', True), 'analysis': P.fingerprint(__file__, True), 'geometry': P.fingerprint(Path(__file__).with_name('geometry.py'), True), 'chain': mol}
    done_path = out / 'complete.json'
    if done_path.exists():
        old = json.loads(done_path.read_text(encoding='utf-8'))
        if old.get('passed') and old.get('signature') == signature and all(P.fingerprint(out / n, True) == f for n, f in old['files'].items()):
            return old
        raise ValueError('Prior geometry output no longer matches input/code signature')
    allx = np.load(root / 'coordinates_A.npy', mmap_mode='r')
    x = np.array(allx[:, mol - 1], copy=True)
    times = np.load(root / 'times_ps.npy')
    boxes = np.load(root / 'boxes_A.npy')
    L = boxes[:, :, 1] - boxes[:, :, 0]
    strain = L[:, 2] / L[0, 2] - 1.
    lengths, angles, phi = P.BG.internal_coordinates(x)
    mapping = P.load_mapping()
    q_indices = mapping['site_backbone_index_1based'][mapping['site_mol'] == mol] - 1
    main = P.main_mask(times, c)
    activity = np.full((len(times), 2, 999), np.nan)
    angle_activity = np.full_like(activity, np.nan)
    for ki, dt in enumerate((2, 10)):
        k = dt // 2
        # Associate all defined torsions/angles touching the selected anchor.
        for si, q in enumerate(q_indices):
            jj = np.arange(max(0, q - 3), min(q + 1, phi.shape[1]))
            activity[k:, ki, si] = np.abs(P.SG.cdiff(phi[k:, jj], phi[:-k, jj])).mean(axis=1) * 180 / np.pi
            jj = np.arange(max(0, q - 2), min(q + 1, angles.shape[1]))
            angle_activity[k:, ki, si] = np.abs(angles[k:, jj] - angles[:-k, jj]).mean(axis=1) * 180 / np.pi
    np.savez_compressed(out / 'internal.npz', times_ps=times, lengths_A=lengths, angles_rad=angles, dihedrals_rad=phi, site_backbone_activity_deg=activity, site_angle_activity_deg=angle_activity, q_atom_ids=mapping['site_ids'][mapping['site_mol'] == mol, 1], main=main)
    stages = P.stage_windows(c)
    groups = {name: np.flatnonzero((times >= lo) & (times <= hi) & main) for name, (lo, hi) in stages.items()}
    sp = json.loads((P.ROOT / 'cross_condition_mechanism_step5_v1/strain_comparison_protocol.json').read_text(encoding='utf-8'))
    strain_groups = {target: np.flatnonzero((np.abs(strain - target) <= sp['half_width']) & (times >= sp['minimum_endpoint_time_ps']) & main) for target in sp['targets']}
    windows, decomposition, strain_rows, strain_decomp, frames_rows = [], [], [], [], []
    coverage = []
    scopes = [(0, 0, 1999)] + [(i + 1, int(EDGES[i]), int(EDGES[i + 1])) for i in range(20)]
    for sid, lo, hi in scopes:
        xx = x[:, lo:hi + 1]
        chord = xx[:, -1] - xx[:, 0]
        R = np.linalg.norm(chord, axis=1)
        z = np.abs(chord[:, 2])
        rg = np.sqrt(np.mean(np.sum((xx - xx.mean(axis=1, keepdims=True)) ** 2, axis=-1), axis=1))
        ll = lengths[:, lo:hi]
        b0 = groups['baseline']
        row_id = {'condition': c, 'molecule_id': mol, 'segment_id': sid, 'start_backbone_index_1based': lo + 1, 'end_backbone_index_1based': hi + 1}
        for fi, t in enumerate(times):
            frames_rows.append({**row_id, 'time_ps': t, 'main': bool(main[fi]), 'strain': strain[fi], 'R_A': R[fi], 'abs_z_A': z[fi], 'Rg_A': rg[fi], 'mean_bond_A': ll[fi].mean(), 'max_bond_A': ll[fi].max()})
        for name, ii in groups.items():
            windows.append({**row_id, 'window': name, 'snapshot_count': len(ii), 'R_A': R[ii].mean(), 'abs_z_A': z[ii].mean(), 'Rg_A': rg[ii].mean(), 'mean_bond_A': ll[ii].mean(), 'max_bond_A': ll[ii].max(), 'actual_strain_mean': strain[ii].mean()})
            if name != 'baseline':
                decomposition.append({**row_id, 'target_window': name, **pair_decomposition(xx, b0, ii)})
        for target, ii in strain_groups.items():
            if sid == 0:
                coverage.append({'condition': c, 'target_strain': target, 'frames': len(ii), 'first_ps': times[ii[0]] if len(ii) else None, 'last_ps': times[ii[-1]] if len(ii) else None, 'actual_min': strain[ii].min() if len(ii) else None, 'actual_max': strain[ii].max() if len(ii) else None})
            if len(ii):
                strain_rows.append({**row_id, 'target_strain': target, 'snapshot_count': len(ii), 'time_mean_ps': times[ii].mean(), 'actual_strain_mean': strain[ii].mean(), 'R_A': R[ii].mean(), 'abs_z_A': z[ii].mean(), 'Rg_A': rg[ii].mean()})
            if target > sp['baseline_target'] and len(ii) and len(strain_groups[sp['baseline_target']]):
                # Exact pair average; the identical geometry rule is used for all conditions.
                strain_decomp.append({**row_id, 'target_strain': target, 'baseline_strain': sp['baseline_target'], **pair_decomposition(xx, strain_groups[sp['baseline_target']], ii)})
    P.table(out / 'frame_metrics.csv', frames_rows)
    P.table(out / 'window_summary.csv', windows)
    P.table(out / 'extension_decomposition.csv', decomposition)
    P.table(out / 'equal_strain_summary.csv', strain_rows)
    P.table(out / 'equal_strain_decomposition.csv', strain_decomp)
    P.table(out / 'strain_coverage.csv', coverage)
    events, _ = P.BG.persistent_sector_events(phi[main], halfwidth=45, dwell_frames=3)
    P.jsave(out / 'persistent_events.json', {'event_count': len(events), 'interpretation': 'Sustained arrivals in saved angular sectors, not true transition rates', 'times_ps': times[main], 'events': events})
    names = ['internal.npz', 'frame_metrics.csv', 'window_summary.csv', 'extension_decomposition.csv', 'equal_strain_summary.csv', 'equal_strain_decomposition.csv', 'strain_coverage.csv', 'persistent_events.json']
    result = {'passed': True, 'signature': signature, 'condition': c, 'molecule_id': mol, 'frames': len(times), 'main_frames': int(main.sum()), 'segments': 20, 'backbone_bonds': 1999, 'backbone_angles': 1998, 'backbone_dihedrals': 1997, 'paired_internal_sites': 999, 'files': {n: P.fingerprint(out / n, True) for n in names}, 'elapsed_s': time.monotonic() - started}
    P.jsave(done_path, result)
    print(c, f'chain {mol:02d} geometry complete, {result["elapsed_s"]:.1f}s', flush=True)
    return result


def verify_kernels():
    rng = np.random.default_rng(71028)
    tests = []
    for n in (4, 27, 101, 2000):
        ntest = 3 if n == 2000 else 5
        l0 = rng.uniform(1.45, 1.62, (ntest, n - 1))
        a0 = rng.uniform(1.8, 2.1, (ntest, n - 2))
        p0 = rng.uniform(-np.pi, np.pi, (ntest, n - 3))
        l1, a1, p1 = l0 + rng.normal(0, .01, l0.shape), a0 + rng.normal(0, .04, a0.shape), p0 + rng.normal(0, .1, p0.shape)
        x0, x1 = P.BG.reconstruct(l0, a0, p0), P.BG.reconstruct(l1, a1, p1)
        expected, delta = P.BG.internal_shapley(x0, x1)
        measured = shapley_internal(*P.BG.internal_coordinates(x0), *P.BG.internal_coordinates(x1))
        error = float(np.max(np.abs(expected - measured[:, :3])))
        if error > 2e-7 or np.max(np.abs(measured[:, :3].sum(axis=1) - delta)) > 2e-7:
            raise AssertionError((n, error))
        # Identity and rigid-body motion should have zero internal attribution.
        theta = .7
        rotation = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        y = x0 @ rotation + np.array([11., -5., 3.])
        identity = shapley_internal(*P.BG.internal_coordinates(x0), *P.BG.internal_coordinates(y))
        ie = float(np.max(np.abs(identity)))
        if ie > 2e-7:
            raise AssertionError(('Rigid body invariance', n, ie))
        tests.append({'atom_count': n, 'cases': ntest, 'max_legacy_difference_A': error, 'max_rigid_motion_attribution_A': ie})
    P.jsave(HERE / 'qa/geometry_kernel_tests.json', {'passed': True, 'tests': tests, 'code': P.fingerprint(Path(__file__).with_name('geometry.py'), True)})
    print('Geometric reconstruction, Shapley and rigid-motion invariance tests passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['extract', 'analyze', 'test'])
    parser.add_argument('--condition', choices=P.CONDITIONS + ['all'], default=P.BASE)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--chains', default='all')
    args = parser.parse_args()
    if args.action == 'test':
        verify_kernels()
    else:
        conditions = P.CONDITIONS if args.condition == 'all' else [args.condition]
        for c in conditions:
            if args.action == 'extract':
                extract(c, args.limit)
            else:
                if args.limit:
                    raise ValueError('Full-chain scientific analysis does not accept smoke input')
                chains = P.CHAINS if args.chains == 'all' else list(map(int, args.chains.split(',')))
                for mol in chains:
                    if mol not in P.CHAINS:
                        raise ValueError('Unknown molecule ID')
                    analyze_chain(c, mol)
                    gc.collect()
