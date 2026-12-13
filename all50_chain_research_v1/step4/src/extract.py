"""Reusable all-50-chain environment extractor; atomic frame commits and bounded RAM."""
from env_common import *
import argparse
import contextlib
import time
import psutil
import kernels as K
import parallel_kernels as PK
from numba import set_num_threads, get_num_threads, threading_layer
from neighbors import blocks, DiskCSR, build_reference, contact_current, calculate_cooperation
import voids


@contextlib.contextmanager
def run_lock(out, resume):
    p = writable(out / 'run.lock.json')
    if p.exists():
        old = jload(p); alive = False
        try:
            process = psutil.Process(old['pid'])
            alive = abs(process.create_time()-old['process_create_time']) < .01
        except psutil.NoSuchProcess: pass
        if alive: raise RuntimeError(f'Another extraction owns {p}: pid={old["pid"]}')
        if not resume: raise RuntimeError('Stale lock: inspect run and use --resume')
        p.unlink()
    info = {'pid': os.getpid(), 'process_create_time': psutil.Process().create_time()}
    with p.open('x', encoding='utf-8') as f: json.dump(info, f)
    try: yield
    finally:
        if p.exists() and jload(p) == info: p.unlink()


def initialize_frame(ns, fi, t, bounds, frac, m, shared, c):
    nc = ns * 7
    r = {'frame_index': np.array(fi, np.int64), 'time_ps': np.array(t),
         'main_mask': np.array(shared.main_mask(t, c)), 'regime': np.array(not shared.main_mask(t, c), np.int8),
         'interval_valid': np.zeros(2, bool), 'reference_frame_index': np.full(2, -1, np.int64),
         'box_lengths_A': bounds[:, 1]-bounds[:, 0], 'box_bounds_A': bounds,
         'anchor_fractional': frac[m['qh']]}
    for key in ('d2_atom_sum_A2', 'd2_atom_mean_A2', 'd2_condition', 'd2_determinant'):
        r[key] = np.full((2, 2, nc), np.nan, np.float32)
    r['d2_neighbors'] = np.full((2, 2, nc), -1, np.int16)
    for key in ('d2_site_sum_A2', 'd2_site_mean_A2'):
        r[key] = np.full((2, 2, ns), np.nan, np.float32)
    for key in ('reference_contact_pairs', 'retained_pairs_physical', 'retained_pairs_affine_removed'):
        r[key] = np.full((2, 3, ns), -1, np.int32)
    for key in ('retention_physical', 'retention_affine_removed'):
        r[key] = np.full((2, 3, ns), np.nan, np.float32)
    r['cooperation_sums'] = np.full((2, ns, 3), np.nan)
    r['cooperation_pair_count'] = np.full((2, ns), -1, np.int32)
    r['cooperation'] = np.full((2, ns), np.nan, np.float32)
    r['cooperative_displacement_chain'] = np.full((2, 50, 5), np.nan)
    r['cooperative_displacement_segment'] = np.full((2, 50, 20, 5), np.nan)
    return r


def fill_interval(r, di, refpath, frac, L, m, fi, block_size):
    ref = np.load(refpath/'frac.npy', mmap_mode='r'); refL = np.load(refpath/'L.npy')
    maxstep = float(np.max(np.abs(mi(frac-ref))))
    if maxstep >= .45: raise ValueError(f'Ambiguous minimum-image displacement: {maxstep}')
    csr = DiskCSR(refpath/'heavy'); nc = len(m['centers']); ns = len(m['qh'])
    pair_atoms = np.zeros((3, 3, nc), np.int32)
    invalid = 0; worst = 0.; counts_max = 0
    try:
        for start, end in blocks(nc, block_size):
            off, nbr = csr.block(start, end)
            for ci, cutoff in enumerate(SETTINGS['d2_cutoffs_A']):
                fit = PK.fit_nonaffine(ref, frac, refL, m['centers'][start:end], off, nbr, cutoff)
                invalid += int(np.sum(~np.isfinite(fit[:, 0])))
                good = np.isfinite(fit[:, 3])
                if np.any(good): worst = max(worst, float(np.max(fit[good, 3])))
                counts_max = max(counts_max, int(np.max(fit[:, 2])))
                if counts_max > np.iinfo(np.int16).max: raise ValueError('Neighbor counter overflow')
                for column, key in enumerate(('d2_atom_sum_A2', 'd2_atom_mean_A2', 'd2_neighbors', 'd2_condition', 'd2_determinant')):
                    r[key][di, ci, start:end] = fit[:, column]
            pair_atoms[:, :, start:end] = K.contact_counts(ref, frac, refL, L, m['heavy_mol'],
                m['centers'][start:end], off, nbr, np.array(SETTINGS['contact_cutoffs_A']))
        for kind in ('mean', 'sum'):
            # Accumulate the seven stored float32 values in float64 before storage.
            r[f'd2_site_{kind}_A2'][di] = r[f'd2_atom_{kind}_A2'][di].reshape(2, ns, 7).mean(axis=-1, dtype=np.float64)
        counts = pair_atoms.reshape(3, 3, ns, 7).sum(axis=-1, dtype=np.int32)
        for j, key in enumerate(('reference_contact_pairs', 'retained_pairs_physical', 'retained_pairs_affine_removed')):
            r[key][di] = counts[j]
        r['retention_physical'][di] = ratio(counts[1], counts[0])
        r['retention_affine_removed'][di] = ratio(counts[2], counts[0])
        co = calculate_cooperation(refpath, ref, frac, refL, m, fi, di)
        for key, value in zip(('cooperation_sums', 'cooperation_pair_count', 'cooperation',
                               'cooperative_displacement_chain', 'cooperative_displacement_segment'), co):
            r[key][di] = value
    finally:
        csr.close(); ref._mmap.close()
    return {'max_fractional_displacement': maxstep, 'invalid_fits': invalid, 'max_condition': worst,
            'max_reference_neighbors': counts_max}


def grouped(values, groups, n, mode='mean'):
    shape = values.shape[:-1]; flat = np.asarray(values).reshape(-1, len(groups))
    output = np.empty((len(flat), n)); count = np.empty((len(flat), n), np.int32)
    for j, v in enumerate(flat):
        good = np.isfinite(v)
        count[j] = np.bincount(groups[good], minlength=n)
        sums = np.bincount(groups[good], weights=v[good], minlength=n)
        output[j] = ratio(sums, count[j]) if mode == 'mean' else sums
    return output.reshape(*shape, n), count.reshape(*shape, n)


def summarize_frame(r, m):
    out = {k: r[k] for k in ('frame_index', 'time_ps', 'main_mask', 'regime', 'interval_valid', 'reference_frame_index',
                             'box_lengths_A', 'global_void_fraction', 'cooperative_displacement_chain', 'cooperative_displacement_segment')}
    for suffix, groups, n, endshape in [('chain', m['site_mol']-1, 50, (50,)),
            ('segment', m['segment_group0'], 1000, (50, 20))]:
        def shape(v): return v.reshape(*v.shape[:-1], *endshape)
        out['site_count_'+suffix] = shape(np.bincount(groups, minlength=n).astype(np.int32))
        for key in ('d2_site_mean_A2', 'd2_site_sum_A2', 'local_void_fraction', 'nearest_void_voxel_A', 'nearest_large_void_voxel_A'):
            mean, counts = grouped(r[key], groups, n)
            out[key+'_'+suffix] = shape(mean); out[key+'_valid_sites_'+suffix] = shape(counts)
        total, _ = grouped(r['contact_pairs'], groups, n, 'sum')
        out['contact_pairs_sum_'+suffix] = shape(total).astype(np.int64)
        out['contacts_per_atom_'+suffix] = shape(total/(7*np.bincount(groups, minlength=n)))
        for key in ('reference_contact_pairs', 'retained_pairs_physical', 'retained_pairs_affine_removed'):
            val = np.where(r[key] >= 0, r[key], np.nan)
            sums, _ = grouped(val, groups, n, 'sum'); sums[~r['interval_valid']] = -1
            out[key+'_'+suffix] = shape(sums).astype(np.int64)
        den = out['reference_contact_pairs_'+suffix]
        for mode in ('physical', 'affine_removed'):
            out['retention_'+mode+'_'+suffix] = ratio(out['retained_pairs_'+mode+'_'+suffix], den)
        co, _ = grouped(np.moveaxis(r['cooperation_sums'], 1, -1), groups, n, 'sum')
        co[~r['interval_valid']] = np.nan
        out['cooperation_sums_'+suffix] = np.moveaxis(shape(co), 1, -1)
    return out


def coverage(out, m):
    savez(out/'mapping.npz', **m)
    site_counts = np.bincount(m['site_mol'], minlength=51)[1:]
    segment_counts = np.bincount(m['segment_group0'], minlength=1000).reshape(50, 20)
    assert np.all(segment_counts > 0) and segment_counts.sum() == 49950
    table(out/'coverage/chains.csv', ({'molecule_id': i+1, 'sites': int(site_counts[i]),
        'center_heavy_atoms': int(site_counts[i])*7, 'background_heavy_atoms': int(np.sum(m['heavy_mol']==i+1)),
        'all_atoms': int(np.sum(m['atom_identity'][:, 1]==i+1)), 'segments': 20} for i in range(50)))
    edges = m['segment_edges_index0']
    table(out/'coverage/segments.csv', ({'molecule_id': i+1, 'segment_id': j+1,
        'start_backbone_index_1based': int(edges[j])+1, 'end_backbone_index_1based': int(edges[j+1])+1,
        'unique_anchor_sites': int(segment_counts[i,j]), 'center_heavy_atoms': int(segment_counts[i,j])*7}
        for i in range(50) for j in range(20)))
    table(out/'coverage/sites.csv', ({'site_index0': i, 'molecule_id': int(m['site_mol'][i]),
        'segment_id': int(m['segment_id_1based'][i]), 'anchor_atom_id': int(m['site_ids'][i,1]),
        'backbone_index_1based': int(m['site_backbone_index_1based'][i]),
        **{f'heavy_atom_{k+1}_id': int(v) for k,v in enumerate(m['heavy_ids'][i])}} for i in range(49950)))
    jsave(out/'coverage/coverage.json', {'chains': 50, 'segments': 1000, 'sites': 49950,
        'unique_center_heavy_atoms': 349650, 'background_heavy_atoms': 350000, 'raw_atoms': 750000,
        'excluded_center_heavy_atoms': 350, 'mapping_source': fingerprint(STUDY/'shared/topology.npz'),
        'terminal_exclusion_source': fingerprint(STUDY/'shared/excluded_terminal_sites.csv'),
        'coverage_is_identity_only_until_frame_commits': True})


def committed(out, fi, signature):
    marker = out/'frames'/f'frame_{fi:06d}.json'
    if not marker.exists(): return None
    rec = jload(marker)
    if rec['run_signature'] != signature or rec['frame_index'] != fi:
        raise ValueError('Committed frame has incompatible signature')
    for key in ('arrays', 'summary'):
        fp = rec[key]
        if fingerprint(fp['path']) != fp: raise ValueError(f'Committed {key} checksum mismatch: {fi}')
    return rec


def ensure_reference(reader, c, fi, m, out, signature, block_size):
    path = out/'references'/f'frame_{fi:06d}'
    if (path/'ready.json').exists():
        # build_reference verifies all files without using supplied coordinates.
        meta = jload(path/'ready.json')
        build_reference(path, None, None, m, fi, meta['time_ps'], signature, block_size)
        return path, meta['time_ps']
    a, bounds, t = reader.load_frame(c, fi)
    if not np.array_equal(a[:, :3], m['atom_identity']): raise ValueError('Reference atom identity mismatch')
    L = bounds[:, 1]-bounds[:, 0]
    frac = ((a[m['heavy_atom_ids']-1, 3:6]-bounds[:, 0])/L) % 1
    del a
    build_reference(path, frac, L, m, fi, t, signature, block_size)
    return path, t


def main(c=None, limit=None, resume=False, output_dir=None, block_size=4096):
    set_num_threads(SETTINGS['numba_threads'])
    shared = pipeline(); reader = fast_reader(shared); c = c or shared.BASE
    if c not in shared.CONDITIONS: raise ValueError('Unsupported condition')
    if limit is not None and limit < 1: raise ValueError('--limit must be positive')
    if not 1 <= block_size <= 4096: raise ValueError('Block must be within 1..4096')
    out = writable(output_dir or HERE/'conditions'/c); out.mkdir(parents=True, exist_ok=True)
    m = mapping(shared); cfg = shared.condition(c); all_frames = shared.frame_indices(c)
    frames = all_frames[:limit] if limit is not None else all_frames
    if all_frames != list(range(len(all_frames))): raise ValueError('Unexpected nonconsecutive frame schedule')
    man = manifest(shared, c, m); man['void_cache_provenance'] = voids.provenance(cfg)
    man['run_signature'] = digest_object({k:v for k,v in man.items() if k!='run_signature'})
    signature = man['run_signature']; process = psutil.Process(); started = time.perf_counter()
    with run_lock(out, resume):
        if (out/'manifest.json').exists():
            if not resume: raise RuntimeError('Existing output; use --resume, never silently overwrite')
            if jload(out/'manifest.json')['run_signature'] != signature:
                raise ValueError('Source/algorithm/parameter signature changed; choose a new step4 output directory')
        else:
            if any((out/'frames').glob('*.json')): raise ValueError('Orphaned frame commits without manifest')
            jsave(out/'manifest.json', man); coverage(out, m)
        processed = 0; restored = 0
        for fi in frames:
            if committed(out, fi, signature): restored += 1; continue
            fstart = time.perf_counter(); timings = {}
            if fingerprint(cfg['trajectory_file'], False) != man['source']:
                raise ValueError('Trajectory source changed during run')
            a, bounds, t = reader.load_frame(c, fi)
            if not np.array_equal(a[:, :3], m['atom_identity']): raise ValueError('Full-frame identity mismatch')
            if t != fi * 2.: raise ValueError('Unexpected time boundary')
            L = bounds[:, 1]-bounds[:, 0]
            frac = ((a[m['heavy_atom_ids']-1, 3:6]-bounds[:, 0])/L) % 1
            timings['read_s'] = time.perf_counter()-fstart; tick = time.perf_counter()
            refpath = out/'references'/f'frame_{fi:06d}'
            refmeta = build_reference(refpath, frac, L, m, fi, t, signature, block_size)
            r = initialize_frame(len(m['qh']), fi, t, bounds, frac, m, shared, c)
            r['contact_pairs'] = contact_current(refpath, frac, L, m, block_size)
            timings['reference_and_contacts_s'] = time.perf_counter()-tick
            intervals = []
            for di, dt in enumerate(SETTINGS['increments_ps']):
                rfi = fi - dt//2
                if rfi < 0: continue
                tick = time.perf_counter()
                rp, rt = ensure_reference(reader, c, rfi, m, out, signature, block_size)
                if t-rt != dt: raise ValueError('Physical increment does not match reference endpoint')
                detail = fill_interval(r, di, rp, frac, L, m, fi, block_size)
                r['interval_valid'][di] = True; r['reference_frame_index'][di] = rfi
                intervals.append({'increment_ps': dt, 'reference_frame_index': rfi, **detail})
                timings[f'interval_{dt}ps_s'] = time.perf_counter()-tick
            tick = time.perf_counter()
            v, vmeta = voids.measure(a, bounds, frac[m['qh']]*L, cfg, fi, t, check_centroids=(fi==0))
            r.update(v); del a
            timings['void_s'] = time.perf_counter()-tick
            summary = summarize_frame(r, m)
            schema = {'axes': SETTINGS, 'site_order': 'shared.topology.site_ids',
                      'arrays': {k: {'shape': v.shape, 'dtype': str(v.dtype)} for k,v in r.items()},
                      'summary': {k: {'shape': v.shape, 'dtype': str(v.dtype)} for k,v in summary.items()}}
            if not (out/'schema.json').exists(): jsave(out/'schema.json', schema)
            tick = time.perf_counter()
            npzpath = out/'frames'/f'frame_{fi:06d}.npz'; sumpath = out/'summary'/npzpath.name
            savez(npzpath, **r); savez(sumpath, **summary)
            timings['write_s'] = time.perf_counter()-tick
            mem = process.memory_info()
            record = {'run_signature': signature, 'condition': c, 'frame_index': fi, 'time_ps': t,
                      'main_mask': bool(r['main_mask']), 'regime': int(r['regime']), 'atom_identity_verified': True,
                      'sites': 49950, 'center_atoms': 349650, 'arrays': fingerprint(npzpath), 'summary': fingerprint(sumpath),
                      'intervals': intervals, 'void': vmeta, 'timings': timings,
                      'wall_s': time.perf_counter()-fstart, 'rss_bytes': mem.rss,
                      'peak_rss_bytes': getattr(mem, 'peak_wset', mem.rss),
                      'neighbor_entries': refmeta['neighbor_entries'], 'query_block_max': block_size}
            record.update(numba_threads=get_num_threads(),numba_thread_limit=SETTINGS['numba_thread_limit'],numba_threading_layer=threading_layer())
            jsave(npzpath.with_suffix('.json'), record)
            processed += 1
            # Only now is the current frame durable. Preserve refs required by next 10ps increment.
            for old in (out/'references').glob('frame_*'):
                if int(old.name.split('_')[1]) < fi-4: safe_remove_reference(old)
            progress = {'condition': c, 'run_signature': signature, 'completed_frames': fi+1,
                        'last_frame_index': fi, 'last_time_ps': t, 'next_frame_index': fi+1,
                        'full_target_frames': len(all_frames), 'requested_prefix_frames': len(frames),
                        'processed_this_invocation': processed, 'restored_this_invocation': restored,
                        'elapsed_s': time.perf_counter()-started, 'peak_rss_bytes': record['peak_rss_bytes'],
                        'pid': os.getpid(), 'status': 'running'}
            jsave(out/'progress.json', progress)
            print(f'{c} frame {fi}/{len(all_frames)-1} {t:g}ps; {record["wall_s"]:.1f}s; peak={record["peak_rss_bytes"]/2**20:.0f}MiB', flush=True)
            del r, summary, frac
        # Recheck each commit in the prefix; checksums also make interrupted writes detectable.
        prefix = 0
        for fi in all_frames:
            if not committed(out, fi, signature): break
            prefix += 1
        final = {'condition': c, 'run_signature': signature, 'prefix_complete': prefix >= len(frames),
                 'full_run': prefix == len(all_frames), 'completed_frames': prefix, 'total_frames': len(all_frames),
                 'next_frame_index': prefix, 'last_time_ps': (prefix-1)*2 if prefix else None,
                 'processed_this_invocation': processed, 'restored_this_invocation': restored,
                 'elapsed_s': time.perf_counter()-started, 'pid': None, 'status': 'stopped'}
        jsave(out/'complete.json', final); jsave(out/'progress.json', final)
        print(json.dumps(final, ensure_ascii=False), flush=True)
    return final


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--condition', default='MD_373K_150MPa')
    p.add_argument('--limit', type=int); p.add_argument('--resume', action='store_true')
    p.add_argument('--output-dir', type=Path); p.add_argument('--block-size', type=int, default=4096)
    args = p.parse_args()
    main(args.condition, args.limit, args.resume, args.output_dir, args.block_size)
