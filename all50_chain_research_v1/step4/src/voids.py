"""Reuse the validated voxel algorithm and audit legacy global object caches."""
from env_common import *
sys.path.insert(0, str(ROOT / 'void_analysis_v1/src'))
from pmma_void_analysis.voxel import rasterize_occupied, periodic_label, filter_small_components, component_properties
from pmma_void_analysis.forcefield import parse_lj_self_sigmas, radius_table
from scipy.spatial import cKDTree
from kernels import local_void_fraction_multi
import time


def provenance(cfg):
    base = Path(cfg['index_path']).parent.parent.parent
    confpath = base / 'frozen_void_detection_config.json'
    conf = jload(confpath)
    expected = {'voxel_size_A': SETTINGS['voxel_A'], 'probe_radius_A': SETTINGS['probe_A'],
                'minimum_void_volume_A3': SETTINGS['minimum_void_A3'], 'exclusion_radius_ratio': .5,
                'connectivity_3d': 6}
    for key, val in expected.items():
        if conf.get(key) != val: raise ValueError('Legacy void definition mismatch: ' + key)
    statuspath = Path(cfg['index_path']).parent / 'formal_status.json'
    status = jload(statuspath)
    if status['frozen_config_sha256'] != digest_object(conf):
        raise ValueError('Legacy void frozen-configuration digest mismatch')
    # The trajectory index is independently tied to raw size/mtime by shared API.
    return {'config': fingerprint(confpath), 'formal_status': fingerprint(statuspath),
            'index': fingerprint(cfg['index_path']), 'force_field': fingerprint(cfg['force_field_file']),
            'cache_contents': 'objects/metadata/tracks only; no spatial labels',
            'parameters': expected, 'algorithm': fingerprint(ROOT/'void_analysis_v1/src/pmma_void_analysis/voxel.py')}


def geometry(a, bounds, radii, spacing=1.5, probe=.5):
    occupied, grid = rasterize_occupied(a[:, 3:6], a[:, 2].astype(np.int16), bounds, radii, probe, spacing)
    labels, _ = periodic_label(~occupied)
    labels, counts = filter_small_components(labels, grid.voxel_volume_A3, SETTINGS['minimum_void_A3'])
    return labels, counts, grid


def measure(a, bounds, points, cfg, fi, time_ps, *, check_centroids=False, cache_path=None):
    started = time.perf_counter()
    radii = radius_table(parse_lj_self_sigmas(Path(cfg['force_field_file'])))
    types = a[:, 2].astype(int)
    if types.max() >= len(radii) or np.any(radii[np.unique(types)] <= 0):
        raise ValueError('Unmapped exclusion radius')
    labels, counts, grid = geometry(a, bounds, radii)
    meta = {'source_mode': 'recomputed_original_algorithm', 'voxel_count': int(np.sum(counts)),
            'void_components': len(counts), 'voxel_volume_A3': grid.voxel_volume_A3,
            'geometry_s': time.perf_counter()-started}
    cached = Path(cache_path) if cache_path is not None else Path(cfg['index_path']).parent / 'formal_frames' / f'frame_{fi:06d}.npz'
    tick = time.perf_counter()
    track = np.full(len(counts) + 1, -1, np.int64)
    if cached.exists():
        with np.load(cached, allow_pickle=False) as z:
            oldmeta = json.loads(z['metadata'].tobytes()); objs = json.loads(z['objects'].tobytes())
        assert oldmeta['condition'] == cfg['condition'] and oldmeta['frame_index'] == fi
        assert oldmeta['atom_count'] == 750000 and abs(oldmeta['time_ns'] * 1000 - time_ps) < 1e-9
        assert oldmeta['timestep'] == round(time_ps*1000)
        assert np.allclose(grid.box_lengths, [oldmeta[k] for k in ('lx_A', 'ly_A', 'lz_A')], rtol=0, atol=1e-9)
        assert np.allclose(grid.spacing, [oldmeta[k] for k in ('dx_A', 'dy_A', 'dz_A')], rtol=0, atol=1e-12)
        assert np.array_equal(grid.shape, [oldmeta[k] for k in ('nx', 'ny', 'nz')])
        assert np.array_equal(np.array([x['voxel_count'] for x in objs]), counts), 'Old void counts differ'
        assert abs((labels > 0).mean() - oldmeta['phi_v']) < 1e-12
        for k, obj in enumerate(objs, 1):
            assert obj['void_id'] == k and obj['condition'] == cfg['condition'] and obj['frame_index'] == fi
            track[k] = obj.get('track_id', -1)
        meta.update(cache=fingerprint(cached), cache_counts_match=True, metadata_match=True,
                    source_mode='recomputed_labels_with_verified_legacy_objects')
        if check_centroids:
            props = component_properties(labels, grid)
            err = max((abs(v[k] - o[k]) for v, o in zip(props, objs)
                       for k in ('centroid_x_fractional', 'centroid_y_fractional', 'centroid_z_fractional')), default=0.)
            assert err < 1e-8
            meta['centroid_max_error'] = err
    else:
        meta['cache_counts_match'] = None; meta['cache_missing'] = str(cached)
    meta['cache_verify_s'] = time.perf_counter()-tick
    tick = time.perf_counter()
    result = {'global_void_fraction': np.array((labels > 0).mean()),
              'local_void_fraction': local_void_fraction_multi(labels, grid.spacing, points,
                  np.array(SETTINGS['void_local_radii_A'])).astype(np.float32)}
    meta['local_fraction_s'] = time.perf_counter()-tick
    tick = time.perf_counter()
    for key, min_volume in [('nearest_void_voxel_A', 0.), ('nearest_large_void_voxel_A', SETTINGS['large_void_A3'])]:
        keep = np.r_[False, counts * grid.voxel_volume_A3 >= min_volume]
        vox = np.argwhere(keep[labels])
        result[key] = np.full(len(points), np.nan, np.float32)
        if len(vox):
            tree = cKDTree((vox + .5) * grid.spacing, boxsize=grid.box_lengths)
            dist, near = tree.query(points, workers=1)
            result[key][:] = dist
        if key == 'nearest_large_void_voxel_A':
            result['nearest_large_track_id'] = track[labels[tuple(vox[near].T)]] if len(vox) else np.full(len(points), -1, np.int64)
    meta['distance_s'] = time.perf_counter()-tick
    meta['total_s'] = time.perf_counter()-started
    return result, meta
