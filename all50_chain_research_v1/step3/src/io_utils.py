"""Local-only IO; every writer is constrained to step3. Original files stay read-only."""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
STUDY = HERE.parent
ROOT = STUDY.parent
BASE = 'MD_373K_150MPa'
METHOD_VERSION = 'all50-sidegroup-v1.0'

def writable(path):
    path = Path(path).resolve()
    if not path.is_relative_to(HERE):
        raise ValueError(f'Write outside step3: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

def clean(obj):
    if isinstance(obj, dict): return {str(k):clean(v) for k,v in obj.items()}
    if isinstance(obj, (list,tuple)): return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray): return clean(obj.tolist())
    if isinstance(obj, np.generic): return clean(obj.item())
    if isinstance(obj, Path): return str(obj)
    if isinstance(obj, float) and not np.isfinite(obj): return None
    return obj

def jsave(path, obj):
    path = writable(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

def jload(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))

def table(path, records):
    records = iter(records)
    first = next(records, None)
    if first is None: raise ValueError(f'Empty table: {path}')
    path = writable(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(first)); w.writeheader()
        w.writerow(clean(first))
        for row in records: w.writerow(clean(row))
    os.replace(tmp, path)

def fingerprint(path, digest=True):
    path = Path(path); s = path.stat()
    r = {'path':str(path.resolve()), 'bytes':s.st_size, 'mtime_ns':s.st_mtime_ns}
    if digest:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
        r['sha256'] = h.hexdigest()
    return r

def signature(obj):
    return hashlib.sha256(json.dumps(clean(obj),sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest()

def shared():
    path = STUDY/'shared/pipeline.py'
    if not path.exists(): raise RuntimeError('Shared pipeline is not yet published; no fallback guessed mapping is allowed.')
    spec = importlib.util.spec_from_file_location('step3_shared_pipeline', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module

def load_geometry(path):
    return {p.stem:np.load(p,mmap_mode='r',allow_pickle=False) for p in Path(path).glob('*.npy')}

def close_geometry(d):
    for a in d.values():
        if isinstance(a,np.memmap): a._mmap.close()

def condition_registry(name):
    result = next(r for r in rows(ROOT/'cross_condition_mechanism_step5_v1/tables/condition_registry.csv') if r['condition']==name)
    for k in ['onset_ps','tc_ps','t23_ps','analyzed_frames','main_frames']: result[k]=float(result[k])
    return result
