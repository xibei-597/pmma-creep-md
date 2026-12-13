"""Versioned, atomic, task-owned I/O for the all-50-chain analysis."""
from __future__ import annotations
import csv, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
PUBLIC = HERE/'public'
OLD = ROOT/'backbone_local_mechanism_steps12_v1'
RAW = ROOT/'373Ktensile/creep150mpa2000buyizhen/creep_373K_z_150MPa_dump2000.lammpstrj'
TOPOLOGY = ROOT/'373Ktensile/chiyu1ns/equil_373K_1ns.data'
FF = RAW.parent/'ff_params.inc'
STAGES = ROOT/'raw_joint_stage_2ps_v2/joint_physical_detector/stage_times_raw_joint.csv'
METHOD = 'all50-steps12-v1.0'
os.environ['NUMBA_CACHE_DIR'] = str(HERE/'runtime/numba')
import numpy as np
WINDOWS = {'baseline':[20,40], 'pre_acceleration':[330,350], 'late_pre_onset':[376,396], 'transition':[398,410]}

def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()

def fingerprint(path, hashed=True):
    p=Path(path); s=p.stat()
    r={'path':str(p.resolve()),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
    if hashed: r['sha256']=sha256(p)
    return r

def clean(x):
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,Path): return str(x)
    return x

def jsave(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    tmp.write_text(json.dumps(clean(data),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)

def npzsave(path,**data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    with tmp.open('wb') as f: np.savez_compressed(f,**data)
    os.replace(tmp,path)

def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def csvsave(path,data,fields=None):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    data=iter(data); first=next(data,None)
    if fields is None:
        if first is None: raise ValueError(f'Empty schema-less table {path}')
        fields=list(first)
    tmp=path.with_name(path.name+'.partial')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        if first is not None: w.writerow(clean(first))
        for r in data: w.writerow(clean(r))
    os.replace(tmp,path)

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def source_folder(mol):
    return ROOT/f'single_chain_373K_150MPa_mol{mol}' if mol<3 else ROOT/f'remaining_48_chains_373K_150MPa/chain_{mol:02d}'

def load_npz(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}

def window(t,name):
    lo,hi=WINDOWS[name]; return np.flatnonzero((t>=lo)&(t<=hi))

def file_records(folder,exclude=()):
    return [{'path':str(p.relative_to(folder)).replace('\\','/'),'bytes':p.stat().st_size,'sha256':sha256(p)}
            for p in sorted(Path(folder).rglob('*')) if p.is_file() and p.name not in exclude and not p.name.endswith('.partial')]

def files_valid(folder,manifest):
    return all((Path(folder)/r['path']).is_file() and (Path(folder)/r['path']).stat().st_size==r['bytes']
               and sha256(Path(folder)/r['path'])==r['sha256'] for r in manifest.get('files',[]))
