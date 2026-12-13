"""Geometry and I/O for the independent step-3 study (Angstrom, radians, ps)."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
PREV = ROOT / 'backbone_local_mechanism_steps12_v1'
CONFIG = json.loads((HERE/'config.json').read_text(encoding='utf-8'))
CHAINS = CONFIG['chains']
KINDS = ['ester_root', 'alpha_methyl', 'ester_methyl']
LABELS = {'ester_root':'酯侧基', 'alpha_methyl':'α-甲基', 'ester_methyl':'酯甲基',
          'ester_plane':'酯基内部', 'backbone_torsion':'主链扭转', 'backbone_angle':'主链键角'}

def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def table(name, records):
    path=HERE/'tables'/name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError(f'Empty table {name}')
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)

def jsave(name, value):
    path=HERE/name;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def fingerprint(path, digest=True):
    path=Path(path);s=path.stat()
    d={'path':str(path.resolve()),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
    if digest:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        d['sha256']=h.hexdigest()
    return d

def load(mol):
    with np.load(HERE/f'arrays/chain{mol}_sidegroups.npz') as z:
        return {k:z[k] for k in z.files}

def unit(v):
    norm=np.linalg.norm(v,axis=-1,keepdims=True)
    if np.any(norm<1e-10):raise ValueError('Degenerate direction')
    return v/norm

def cdiff(a,b):
    return np.arctan2(np.sin(a-b),np.cos(a-b))

def torsion(x):
    """Four consecutive positions, trans = +/-pi; invariant to rigid motion."""
    e=unit(x[...,2,:]-x[...,1,:])
    v=x[...,0,:]-x[...,1,:];w=x[...,3,:]-x[...,2,:]
    v=v-np.sum(v*e,axis=-1)[...,None]*e
    w=w-np.sum(w*e,axis=-1)[...,None]*e
    v,w=unit(v),unit(w)
    return np.arctan2(np.sum(np.cross(e,v)*w,axis=-1),np.sum(v*w,axis=-1))

def local_frame(previous,center,following):
    """Right-handed frame defined solely by the two incident backbone bonds.
    z points along the backbone; y normal to the local backbone plane.
    It co-moves with the backbone and changes also when local bond geometry changes.
    """
    bm,bp=unit(previous-center),unit(following-center)
    z=unit(bp-bm);y=unit(np.cross(bm,bp));x=unit(np.cross(y,z))
    return np.stack([x,y,z],axis=-1)

def angle_activity(phi,k):
    v=np.abs(cdiff(phi[k:],phi[:-k]))
    return v.mean(axis=-1) if phi.ndim==3 else v

def two_way_center(x):
    return x-x.mean(axis=0,keepdims=True)-x.mean(axis=1,keepdims=True)+x.mean()

def corr(x,y):
    x=np.asarray(x).ravel();y=np.asarray(y).ravel()
    x=x-x.mean();y=y-y.mean()
    den=np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.dot(x,y)/den) if den>1e-12 else None

def lag_pair(x,y,shift):
    """Positive shift pairs side-group x(t) with backbone y(t+shift)."""
    if shift>0:return x[:-shift],y[shift:]
    if shift<0:return x[-shift:],y[:shift]
    return x,y

def lag_correlation(x,y,shift):
    a,b=lag_pair(x,y,shift)
    return corr(two_way_center(a),two_way_center(b))

def inherited_regions():
    merged={}
    for r in rows(PREV/'tables/selected_regions.csv'):
        key=tuple(int(r[k]) for k in ['molecule_id','start_index_1based','end_index_1based'])
        if key not in merged:
            merged[key]={**r,'roles':[r['role']]}
        else:merged[key]['roles'].append(r['role'])
    return list(merged.values())

def region_mask(d,r):
    return (d['backbone_index_1based']>=int(r['start_index_1based'])) & (d['backbone_index_1based']<=int(r['end_index_1based']))

def window_mask(t,limits):
    return (t>=limits[0])&(t<=limits[1])
