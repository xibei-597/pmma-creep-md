"""Shared definitions for the approved independent step-4 analysis."""
from __future__ import annotations
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent
PREV=ROOT/'sidegroup_motion_step3_v1'
CONFIG=json.loads((HERE/'config.json').read_text(encoding='utf-8'))
sys.dont_write_bytecode=True
os.environ['NUMBA_CACHE_DIR']=str(HERE/'runtime_cache')
os.environ.setdefault('OMP_NUM_THREADS','1')
sys.path.insert(0,str(ROOT/'void_analysis_v1/src'))
RAW=ROOT/'373Ktensile/creep150mpa2000buyizhen/creep_373K_z_150MPa_dump2000.lammpstrj'
OLDVOID=ROOT/'void_analysis_v1/work/MD_373K_150MPa'

def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def table(name,records):
    if not records:raise ValueError('Empty table '+name)
    path=HERE/'tables'/name;path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader()
        for r in records:w.writerow({k:('' if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v) for k,v in r.items()})

def clean(v):
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v

def jsave(name,value):
    p=HERE/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def fingerprint(path,digest=True):
    p=Path(path);s=p.stat();d={'path':str(p.resolve()),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
    if digest:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        d['sha256']=h.hexdigest()
    return d

def regions():return rows(PREV/'tables/inherited_unique_regions.csv')

def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def mi(x):return x-np.rint(x)

def load_frame(index,fi):
    record=index['frames'][fi]
    end=index['frames'][fi+1]['offset'] if fi+1<len(index['frames']) else RAW.stat().st_size
    with RAW.open('rb') as f:
        f.seek(record['offset']);head=[f.readline().decode().strip() for _ in range(9)]
        assert head[0]=='ITEM: TIMESTEP' and head[2]=='ITEM: NUMBER OF ATOMS'
        assert head[4]=='ITEM: BOX BOUNDS pp pp pp' and head[8]=='ITEM: ATOMS id mol type x y z'
        a=np.loadtxt(io.BytesIO(f.read(end-f.tell())),dtype=np.float64,ndmin=2)
    assert len(a)==int(head[3])==750000
    ids=a[:,0].astype(np.int64)
    assert len(np.unique(ids))==len(a) and ids.min()==1 and ids.max()==len(a)
    byid=np.empty_like(a);byid[ids-1]=a
    bounds=np.array([list(map(float,s.split())) for s in head[5:8]])
    assert int(head[1])==record['timestep']
    return byid,bounds,int(head[1])/1000

def site_mapping():
    rr=regions();data={m:load_npz(PREV/f'arrays/chain{m}_sidegroups.npz') for m in CONFIG['chains']}
    sites=[];lookup={};roi_indices=[]
    for r in rr:
        m=int(r['molecule_id']);d=data[m];indices=[]
        chosen=np.flatnonzero((d['backbone_index_1based']>=int(r['start_index_1based']))&(d['backbone_index_1based']<=int(r['end_index_1based'])))
        for j in chosen:
            key=(m,int(j))
            if key not in lookup:
                # site_local_indices stores backbone ordinal in column 0, then atom indices.
                heavy=d['atom_ids'][d['site_local_indices'][j,[1,2,4,5,6,7,8]]]
                lookup[key]=len(sites)
                sites.append({'molecule_id':m,'source_site_index0':int(j),'backbone_index_1based':int(d['backbone_index_1based'][j]),'anchor_atom_id':int(d['q_atom_ids'][j]),'heavy_atom_ids':heavy.tolist()})
            indices.append(lookup[key])
        roi_indices.append(np.array(indices,dtype=int))
    heavy_ids=np.array([s['heavy_atom_ids'] for s in sites],dtype=int)
    assert len(np.unique(heavy_ids))==heavy_ids.size
    return rr,data,sites,roi_indices,heavy_ids

def circular_delta(a,b):return np.arctan2(np.sin(b-a),np.cos(b-a))

def corr(a,b):
    a=np.asarray(a).ravel();b=np.asarray(b).ravel();ok=np.isfinite(a)&np.isfinite(b)
    if ok.sum()<8 or np.std(a[ok])<1e-12 or np.std(b[ok])<1e-12:return float('nan')
    return float(np.corrcoef(a[ok],b[ok])[0,1])

def residual(x):
    # Missing empty contact sets remain missing; no invented zero retention.
    x=np.asarray(x,float)
    with __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore',RuntimeWarning)
        return x-np.nanmean(x,axis=0,keepdims=True)-np.nanmean(x,axis=1,keepdims=True)+np.nanmean(x)
