"""Strict raw trajectory reader with correctly rounded C-parser float conversion.

This is a separate, versioned reader. pipeline.py remains frozen for already
running calculations. Rows, identities, headers, indexing and units are unchanged.
"""
from __future__ import annotations
import io
from pathlib import Path
import numpy as np
import pandas as pd
import pipeline as P


def load_frame(c,fi):
    cfg=P.condition(c);frames=P.trajectory_index(c)['frames'];rec=frames[fi]
    path=Path(cfg['trajectory_file'])
    end=frames[fi+1]['offset'] if fi+1<len(frames) else path.stat().st_size
    with path.open('rb') as f:
        f.seek(rec['offset']);header=[f.readline().strip() for _ in range(9)]
        if header[0]!=b'ITEM: TIMESTEP' or header[2]!=b'ITEM: NUMBER OF ATOMS': raise ValueError('Invalid raw header')
        if header[4]!=b'ITEM: BOX BOUNDS pp pp pp' or header[8]!=b'ITEM: ATOMS id mol type x y z': raise ValueError('Unsupported raw box/columns')
        raw=f.read(end-f.tell())
    a=pd.read_csv(io.BytesIO(raw),sep=r'\s+',header=None,dtype=np.float64,engine='c',float_precision='round_trip').to_numpy()
    if a.shape!=(750000,6) or len(a)!=int(header[3]): raise ValueError('Unexpected raw atom count/columns')
    ids=a[:,0].astype(np.int64)
    if ids.min()!=1 or ids.max()!=len(a) or not np.all(a[:,0]==ids): raise ValueError('Invalid raw atom IDs')
    if not np.all(np.bincount(ids,minlength=len(a)+1)[1:]==1): raise ValueError('Duplicate/missing raw IDs')
    if not np.array_equal(ids,np.arange(1,len(a)+1)):
        ordered=np.empty_like(a);ordered[ids-1]=a;a=ordered
    if not np.isfinite(a).all() or not np.array_equal(a[:,:3],a[:,:3].astype(np.int64)): raise ValueError('Invalid raw identity/values')
    bounds=np.array([list(map(float,h.split())) for h in header[5:8]])
    if bounds.shape!=(3,2) or np.any(bounds[:,1]<=bounds[:,0]): raise ValueError('Invalid raw box')
    step=int(header[1])
    if step!=rec['timestep']: raise ValueError('Frame index mismatch')
    return a,bounds,step/1000


def verify():
    import time
    cases=[(c,0) for c in P.CONDITIONS]+[(P.BASE,120),(P.BASE,205),(P.CONDITIONS[-1],877)]
    results=[]
    for c,fi in cases:
        t=time.perf_counter();a,b,ti=P.load_frame(c,fi);old=time.perf_counter()-t
        t=time.perf_counter();x,y,tj=load_frame(c,fi);new=time.perf_counter()-t
        exact=np.array_equal(a,x) and np.array_equal(b,y) and ti==tj
        if not exact: raise AssertionError((c,fi,'Parser changed original values'))
        results.append({'condition':c,'frame_index':fi,'time_ps':ti,'bitwise_equal':True,'atom_count':len(a),
                        'reference_s':old,'fast_s':new,'max_absolute_difference':float(np.max(abs(a-x)))})
        print(c,fi,'exact match',round(old,2),'->',round(new,2),'seconds',flush=True)
        del a,x
    P.jsave(P.HERE/'raw_reader_qa.json',{'passed':True,'implementation':P.fingerprint(__file__,True),
             'reference_implementation':P.fingerprint(P.HERE/'pipeline.py',True),'pandas_version':pd.__version__,
             'float_precision':'round_trip','cases':results,'checked_atom_rows':len(cases)*750000})

if __name__=='__main__':verify()
