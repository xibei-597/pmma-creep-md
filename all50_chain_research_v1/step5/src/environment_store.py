"""Repack verified per-frame environment fields for bounded per-chain analysis.

The atom-level originals remain in step4. Only the exact site-level fields needed
for fixed-site, fixed-segment cross-condition analysis are copied, without rounding.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import time
import numpy as np
import backbone as B
P=B.P
FIELDS=['d2_site_mean_A2','d2_site_sum_A2','contact_pairs','reference_contact_pairs',
        'retained_pairs_physical','retained_pairs_affine_removed','cooperation_sums',
        'cooperation_pair_count','local_void_fraction','nearest_large_void_voxel_A',
        'global_void_fraction','time_ps','main_mask','box_bounds_A']


def jload(p):return json.loads(p.read_text(encoding='utf-8'))


def fingerprint_match(path, fp):
    now=P.fingerprint(path,True)
    return all(now[k]==v for k,v in fp.items() if k in now)


def frame_digest(root,fi):
    h=hashlib.sha256()
    for key in FIELDS:
        a=np.load(root/f'{key}.npy',mmap_mode='r');h.update(np.ascontiguousarray(a[fi]).tobytes());a._mmap.close()
    return h.hexdigest()


def prepare(c):
    src=P.STUDY/'step4/conditions'/c
    out=B.HERE/'environment'/c;out.mkdir(parents=True,exist_ok=True)
    manifest=jload(src/'manifest.json');complete=jload(src/'complete.json');nt=len(P.frame_indices(c))
    if not complete['full_run'] or not complete['prefix_complete'] or complete['completed_frames']!=nt:
        raise ValueError('Environment source is not a verified full-frame extraction')
    if complete['run_signature']!=manifest['run_signature']:raise ValueError('Environment source signature mismatch')
    identity=np.load(src/'mapping.npz',allow_pickle=False)
    mapping=P.load_mapping()
    for key in ['site_ids','site_mol','heavy_ids']:
        if not np.array_equal(identity[key],mapping[key]):raise ValueError('Environment identity differs from common mapping')
    identity.close()
    signature={'condition':c,'source_manifest':P.fingerprint(src/'manifest.json',True),
               'source_complete':P.fingerprint(src/'complete.json',True),'implementation':P.fingerprint(__file__,True),
               'shared_mapping':P.fingerprint(P.HERE/'topology.npz',True)}
    if (out/'complete.json').exists():
        old=jload(out/'complete.json')
        if old['passed'] and old['signature']==signature and all(fingerprint_match(out/f,fp) for f,fp in old['files'].items()):
            print(c,'verified environment store reused',flush=True);return
        raise ValueError('Completed environment store differs from its signature')
    cpfile=out/'checkpoint.json';cp=jload(cpfile) if cpfile.exists() else {'signature':signature,'frames':[]}
    if cp['signature']!=signature:raise ValueError('Environment store checkpoint signature mismatch')
    for fi,r in enumerate(cp['frames']):
        if r['frame_index']!=fi or frame_digest(out,fi)!=r['sha256']:raise ValueError('Environment store checkpoint changed')
    started=time.monotonic();schema=jload(src/'schema.json')['arrays']
    for key in FIELDS:
        p=out/f'{key}.npy';s=schema[key];shape=(nt,*s['shape']);dtype=np.dtype(s['dtype'])
        if not p.exists():
            if cp['frames']:raise ValueError('Committed environment field missing')
            a=np.lib.format.open_memmap(p,mode='w+',dtype=dtype,shape=shape);a.flush();a._mmap.close()
        else:
            a=np.load(p,mmap_mode='r')
            if a.shape!=shape or a.dtype!=dtype:raise ValueError('Environment store array schema mismatch')
            a._mmap.close()
    for fi in range(len(cp['frames']),nt):
        record=jload(src/'frames'/f'frame_{fi:06d}.json');path=src/'frames'/f'frame_{fi:06d}.npz'
        if record['run_signature']!=manifest['run_signature'] or record['frame_index']!=fi or not record['atom_identity_verified']:
            raise ValueError('Invalid source environment frame commit')
        if not fingerprint_match(path,record['arrays']):raise ValueError('Source environment frame changed')
        with np.load(path,allow_pickle=False) as z:
            if z['time_ps']!=fi*2 or bool(z['main_mask'])!=bool(P.main_mask(fi*2,c)):raise ValueError('Source environment time mismatch')
            for key in FIELDS:
                v=z[key];a=np.load(out/f'{key}.npy',mmap_mode='r+');a[fi]=v;a.flush();a._mmap.close()
        cp['frames'].append({'frame_index':fi,'source_sha256':record['arrays']['sha256'],'sha256':frame_digest(out,fi)})
        cp.update(completed_frames=fi+1,total_frames=nt,pid=os.getpid(),elapsed_s=time.monotonic()-started)
        P.jsave(cpfile,cp)
        if fi%20==0 or fi==nt-1:print(c,f'environment repack {fi+1}/{nt}',flush=True)
    names=[f'{k}.npy' for k in FIELDS]
    P.jsave(out/'complete.json',{'passed':True,'full_run':True,'signature':signature,'frames':nt,'sites':49950,
        'files':{f:P.fingerprint(out/f,True) for f in names},'elapsed_s':time.monotonic()-started,
        'note':'Bit-preserving repack; source extraction completion is separate from final step4 scientific QA.'})


def load_chain(c,mol):
    root=B.HERE/'environment'/c
    complete=jload(root/'complete.json')
    if not complete['passed'] or not complete['full_run']:raise ValueError('Environment store incomplete')
    sl=slice((mol-1)*999,mol*999);data={}
    for key in FIELDS:
        a=np.load(root/f'{key}.npy',mmap_mode='r')
        if key=='cooperation_sums':data[key]=np.array(a[:,:,sl,:],copy=True)
        elif a.ndim>=2 and a.shape[-1]==49950:data[key]=np.array(a[...,sl],copy=True)
        else:data[key]=np.array(a,copy=True)
        a._mmap.close()
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--condition',choices=P.CONDITIONS,required=True)
    prepare(parser.parse_args().condition)
