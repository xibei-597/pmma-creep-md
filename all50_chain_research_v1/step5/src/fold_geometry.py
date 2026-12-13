"""Carry each baseline-selected fold interval unchanged to every condition."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np
import backbone as B
import integrate as I
import analysis_configuration as C
P=B.P


def run(c,mol):
    root=B.destination(c);complete=json.loads((root/'extraction_complete.json').read_text(encoding='utf-8'))
    if not complete['passed'] or not complete['full_run']:raise ValueError('Full backbone input required')
    selection=P.STUDY/f'steps12/chains/chain_{mol:02d}/selected_regions.csv'
    fold=next(r for r in P.rows(selection) if r['role']=='baseline_fold')
    lo,hi=int(fold['start_index_1based'])-1,int(fold['end_index_1based'])-1
    out=B.HERE/'fold_geometry'/c/f'chain_{mol:02d}';out.mkdir(parents=True,exist_ok=True)
    signature={'source':P.fingerprint(root/'extraction_complete.json',True),'selection':P.fingerprint(selection,True),'configuration':C.snapshot(c),
        'code':P.fingerprint(__file__,True),'backbone_code':P.fingerprint(Path(B.__file__),True),
        'sampling_code':P.fingerprint(Path(I.__file__),True),'chain':mol}
    if (out/'complete.json').exists():
        old=json.loads((out/'complete.json').read_text())
        if old['passed'] and old['signature']==signature and all(P.fingerprint(out/k,True)==v for k,v in old['files'].items()):return
        raise ValueError('Fold result signature changed')
    allx=np.load(root/'coordinates_A.npy',mmap_mode='r');x=np.array(allx[:,mol-1,lo:hi+1],copy=True);allx._mmap.close()
    t=np.load(root/'times_ps.npy');box=np.load(root/'boxes_A.npy');L=box[:,:,1]-box[:,:,0];strain=L[:,2]/L[0,2]-1
    windows=I.snapshot_groups(c,t,strain);baseline=windows[0]['indices'];strainbase=next(g['indices'] for g in windows if g['window']=='strain_0.07')
    chord=x[:,-1]-x[:,0];R=np.linalg.norm(chord,axis=-1);Z=abs(chord[:,2]);rg=np.sqrt(np.mean(np.sum((x-x.mean(1,keepdims=True))**2,axis=-1),axis=1))
    ll=np.linalg.norm(np.diff(x,axis=1),axis=-1);rows=[];dec=[]
    ident={'condition':c,'molecule_id':mol,'segment_id':-1,'start_backbone_index_1based':lo+1,'end_backbone_index_1based':hi+1}
    for g in windows:
        ii=g['indices'];common={k:v for k,v in g.items() if k not in ('indices','reference_minimum')}
        rows.append({**ident,**common,'snapshot_count':len(ii),'R_A':I.S.finite_mean(R[ii]),'abs_z_A':I.S.finite_mean(Z[ii]),
            'Rg_A':I.S.finite_mean(rg[ii]),'mean_bond_A':I.S.finite_mean(ll[ii]),'actual_strain_mean':I.S.finite_mean(strain[ii])})
        if g['sampling']=='stage' and g['window']!='baseline':
            dec.append({**ident,**common,**B.pair_decomposition(x,baseline,ii)})
        elif g['sampling']=='equal_strain' and g['target_strain']>.07 and len(ii) and len(strainbase):
            dec.append({**ident,**common,**B.pair_decomposition(x,strainbase,ii)})
    P.table(out/'window_summary.csv',rows);P.table(out/'extension_decomposition.csv',dec)
    names=['window_summary.csv','extension_decomposition.csv']
    C.unchanged(signature['configuration'],c)
    P.jsave(out/'complete.json',{'passed':True,'signature':signature,'condition':c,'molecule_id':mol,'segment_id':-1,
         'files':{k:P.fingerprint(out/k,True) for k in names},'selection_note':'Selected once from BASE baseline fold geometry, reused unchanged across conditions.'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--condition',choices=P.CONDITIONS,required=True);p.add_argument('--chains',default='all')
    a=p.parse_args()
    for mol in (P.CHAINS if a.chains=='all' else list(map(int,a.chains.split(',')))):run(a.condition,mol);gc.collect()
    print(a.condition,'baseline-selected fold geometry complete',flush=True)
