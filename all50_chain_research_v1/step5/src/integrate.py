"""All-site, fixed-segment mechanism comparison with real-time interval masks."""
from __future__ import annotations
import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import backbone as B
import environment_store as E
import analysis_stats as S
import analysis_configuration as C
P=B.P
DT=(2,10)
PAIRS=[('d2','backbone'),('d2','ester'),('contact_loss','d2'),('d2','void_increment'),
       ('contact_loss','backbone'),('ester','backbone'),('alpha_methyl','backbone'),('ester_methyl','backbone')]


def scope_groups(mol,q):
    result=[(0,np.arange(999),0,1999)]
    segment=np.minimum(np.searchsorted(B.EDGES,q,side='right')-1,19)+1
    for sid in range(1,21):result.append((sid,np.flatnonzero(segment==sid),int(B.EDGES[sid-1]),int(B.EDGES[sid])))
    selected=P.rows(P.STUDY/f'steps12/chains/chain_{mol:02d}/selected_regions.csv')
    fold=next(r for r in selected if r['role']=='baseline_fold')
    lo,hi=int(fold['start_index_1based'])-1,int(fold['end_index_1based'])-1
    result.append((-1,np.flatnonzero((q>=lo)&(q<=hi)),lo,hi))
    if sum(len(sel) for sid,sel,_,_ in result if sid>0)!=999 or any(not len(sel) for _,sel,_,_ in result):
        raise ValueError('Incomplete unique segment site assignment')
    return result


def side_activities(d,internal):
    nt=len(d['times_ps']);out={}
    for name in ('ester','ester_plane','ester_carbonyl','alpha_methyl','ester_methyl','alpha_methyl_C3','ester_methyl_C3','carbonyl_local','carbonyl_lab'):
        out[name]=np.full((nt,2,999),np.nan)
    for di,dt in enumerate(DT):
        k=dt//2
        for name,key in [('ester','ester_root'),('ester_plane','ester_plane'),('ester_carbonyl','ester_carbonyl'),
                         ('alpha_methyl','alpha_methyl'),('ester_methyl','ester_methyl')]:
            delta=P.SG.cdiff(d[key][k:],d[key][:-k]);v=abs(delta)*180/np.pi
            out[name][k:,di]=v.mean(-1) if v.ndim==3 else v
            if 'methyl' in name:
                v=abs(P.SG.cdiff(3*d[key][k:],3*d[key][:-k]))/3*180/np.pi
                out[name+'_C3'][k:,di]=v.mean(-1)
        for key in ('carbonyl_lab','carbonyl_local'):
            dot=np.einsum('tsi,tsi->ts',d[key][k:],d[key][:-k])
            out[key][k:,di]=np.arccos(np.clip(dot,-1,1))*180/np.pi
    out['backbone']=internal['site_backbone_activity_deg']
    out['angle']=internal['site_angle_activity_deg']
    return out


def snapshot_groups(c,t,strain):
    main=P.main_mask(t,c);windows=P.stage_windows(c)
    groups=[]
    for name,(lo,hi) in windows.items():
        ii=np.flatnonzero((t>=lo)&(t<=hi)&main)
        groups.append({'sampling':'stage','window':name,'start_ps':lo,'end_ps':hi,'target_strain':None,
                       'indices':ii,'reference_minimum':lo})
    sp=json.loads((P.ROOT/'cross_condition_mechanism_step5_v1/strain_comparison_protocol.json').read_text())
    for target in sp['targets']:
        ii=np.flatnonzero((abs(strain-target)<=sp['half_width'])&(t>=sp['minimum_endpoint_time_ps'])&main)
        groups.append({'sampling':'equal_strain','window':f'strain_{target:.2f}','start_ps':None,'end_ps':None,'target_strain':target,
                       'indices':ii,'reference_minimum':20.})
    cfg=P.condition(c)
    for boundary in ('t23_lower_ps','t23_upper_ps'):
        hi=2*(int(np.ceil(cfg[boundary]/2))-1);lo=hi-20
        ii=np.flatnonzero((t>=lo)&(t<=hi)&main)
        groups.append({'sampling':'boundary_sensitivity','window':boundary,'start_ps':lo,'end_ps':hi,'target_strain':None,
                       'indices':ii,'reference_minimum':lo})
    return groups


def summarize(env,act,d,sel,ii,intervals,baseline,t,strain):
    row={'snapshot_count':len(ii),'site_count':len(sel),'actual_strain_mean':float(S.finite_mean(strain[ii])),
         'first_time_ps':float(t[ii[0]]) if len(ii) else np.nan,'last_time_ps':float(t[ii[-1]]) if len(ii) else np.nan}
    for vi,radius in enumerate((6,8,10)):
        row[f'void_fraction_R{radius}A']=float(S.finite_mean(env['local_void_fraction'][ii,vi][:,sel]))
    row['global_void_fraction']=float(S.finite_mean(env['global_void_fraction'][ii]))
    row['local_void_excess']=row['void_fraction_R8A']-row['global_void_fraction']
    near=env['nearest_large_void_voxel_A'][ii][:,sel]
    row['nearest_large_void_A']=float(S.finite_mean(near));row['nearest_large_void_valid_site_snapshots']=int(np.isfinite(near).sum())
    for ci,cut in enumerate((4,4.5,5)):
        row[f'contacts_per_heavy_R{cut:g}A']=float(S.finite_mean(env['contact_pairs'][ii,ci][:,sel])/7)
    for di,dt in enumerate(DT):
        jj=intervals[dt];row[f'interval_count_dt{dt}']=len(jj)
        row[f'strain_increment_dt{dt}']=float(S.finite_mean(strain[jj]-strain[jj-dt//2]))
        row[f'first_reference_time_dt{dt}_ps']=float(t[jj[0]]-dt) if len(jj) else np.nan
        for ci,cut in enumerate((5,6)):
            for kind in ('mean','sum'):
                a=env[f'd2_site_{kind}_A2'][jj,di,ci][:,sel]
                row[f'd2_{kind}_dt{dt}_R{cut}A_A2']=float(S.finite_mean(a))
                row[f'd2_{kind}_dt{dt}_R{cut}A_valid_site_intervals']=int(np.isfinite(a).sum())
        for ci,cut in enumerate((4,4.5,5)):
            den=env['reference_contact_pairs'][jj,di,ci][:,sel]
            for mode in ('physical','affine_removed'):
                v=S.pooled_retention(env['retained_pairs_'+mode][jj,di,ci][:,sel],den)
                key=f'{mode}_dt{dt}_R{cut:g}A'
                row['retention_'+key]=v['value'];row['reference_pairs_'+key]=v['denominator']
                row['retained_pairs_'+key]=v['numerator'];row['valid_site_intervals_'+key]=v['valid_site_intervals']
        cooperation=env['cooperation_sums'][jj,di][:,sel]
        valid_cooperation=np.isfinite(cooperation).all(axis=-1)
        row[f'cooperation_dt{dt}']=S.pooled_cooperation(cooperation)
        count=env['cooperation_pair_count'][jj,di][:,sel]
        if np.any(valid_cooperation & (count<0)):raise ValueError('Finite regional cooperation lacks reference-pair count')
        row[f'cooperation_reference_pairs_dt{dt}']=int(np.where(valid_cooperation,count,0).sum())
        row[f'cooperation_valid_site_intervals_dt{dt}']=int(valid_cooperation.sum())
        for name,v in act.items():row[f'{name}_activity_dt{dt}_deg']=float(S.finite_mean(v[jj,di][:,sel]))
    # Dot products of orientation means equal the mean over every actual pair;
    # these identities do not reconstruct a molecule from averaged coordinates.
    for name in ('carbonyl_lab','carbonyl_local'):
        a,b=d[name][ii][:,sel],d[name][baseline][:,sel]
        if len(a) and len(b):
            row[name+'_C1_to_baseline']=float(np.sum(a.mean(0)*b.mean(0),axis=-1).mean())
            qa=np.einsum('tsi,tsj->sij',a,a)/len(a);qb=np.einsum('tsi,tsj->sij',b,b)/len(b)
            row[name+'_C2_to_baseline']=float((1.5*np.sum(qa*qb,axis=(1,2))-.5).mean())
        else:row[name+'_C1_to_baseline']=row[name+'_C2_to_baseline']=np.nan
    for name in ('alpha_methyl','ester_methyl'):
        for harmonic in (1,3):
            a,b=harmonic*d[name][ii][:,sel],harmonic*d[name][baseline][:,sel]
            row[f'{name}_C{harmonic}_to_baseline']=float((np.cos(a).mean(0)*np.cos(b).mean(0)+np.sin(a).mean(0)*np.sin(b).mean(0)).mean()) if len(a) and len(b) else np.nan
    return row


def site_summary(c,mol,env,act,d,groups,qids,qindices):
    rows=[]
    for group in groups:
        if group['sampling']!='stage':continue
        ii=group['indices'];jj=S.paired_interval_indices(d['times_ps'],ii,10,group['reference_minimum'])
        columns={'d2_dt10_R5A_A2':S.finite_mean(env['d2_site_mean_A2'][jj,1,0],axis=0),
                 'void_fraction_R8A':S.finite_mean(env['local_void_fraction'][ii,1],axis=0),
                 'contacts_per_heavy_R4.5A':S.finite_mean(env['contact_pairs'][ii,1],axis=0)/7}
        for name in ('backbone','ester','alpha_methyl','ester_methyl'):
            columns[name+'_activity_dt10_deg']=S.finite_mean(act[name][jj,1],axis=0)
        den=env['reference_contact_pairs'][jj,1,1];num=env['retained_pairs_physical'][jj,1,1];good=(den>0)&(num>=0)
        columns['retention_physical_dt10_R4.5A']=S.ratio(np.where(good,num,0).sum(0),np.where(good,den,0).sum(0))
        co=env['cooperation_sums'][jj,1];valid=np.isfinite(co).all(axis=-1)
        sums=np.where(valid[...,None],co,0).sum(axis=0)
        columns['cooperation_dt10']=S.ratio(sums[:,0],np.sqrt(sums[:,1]*sums[:,2]))
        counts=env['cooperation_pair_count'][jj,1]
        if np.any(valid & (counts<0)):raise ValueError('Finite cooperation components lack a valid reference-pair count')
        columns['cooperation_valid_intervals_dt10']=valid.sum(axis=0)
        columns['cooperation_reference_pairs_dt10']=np.where(valid,counts,0).sum(axis=0)
        for si in range(999):rows.append({'condition':c,'molecule_id':mol,'window':group['window'],
            'anchor_atom_id':int(qids[si]),'backbone_index_1based':int(qindices[si]),
            'snapshot_count':len(ii),'interval_count_dt10':len(jj),**{k:float(v[si]) for k,v in columns.items()}})
    return rows


def correlations(c,mol,env,act,t,groups):
    nt=len(t);delta=np.full((nt,999),np.nan)
    delta[5:]=env['local_void_fraction'][5:,1]-env['local_void_fraction'][:-5,1]
    feats={'d2':env['d2_site_mean_A2'][:,1,0],
       'contact_loss':1-S.ratio(env['retained_pairs_physical'][:,1,1],env['reference_contact_pairs'][:,1,1]),
       'void_increment':delta,**{k:v[:,1] for k,v in act.items()}}
    cfg=P.condition(c);rows=[]
    for sid,sel,lo,hi in groups:
        for scope,end in [('all_pre_onset',cfg['onset_ps']),('pre_t23',cfg['t23_ps'])]:
            for left,right in PAIRS:
                for lag in range(-20,21,2):
                    i=np.arange(nt);j=i+lag//2
                    valid=(j>=0)&(j<nt)&(t>=30)&(t<end)
                    safe=j.clip(0,nt-1);valid&=(t[safe]>=30)&(t[safe]<end)
                    ii,jj=i[valid],j[valid]
                    values=S.association(feats[left][ii][:,sel],feats[right][jj][:,sel])
                    rows.append({'condition':c,'molecule_id':mol,'segment_id':sid,'scope':scope,'left':left,'right':right,
                         'lag_ps':lag,'interval_ps':10,'overlapping_intervals':abs(lag)<10,
                         'lag_definition':'right endpoint occurs lag_ps after left endpoint',**values})
    return rows


def analyze_chain(c,mol):
    started=time.monotonic();out=B.HERE/'conditions'/c/f'chain_{mol:02d}';out.mkdir(parents=True,exist_ok=True)
    qa=E.jload(B.HERE/f'qa/inputs_{c}.json')
    if not qa['passed']:raise ValueError('Independent all50 input join required')
    signature={'condition':c,'molecule_id':mol,'configuration':C.snapshot(c),'inputs_qa':P.fingerprint(B.HERE/f'qa/inputs_{c}.json',True),
       'environment':P.fingerprint(B.HERE/'environment'/c/'complete.json',True),
       'backbone':P.fingerprint(B.HERE/'geometry'/c/f'chain_{mol:02d}/complete.json',True),
       'selection':P.fingerprint(P.STUDY/f'steps12/chains/chain_{mol:02d}/selected_regions.csv',True),
       'implementation':{p.name:P.fingerprint(p,True) for p in [Path(__file__),Path(S.__file__),Path(E.__file__)]}}
    marker=out/'complete.json'
    if marker.exists():
        old=E.jload(marker)
        if old['passed'] and old['signature']==signature and all(P.fingerprint(out/k,True)==v for k,v in old['files'].items()):return old
        raise ValueError('Existing integrated result signature changed')
    root=P.STUDY/'step3/runs'/c/f'geometry/chain_{mol:02d}'
    d={p.stem:np.load(p,mmap_mode='r') for p in root.glob('*.npy')}
    env=E.load_chain(c,mol);t=d['times_ps'];nt=len(t)
    if not np.array_equal(t,env['time_ps']):raise ValueError('Environment/sidegroup times differ')
    with np.load(B.HERE/'geometry'/c/f'chain_{mol:02d}/internal.npz') as z:
        internal={k:z[k] for k in ('site_backbone_activity_deg','site_angle_activity_deg','q_atom_ids')}
    if not np.array_equal(internal['q_atom_ids'],d['q_atom_ids']):raise ValueError('Site identity join failed')
    act=side_activities(d,internal);L=env['box_bounds_A'][:,:,1]-env['box_bounds_A'][:,:,0];strain=L[:,2]/L[0,2]-1
    windows=snapshot_groups(c,t,strain);regions=scope_groups(mol,d['backbone_index_1based']-1);baseline=windows[0]['indices']
    summaries=[]
    for sid,sel,lo,hi in regions:
        for group in windows:
            ii=group['indices'];intervals={dt:S.paired_interval_indices(t,ii,dt,group['reference_minimum']) for dt in DT}
            summaries.append({'condition':c,'molecule_id':mol,'segment_id':sid,'start_backbone_index_1based':lo+1,'end_backbone_index_1based':hi+1,
                **{k:v for k,v in group.items() if k not in ('indices','reference_minimum')},
                **summarize(env,act,d,sel,ii,intervals,baseline,t,strain)})
    P.table(out/'window_summary.csv',summaries)
    P.table(out/'site_window_summary.csv',site_summary(c,mol,env,act,d,windows,d['q_atom_ids'],d['backbone_index_1based']))
    assoc=correlations(c,mol,env,act,t,regions);P.table(out/'local_associations.csv',assoc)
    for a in d.values():a._mmap.close()
    names=['window_summary.csv','site_window_summary.csv','local_associations.csv']
    C.unchanged(signature['configuration'],c)
    result={'passed':True,'signature':signature,'condition':c,'molecule_id':mol,'frames':nt,'sites':999,'fixed_segments':20,
       'regions_including_whole_chain_and_baseline_fold':len(regions),'stage_windows':3,'equal_strain_targets':4,
       'stage_boundary_sensitivities':2,'associations':len(assoc),'files':{k:P.fingerprint(out/k,True) for k in names},
       'elapsed_s':time.monotonic()-started,'independent_replicates':False,'causal_inference':False}
    P.jsave(marker,result);print(c,f'chain {mol:02d} integrated {result["elapsed_s"]:.1f}s',flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--condition',choices=P.CONDITIONS,required=True);parser.add_argument('--chains',default='all')
    args=parser.parse_args();chains=P.CHAINS if args.chains=='all' else list(map(int,args.chains.split(',')))
    for mol in chains:analyze_chain(args.condition,mol);gc.collect()
