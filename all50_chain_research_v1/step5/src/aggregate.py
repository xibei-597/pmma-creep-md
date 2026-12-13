"""Condition summaries and fixed-identity transfer, without inferential p-values."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import backbone as B
import analysis_stats as S
import analysis_configuration as C
P=B.P
PRIMARY=['d2_mean_dt10_R5A_A2','retention_physical_dt10_R4.5A','retention_affine_removed_dt10_R4.5A',
         'local_void_excess','void_fraction_R8A','contacts_per_heavy_R4.5A','cooperation_dt10',
         'backbone_activity_dt10_deg','ester_activity_dt10_deg','alpha_methyl_activity_dt10_deg',
         'ester_methyl_activity_dt10_deg','alpha_methyl_C3_activity_dt10_deg','ester_methyl_C3_activity_dt10_deg']


def verify_completion(path):
    d=json.loads(path.read_text(encoding='utf-8'))
    if not d['passed']:raise ValueError(f'Input calculation incomplete: {path}')
    for name,fp in d['files'].items():
        if P.fingerprint(path.parent/name,True)!=fp:raise ValueError(f'Input file changed: {path.parent/name}')
    for fp in d.get('source_completions',[]):
        source=Path(fp['path'])
        if P.fingerprint(source,True)!=fp:raise ValueError(f'Source completion changed: {source}')
        verify_completion(source)
    for fp in d.get('source_site_tables',[]):
        if P.fingerprint(fp['path'],True)!=fp:raise ValueError('A directly read site table changed')
    for fp in d.get('source_files',[]):
        if P.fingerprint(fp['path'],True)!=fp:raise ValueError('A directly read source file changed')
    return d


def peak_summary(frame):
    finite=frame.loc[np.isfinite(frame.correlation_residual)]
    if not len(finite):return {'value':np.nan,'lag':np.nan,'lags':[],'count':0,'unique':False}
    maximum=float(finite.correlation_residual.max())
    tied=finite.loc[np.isclose(finite.correlation_residual,maximum,atol=1e-12,rtol=1e-9),'lag_ps'].astype(int).sort_values().tolist()
    return {'value':maximum,'lag':tied[0] if len(tied)==1 else np.nan,'lags':tied,'count':len(tied),'unique':len(tied)==1}


def csv_write(path,df):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.csv.tmp')
    df.to_csv(tmp,index=False,encoding='utf-8-sig');tmp.replace(path)


def condition(c):
    out=B.HERE/'tables'/c;out.mkdir(parents=True,exist_ok=True)
    windows=[];geom=[];decomp=[];lag_scores=[];selection=[];inputs=[];source_files=[];configuration=C.snapshot(c)
    for mol in P.CHAINS:
        root=B.HERE/'conditions'/c/f'chain_{mol:02d}'
        accepted=verify_completion(root/'complete.json')
        if accepted['signature']['configuration']!=configuration:raise ValueError('Integrated source uses a different scientific configuration')
        inputs.append(P.fingerprint(root/'complete.json',True))
        d=pd.read_csv(root/'window_summary.csv');windows.append(d)
        if len(d)!=22*9 or set(d.segment_id)!=set([-1,0,*range(1,21)]):raise ValueError('Integrated region/window coverage differs')
        src=B.HERE/'geometry'/c/f'chain_{mol:02d}';verify_completion(src/'complete.json')
        backbone_marker=P.fingerprint(src/'complete.json',True)
        if backbone_marker!=accepted['signature']['backbone']:raise ValueError('Integrated source used different backbone geometry')
        inputs.append(backbone_marker)
        for name,kind in [('window_summary.csv','stage'),('equal_strain_summary.csv','equal_strain')]:
            a=pd.read_csv(src/name);a['sampling']=kind
            if kind=='equal_strain':a['window']=a.target_strain.map(lambda x:f'strain_{x:.2f}')
            geom.append(a)
        for name,kind in [('extension_decomposition.csv','stage'),('equal_strain_decomposition.csv','equal_strain')]:
            a=pd.read_csv(src/name);a['sampling']=kind
            if kind=='equal_strain':a['window']=a.target_strain.map(lambda x:f'strain_{x:.2f}')
            else:a['window']=a.target_window
            decomp.append(a)
        fold=B.HERE/'fold_geometry'/c/f'chain_{mol:02d}';fold_meta=verify_completion(fold/'complete.json')
        if fold_meta['signature']['configuration']!=configuration:raise ValueError('Fold source configuration differs')
        inputs.append(P.fingerprint(fold/'complete.json',True))
        a=pd.read_csv(fold/'window_summary.csv');geom.append(a)
        decomp.append(pd.read_csv(fold/'extension_decomposition.csv'))
        selection_path=P.STUDY/f'steps12/chains/chain_{mol:02d}/selected_regions.csv';selection_fp=P.fingerprint(selection_path,True)
        if selection_fp!=accepted['signature']['selection'] or selection_fp!=fold_meta['signature']['selection']:raise ValueError('Accepted fixed selection changed')
        selected=pd.read_csv(selection_path);selection.append(selected);source_files.append(selection_fp)
        if P.fingerprint(selection_path,True)!=selection_fp:raise ValueError('Fixed selection changed during read')
        corr=pd.read_csv(root/'local_associations.csv')
        for keys,g in corr.groupby(['segment_id','scope','left','right'],sort=False):
            zero=g.loc[g.lag_ps==0].iloc[0];finite=g.loc[np.isfinite(g.correlation_residual)]
            best=peak_summary(finite)
            separated=finite.loc[~finite.overlapping_intervals]
            nonbest=peak_summary(separated)
            lag_scores.append({'condition':c,'molecule_id':mol,'segment_id':keys[0],'scope':keys[1],'left':keys[2],'right':keys[3],
                'zero_lag_correlation':zero.correlation_residual,'zero_mismatch_q05':zero.spatial_mismatch_q05,'zero_mismatch_q95':zero.spatial_mismatch_q95,
                'maximum_correlation':best['value'],'maximum_lag_ps':best['lag'],'maximum_lags_ps':json.dumps(best['lags']),
                'maximum_tie_count':best['count'],'unique_maximum':best['unique'],
                'maximum_nonoverlap_correlation':nonbest['value'],'maximum_nonoverlap_lag_ps':nonbest['lag'],
                'maximum_nonoverlap_lags_ps':json.dumps(nonbest['lags']),'maximum_nonoverlap_tie_count':nonbest['count'],'unique_nonoverlap_maximum':nonbest['unique'],
                'tested_lags':len(g),'finite_lags':len(finite),'selection_note':'Descriptive maximum over the prespecified lag grid; not a causal delay or p-value.'})
    w=pd.concat(windows,ignore_index=True);g=pd.concat(geom,ignore_index=True);d=pd.concat(decomp,ignore_index=True)
    sel=pd.concat(selection,ignore_index=True);scores=[];contrasts=[];strain=[];sensitivity=[]
    for mol in P.CHAINS:
        s=sel.loc[sel.molecule_id==mol];peak=int(s.loc[s.role=='primary_peak','segment_id'].iloc[0]);ctrl=int(s.loc[s.role=='matched_low_change','segment_id'].iloc[0])
        table=w.loc[w.molecule_id==mol].set_index(['segment_id','sampling','window'])
        gp=d.loc[(d.molecule_id==mol)&(d.segment_id==peak)&(d.sampling=='stage')&(d.window=='late_pre_onset')].iloc[0]
        score={'condition':c,'molecule_id':mol,'primary_peak_segment_id':peak,'matched_control_segment_id':ctrl,
              'delta_R_A':gp.delta_R_A,'delta_abs_z_A':gp.delta_abs_z_A,'length_abs_z_A':gp.length_abs_z_A,'direction_abs_z_A':gp.direction_abs_z_A,
              'shapley_length_R_A':gp.shapley_length_R_A,'shapley_angle_R_A':gp.shapley_angle_R_A,'shapley_torsion_R_A':gp.shapley_torsion_R_A,
              'abs_direction_exceeds_abs_length_z':abs(gp.direction_abs_z_A)>abs(gp.length_abs_z_A)}
        p0,p1=[table.loc[(peak,'stage',k)] for k in ('baseline','late_pre_onset')]
        q0,q1=[table.loc[(ctrl,'stage',k)] for k in ('baseline','late_pre_onset')]
        metrics=list(dict.fromkeys(PRIMARY+[k for k in w.columns if k.startswith('d2_mean_dt') and k.endswith('_A2')]
                         +[k for k in w.columns if k.startswith('retention_')]))
        for metric in metrics:
            row={'condition':c,'molecule_id':mol,'metric':metric,'peak_segment_id':peak,'control_segment_id':ctrl,
                 'peak_baseline':p0[metric],'peak_late':p1[metric],'control_baseline':q0[metric],'control_late':q1[metric],
                 'peak_change':p1[metric]-p0[metric],'control_change':q1[metric]-q0[metric],
                 'difference_in_differences':(p1[metric]-p0[metric])-(q1[metric]-q0[metric])}
            if metric in PRIMARY:contrasts.append(row)
            if metric.startswith(('d2_mean_dt','retention_')):sensitivity.append(row)
        score.update(peak_D2_late_A2=p1['d2_mean_dt10_R5A_A2'],control_D2_late_A2=q1['d2_mean_dt10_R5A_A2'],
                     peak_D2_change_A2=p1['d2_mean_dt10_R5A_A2']-p0['d2_mean_dt10_R5A_A2'],
                     control_D2_change_A2=q1['d2_mean_dt10_R5A_A2']-q0['d2_mean_dt10_R5A_A2'],
                     peak_contact_retention_change=p1['retention_physical_dt10_R4.5A']-p0['retention_physical_dt10_R4.5A'],
                     control_contact_retention_change=q1['retention_physical_dt10_R4.5A']-q0['retention_physical_dt10_R4.5A'])
        scores.append(score)
        for target in (.07,.09,.11,.14):
            pn,qn=[table.loc[(sid,'equal_strain',f'strain_{target:.2f}')] for sid in (peak,ctrl)]
            for metric in PRIMARY:
                strain.append({'condition':c,'molecule_id':mol,'target_strain':target,'metric':metric,
                    'peak':pn[metric],'control':qn[metric],'difference':pn[metric]-qn[metric],
                    'snapshot_count':pn.snapshot_count,'interval_count_dt10':pn.interval_count_dt10,
                    'actual_strain_mean':pn.actual_strain_mean,'strain_increment_dt10':pn.strain_increment_dt10,
                    'first_time_ps':pn.first_time_ps,'last_time_ps':pn.last_time_ps})
    outputs={'window_summary.csv':w,'geometry_window_summary.csv':g,'extension_decomposition.csv':d,
             'lag_association_summary.csv':pd.DataFrame(lag_scores),'mechanism_scorecard.csv':pd.DataFrame(scores),
             'fixed_peak_control_contrasts.csv':pd.DataFrame(contrasts),'equal_strain_peak_control.csv':pd.DataFrame(strain),
             'D2_contact_sensitivity.csv':pd.DataFrame(sensitivity),'baseline_fixed_selection.csv':sel}
    for name,df in outputs.items():csv_write(out/name,df)
    C.unchanged(configuration,c)
    for fp in inputs:
        if P.fingerprint(fp['path'],True)!=fp:raise ValueError('Condition source completion changed during aggregation')
        verify_completion(Path(fp['path']))
    for fp in source_files:
        if P.fingerprint(fp['path'],True)!=fp:raise ValueError('Condition source file changed during aggregation')
    P.jsave(out/'complete.json',{'passed':True,'condition':c,'configuration':configuration,'chains':50,'fixed_segments':1000,'regions':1100,
        'source_completions':inputs,'source_files':source_files,'files':{k:P.fingerprint(out/k,True) for k in outputs},
        'table_rows':{k:len(v) for k,v in outputs.items()},'code':P.fingerprint(__file__,True),
        'independent_replicates':False,'causal_inference':False})
    print(c,'condition aggregate complete',flush=True)


def pattern(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float);good=np.isfinite(x)&np.isfinite(y)
    n=int(good.sum());r=S.correlation(x,y)
    spearman=S.correlation(rankdata(x[good]),rankdata(y[good])) if n>=8 else np.nan
    if good.all():
        a,b=x-x.mean(),y-y.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
        shift=np.fft.irfft(np.conj(np.fft.rfft(a))*np.fft.rfft(b),n=len(x))/den if den>1e-20 else np.full(len(x),np.nan)
        null=shift[4:len(x)-3]
    else:null=np.array([S.correlation(x,np.roll(y,i)) for i in range(4,len(x)-3)])
    null=null[np.isfinite(null)]
    return {'pearson_same_site':r,'spearman_same_site':spearman,'valid_sites':n,
            'spatial_mismatch_q05':np.quantile(null,.05) if len(null) else np.nan,'spatial_mismatch_q95':np.quantile(null,.95) if len(null) else np.nan}


def global_summary():
    out=B.HERE/'tables';completions=[]
    configurations={c:C.snapshot(c) for c in P.CONDITIONS}
    names=['mechanism_scorecard.csv','fixed_peak_control_contrasts.csv','equal_strain_peak_control.csv','D2_contact_sensitivity.csv','lag_association_summary.csv']
    frames={name:[] for name in names};transfer=[];distribution=[];site_dependencies={};source_records={}
    for c in P.CONDITIONS:
        meta=verify_completion(out/c/'complete.json')
        if meta['configuration']!=configurations[c]:raise ValueError('Condition aggregate scientific configuration is obsolete')
        source_records[c]={str(Path(fp['path']).resolve()):fp for fp in meta['source_completions']}
    for c in P.CONDITIONS:
        root=out/c;verify_completion(root/'complete.json');completions.append(P.fingerprint(root/'complete.json',True))
        for name in names:frames[name].append(pd.read_csv(root/name))
        windows=pd.read_csv(root/'window_summary.csv')
        for metric in PRIMARY:
            for sampling,window in [('stage','baseline'),('stage','late_pre_onset'),*[( 'equal_strain',f'strain_{v:.2f}') for v in (.07,.09,.11,.14)]]:
                v=windows.loc[(windows.segment_id==0)&(windows.sampling==sampling)&(windows.window==window),metric].to_numpy()
                v=v[np.isfinite(v)]
                distribution.append({'condition':c,'metric':metric,'sampling':sampling,'window':window,'valid_chains':len(v),
                    'mean':v.mean() if len(v) else np.nan,'median':np.median(v) if len(v) else np.nan,
                    'q25':np.quantile(v,.25) if len(v) else np.nan,'q75':np.quantile(v,.75) if len(v) else np.nan,
                    'min':v.min() if len(v) else np.nan,'max':v.max() if len(v) else np.nan})
        if c==P.BASE:continue
        for mol in P.CHAINS:
            pair=[]
            for input_condition in (P.BASE,c):
                folder=B.HERE/'conditions'/input_condition/f'chain_{mol:02d}';marker=folder/'complete.json'
                expected_marker=source_records[input_condition].get(str(marker.resolve()))
                if expected_marker is None or P.fingerprint(marker,True)!=expected_marker:raise ValueError('Site-chain completion differs from accepted condition aggregate')
                complete=verify_completion(marker);site=folder/'site_window_summary.csv'
                expected_site=complete['files']['site_window_summary.csv'];df=pd.read_csv(site)
                if P.fingerprint(site,True)!=expected_site:raise ValueError('Site table changed during read')
                site_dependencies[str(site)]=expected_site;pair.append(df)
            base,dest=pair
            keys=['d2_dt10_R5A_A2','void_fraction_R8A','contacts_per_heavy_R4.5A','backbone_activity_dt10_deg','ester_activity_dt10_deg',
                  'alpha_methyl_activity_dt10_deg','ester_methyl_activity_dt10_deg','retention_physical_dt10_R4.5A','cooperation_dt10']
            for metric in keys:
                for mode in ('late_pre_onset','late_minus_baseline'):
                    vectors=[]
                    for df in (base,dest):
                        a=df.loc[df.window=='late_pre_onset'].sort_values('backbone_index_1based');v=a[metric].to_numpy()
                        if mode=='late_minus_baseline':
                            b=df.loc[df.window=='baseline'].sort_values('backbone_index_1based')
                            if not np.array_equal(a.anchor_atom_id,b.anchor_atom_id):raise ValueError('Within-condition site IDs changed')
                            v=v-b[metric].to_numpy()
                        if np.any(np.diff(a.backbone_index_1based.to_numpy())<=0):raise ValueError('Backbone site order is not unique/increasing')
                        vectors.append((a.anchor_atom_id.to_numpy(),v))
                    if not np.array_equal(vectors[0][0],vectors[1][0]) or len(vectors[0][0])!=999:raise ValueError('Cross-condition site identity mismatch')
                    transfer.append({'baseline_condition':P.BASE,'condition':c,'molecule_id':mol,'feature':metric,'comparison':mode,
                                     **pattern(vectors[0][1],vectors[1][1])})
    for name,parts in frames.items():csv_write(out/name,pd.concat(parts,ignore_index=True))
    csv_write(out/'fixed_site_pattern_transfer.csv',pd.DataFrame(transfer));csv_write(out/'chain_distribution.csv',pd.DataFrame(distribution))
    results=names+['fixed_site_pattern_transfer.csv','chain_distribution.csv']
    for c in P.CONDITIONS:C.unchanged(configurations[c],c)
    for fp in completions:
        if P.fingerprint(fp['path'],True)!=fp:raise ValueError('Condition aggregate changed during global summary')
        verify_completion(Path(fp['path']))
    P.jsave(out/'complete.json',{'passed':True,'conditions':P.CONDITIONS,'chains_per_condition':50,'condition_chain_pairs':300,
         'source_completions':completions,'source_site_tables':list(site_dependencies.values()),
         'configuration_by_condition':configurations,
         'files':{k:P.fingerprint(out/k,True) for k in results},'code':P.fingerprint(__file__,True),
         'fixed_site_transfer_rows':len(transfer),'independent_replicates':False,'causal_inference':False})
    print('All six conditions / 300 matched chain cases aggregated',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--condition',choices=P.CONDITIONS+['all','global'],required=True);args=p.parse_args()
    if args.condition=='global':global_summary()
    else:
        for c in (P.CONDITIONS if args.condition=='all' else [args.condition]):condition(c)
