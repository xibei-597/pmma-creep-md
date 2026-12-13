"""Complete backbone/20-segment statistics; one atomically committed chain at a time."""
from __future__ import annotations
import time
from common import *
from kernels import internal_coordinates, circular_difference, sector_labels, persistent_sector_events, chord_decomposition, bonded_energies, internal_shapley
from fast_geometry import chords,shapley

EVENT_FIELDS=['molecule_id','dihedral_start_index_1based','central_bond_start_index_1based','atom_ids','from_sector','to_sector','last_old_core_ps','arrival_ps','confirmation_ps','main_pre_onset_event','minimum_observed_new_core_span_ps']

def forcefield():
    pars={}
    for line in FF.read_text().splitlines():
        t=line.split('#',1)[0].split()
        if t and t[0] in ('bond_coeff','angle_coeff','dihedral_coeff'):pars[t[0],int(t[1])]=list(map(float,t[2:]))
    return pars['bond_coeff',1],pars['angle_coeff',3],pars['dihedral_coeff',3]

def region_metrics(x,l,a,p):
    v=x[:,-1]-x[:,0];r=np.linalg.norm(v,axis=-1);contour=l.sum(1)
    return {'R_A':r,'abs_z_A':abs(v[:,2]),'signed_z_A':v[:,2],'contour_A':contour,'straightness':r/contour,
            'mean_bond_A':l.mean(1),'mean_angle_deg':np.rad2deg(a).mean(1),'trans_fraction':(sector_labels(p)==2).mean(1)}

def analyze_chain(mol,signature):
    start=time.monotonic();folder=HERE/f'chains/chain_{mol:02d}';folder.mkdir(parents=True,exist_ok=True)
    jsave(folder/'completion.json',{'complete':False,'passed':False,'molecule_id':mol,'signature':signature,'state':'running'})
    d=load_npz(PUBLIC/f'chain_{mol:02d}/backbone.npz');x=d['coordinates_A'];t=d['times_ps'];ids=d['atom_ids'];edges=d['segment_edges_index0']
    l,a,p=internal_coordinates(x);base=window(t,'baseline');late=window(t,'late_pre_onset');params=forcefield()
    events,core=persistent_sector_events(p,45,3);eventrows=[]
    for ev in events:
        j=ev['dihedral_index0']
        eventrows.append({'molecule_id':mol,'dihedral_start_index_1based':j+1,'central_bond_start_index_1based':j+2,
                          'atom_ids':'-'.join(map(str,ids[j:j+4])),'from_sector':['G-','G+','T'][ev['from_sector']],
                          'to_sector':['G-','G+','T'][ev['to_sector']],'last_old_core_ps':float(t[ev['last_old_core_frame']]),
                          'arrival_ps':float(t[ev['arrival_frame']]),'confirmation_ps':float(t[ev['confirmation_frame']]),
                          'main_pre_onset_event':bool(t[ev['confirmation_frame']]<398),
                          'minimum_observed_new_core_span_ps':float(t[ev['confirmation_frame']]-t[ev['arrival_frame']])})
    sensitivities=[];event_defs={}
    for half in (35,45):
        for dwell in (3,5):
            evs=events if (half,dwell)==(45,3) else persistent_sector_events(p,half,dwell)[0]
            good=[ev for ev in evs if t[ev['confirmation_frame']]<398];event_defs[half,dwell]=good
            for seg,s,e in [(0,0,1999)]+[(j+1,int(s),int(e)) for j,(s,e) in enumerate(zip(edges[:-1],edges[1:]))]:
                selected=[ev for ev in good if s<=ev['dihedral_index0']<e-2]
                sensitivities.append({'molecule_id':mol,'segment_id':seg,'scope':'whole_chain' if seg==0 else 'fixed_segment',
                                      'core_halfwidth_deg':half,'consecutive_frames':dwell,'minimum_saved_span_ps':2*(dwell-1),
                                      'pre_onset_events':len(selected),'dihedrals_with_event':len({ev['dihedral_index0'] for ev in selected}),
                                      'total_dihedrals':e-s-2})
    n_events=np.bincount([ev['dihedral_index0'] for ev in event_defs[45,3]],minlength=1997)
    # All sites, including the interactions spanning segment boundaries.
    bondrows=[{'molecule_id':mol,'bond_start_index_1based':j+1,'atom_ids':f'{ids[j]}-{ids[j+1]}',
               'baseline_mean_A':float(l[base,j].mean()),'late_mean_A':float(l[late,j].mean()),'mean_change_A':float(l[late,j].mean()-l[base,j].mean()),
               'baseline_std_A':float(l[base,j].std()),'late_std_A':float(l[late,j].std())} for j in range(1999)]
    anglerows=[{'molecule_id':mol,'angle_center_index_1based':j+2,'atom_ids':'-'.join(map(str,ids[j:j+3])),
                'baseline_mean_deg':float(np.rad2deg(a[base,j]).mean()),'late_mean_deg':float(np.rad2deg(a[late,j]).mean()),
                'mean_change_deg':float(np.rad2deg(a[late,j].mean()-a[base,j].mean()))} for j in range(1998)]
    z0=np.exp(1j*p[base]).mean(0);z1=np.exp(1j*p[late]).mean(0)
    torsionrows=[{'molecule_id':mol,'dihedral_start_index_1based':j+1,'atom_ids':'-'.join(map(str,ids[j:j+4])),
                 'baseline_circular_mean_deg':float(np.rad2deg(np.angle(z0[j]))),'late_circular_mean_deg':float(np.rad2deg(np.angle(z1[j]))),
                 'circular_mean_change_deg':float(np.rad2deg(circular_difference(np.angle(z1[j]),np.angle(z0[j])))),
                 'baseline_resultant_length':float(abs(z0[j])),'late_resultant_length':float(abs(z1[j])),
                 'pre_onset_observed_sector_changes':int(n_events[j])} for j in range(1997)]
    centers=np.arange(20,1980);v0=x[:,centers]-x[:,centers-20];v1=x[:,centers+20]-x[:,centers]
    denominator=np.linalg.norm(v0,axis=-1)*np.linalg.norm(v1,axis=-1);assert np.all(denominator>1e-12)
    bend=np.rad2deg(np.arccos(np.clip((v0*v1).sum(-1)/denominator,-1,1)))
    bend0=bend[base].mean(0);bend1=bend[late].mean(0);fold=int(centers[np.argmax(bend0)])
    fs=min(max(fold-50,0),1899)
    foldrows=[{'molecule_id':mol,'center_index_1based':int(c+1),'center_atom_id':int(ids[c]),'tangent_span_bonds_each_side':20,
               'baseline_bend_deg':float(bend0[j]),'late_bend_deg':float(bend1[j]),'opening_angle_change_deg':float(bend0[j]-bend1[j])} for j,c in enumerate(centers)]
    regions=[(f'chain{mol}_segment_{j+1:02d}','fixed_segment',j+1,int(s),int(e)) for j,(s,e) in enumerate(zip(edges[:-1],edges[1:]))]
    regions.extend([(f'chain{mol}_whole_chain','whole_chain',0,0,1999),(f'chain{mol}_baseline_fold','baseline_fold',-1,fs,fs+100)])
    ranking=[];frames=[];windows=[];decomps=[];hist=[];region_data={};worst_replay=worst_decomp=worst_shapley=0.
    for rid,role,seg,s,e in regions:
        rx=x[:,s:e+1];rl=l[:,s:e];ra=a[:,s:e-1];rp=p[:,s:e-2];metrics=region_metrics(rx,rl,ra,rp)
        region_data[rid]=(metrics,s,e)
        prefix={'roi_id':rid,'molecule_id':mol,'role':role,'segment_id':seg,'start_index_1based':s+1,'end_index_1based':e+1}
        replay=chords(rl,ra,rp);worst_replay=max(worst_replay,float(np.max(abs(replay-metrics['R_A']))))
        if role=='fixed_segment':
            ranking.append({'molecule_id':mol,'segment':seg,'segment_id':seg,'start_index_1based':s+1,'end_index_1based':e+1,
                            'start_atom_id':int(ids[s]),'end_atom_id':int(ids[e]),'bond_count':e-s,
                            'baseline_abs_z_A':float(metrics['abs_z_A'][base].mean()),'late_abs_z_A':float(metrics['abs_z_A'][late].mean()),
                            'delta_abs_z_A':float(metrics['abs_z_A'][late].mean()-metrics['abs_z_A'][base].mean()),
                            'delta_R_A':float(metrics['R_A'][late].mean()-metrics['R_A'][base].mean()),
                            'baseline_straightness':float(metrics['straightness'][base].mean()),'late_straightness':float(metrics['straightness'][late].mean())})
        ev_selected=[ev for ev in events if s<=ev['dihedral_index0']<e-2]
        event_frame_count=np.bincount([ev['confirmation_frame'] for ev in ev_selected],minlength=len(t))
        for i,tt in enumerate(t):
            frames.append({**prefix,'time_ps':float(tt),'regime':'pre_onset' if tt<398 else 'instability_transition',
                           **{k:float(v[i]) for k,v in metrics.items()},'confirmed_sector_events':int(event_frame_count[i])})
        for wn in WINDOWS:
            w=window(t,wn);energy=bonded_energies(rl[w],ra[w],rp[w],*params)
            windows.append({**prefix,'window':wn,'frames':len(w),'bonds':e-s,'angles':e-s-1,'dihedrals':e-s-2,
                            **{k:float(v[w].mean()) for k,v in metrics.items()},
                            'bond_p05_A':float(np.quantile(rl[w],.05)),'bond_p95_A':float(np.quantile(rl[w],.95)),
                            'max_bond_A':float(rl[w].max()),'angle_p05_deg':float(np.rad2deg(np.quantile(ra[w],.05))),
                            'angle_p95_deg':float(np.rad2deg(np.quantile(ra[w],.95))),
                            'observed_confirmed_sector_changes':int(event_frame_count[w].sum()),
                            **{f'mean_{name}_energy_kcal_mol_per_term':float(ee.mean()) for name,ee in zip(['bond','angle','dihedral'],energy)}})
            if role=='whole_chain':
                for metric,vals,bins in [('bond_A',rl[w],np.linspace(0,4,161)),('angle_deg',np.rad2deg(ra[w]),np.linspace(0,180,91)),('dihedral_deg',np.rad2deg(rp[w]),np.linspace(-180,180,73))]:
                    count,bounds=np.histogram(vals,bins=bins);assert count.sum()==vals.size
                    for bi,c in enumerate(count):hist.append({'molecule_id':mol,'scope':'whole_chain','window':wn,'metric':metric,'bin_left':float(bounds[bi]),'bin_right':float(bounds[bi+1]),'count':int(c),'density':float(c/(vals.size*(bounds[bi+1]-bounds[bi])))})
        for wn in ('pre_acceleration','late_pre_onset','transition'):
            target=window(t,wn);ib,it=np.meshgrid(base,target,indexing='ij');ib=ib.ravel();it=it.ravel()
            dd=chord_decomposition(rx[ib],rx[it]);ss,delta=shapley(rl,ra,rp,ib,it)
            worst_decomp=max(worst_decomp,*[float(np.max(abs(dd['length_'+q]+dd['direction_'+q]-dd['delta_'+q]))) for q in ['R_A','abs_z_A']])
            worst_shapley=max(worst_shapley,float(np.max(abs(ss.sum(-1)-delta))),float(np.max(abs(delta-dd['delta_R_A']))))
            decomps.append({**prefix,'baseline_window':'baseline','target_window':wn,'snapshot_pairs':len(ib),
                            **{k:float(v.mean()) for k,v in dd.items()},'shapley_bond_length_R_A':float(ss[:,0].mean()),
                            'shapley_valence_angle_R_A':float(ss[:,1].mean()),'shapley_dihedral_R_A':float(ss[:,2].mean()),'geometry_only_not_causal':True})
    order=sorted(range(20),key=lambda j:(-ranking[j]['delta_abs_z_A'],j))
    for rank,j in enumerate(order,1):ranking[j]['growth_rank']=rank
    hot=order[0];candidates=sorted([j for j in range(20) if j!=hot],key=lambda j:(abs(ranking[j]['baseline_straightness']-ranking[hot]['baseline_straightness']),j))[:5]
    control=min(candidates,key=lambda j:(abs(ranking[j]['delta_abs_z_A']),j));selected=[]
    for role,j in [('primary_peak',hot),('matched_low_change',control)]:
        selected.append({'roi_id':f'chain{mol}_{role}','canonical_roi_id':f'chain{mol}_segment_{j+1:02d}','role':role,**ranking[j]})
    fold_metrics=region_data[f'chain{mol}_baseline_fold'][0]
    selected.append({'roi_id':f'chain{mol}_baseline_fold','canonical_roi_id':f'chain{mol}_baseline_fold','role':'baseline_fold','molecule_id':mol,
                     'segment':0,'segment_id':-1,'start_index_1based':fs+1,'end_index_1based':fs+101,'start_atom_id':int(ids[fs]),'end_atom_id':int(ids[fs+100]),
                     'bond_count':100,'baseline_abs_z_A':float(fold_metrics['abs_z_A'][base].mean()),'late_abs_z_A':float(fold_metrics['abs_z_A'][late].mean()),
                     'delta_abs_z_A':float(fold_metrics['abs_z_A'][late].mean()-fold_metrics['abs_z_A'][base].mean()),
                     'delta_R_A':float(fold_metrics['R_A'][late].mean()-fold_metrics['R_A'][base].mean()),
                     'baseline_straightness':float(fold_metrics['straightness'][base].mean()),'late_straightness':float(fold_metrics['straightness'][late].mean()),'growth_rank':0})
    if mol in (41,13,27):
        legacy=next(r for r in rows(OLD/'tables/selected_regions.csv') if int(r['molecule_id'])==mol and r['role']=='legacy_tc_peak')
        j=int(legacy['segment'])-1
        selected.append({'roi_id':f'chain{mol}_legacy_tc_peak','canonical_roi_id':f'chain{mol}_segment_{j+1:02d}','role':'legacy_tc_peak',**ranking[j]})
    sensitivity=[]
    for nseg in (10,20,40):
        es=np.round(np.linspace(0,1999,nseg+1)).astype(int)
        for label,br,lr in [('primary',(20,40),(376,396)),('earlier_baseline',(10,30),(376,396)),('later_baseline',(40,60),(376,396)),('narrow_late',(20,40),(386,396))]:
            ib=(t>=br[0])&(t<=br[1]);it=(t>=lr[0])&(t<=lr[1]);v=abs(x[:,es[1:],2]-x[:,es[:-1],2]);change=v[it].mean(0)-v[ib].mean(0);j=int(np.argmax(change))
            sensitivity.append({'molecule_id':mol,'segments_per_chain':nseg,'window_variant':label,'baseline_start_ps':br[0],'baseline_end_ps':br[1],
                                'late_start_ps':lr[0],'late_end_ps':lr[1],'peak_segment':j+1,'start_index_1based':int(es[j]+1),'end_index_1based':int(es[j+1]+1),
                                'delta_abs_z_A':float(change[j]),'overlaps_primary_100_bond_peak':bool(es[j]<edges[hot+1] and es[j+1]>edges[hot])})
    # Independent legacy full NumPy implementation on each reference primary ROI.
    fast_error=0.
    if mol in (41,13,27):
        s,e=edges[hot:hot+2];before=x[[base[0],base[-1]],s:e+1];after=x[[late[0],late[-1]],s:e+1]
        ref_ss,ref_delta=internal_shapley(before,after);got,got_delta=shapley(l[:,s:e],a[:,s:e-1],p[:,s:e-2],base[[0,-1]],late[[0,-1]])
        fast_error=float(np.max(abs(ref_ss-got)));assert fast_error<1e-8 and np.max(abs(ref_delta-got_delta))<1e-8
    assert worst_replay<1e-7 and worst_decomp<1e-8 and worst_shapley<1e-7
    chain_metrics=region_data[f'chain{mol}_whole_chain'][0]
    chainrows=[{'molecule_id':mol,'time_ps':float(tt),'regime':'pre_onset' if tt<398 else 'instability_transition',
                'Rg_A':float(np.sqrt((x[i]*x[i]).sum(-1).mean())),'end_to_end_A':float(chain_metrics['R_A'][i]),
                'mean_bond_A':float(l[i].mean()),'max_bond_A':float(l[i].max()),'mean_angle_deg':float(np.rad2deg(a[i]).mean()),
                'trans_geometric_fraction':float((sector_labels(p[i])==2).mean())} for i,tt in enumerate(t)]
    npzsave(folder/'arrays.npz',**d,lengths_A=l,angles_rad=a,dihedrals_rad=p,core_labels=core,
            segment_R_A=np.stack([region_data[f'chain{mol}_segment_{j:02d}'][0]['R_A'] for j in range(1,21)],1),
            segment_abs_z_A=np.stack([region_data[f'chain{mol}_segment_{j:02d}'][0]['abs_z_A'] for j in range(1,21)],1),
            fold_centers_index0=centers,fold_bend_deg=bend)
    tables={'segment_ranking.csv':ranking,'region_frame_metrics.csv':frames,'region_window_summary.csv':windows,'extension_decomposition.csv':decomps,
            'selected_regions.csv':selected,'selection_sensitivity.csv':sensitivity,'sector_definition_sensitivity.csv':sensitivities,
            'bond_site_summary.csv':bondrows,'angle_site_summary.csv':anglerows,'torsion_site_summary.csv':torsionrows,
            'fold_site_map.csv':foldrows,'geometry_histograms.csv':hist,'chain_frame_metrics.csv':chainrows}
    for name,rs in tables.items():csvsave(folder/name,rs)
    csvsave(folder/'observed_sector_changes.csv',eventrows,EVENT_FIELDS)
    qa={'passed':True,'molecule_id':mol,'segment_count':20,'frames':206,'main_frames':199,'diagnostic_frames':7,
        'bond_sites':len(bondrows),'angle_sites':len(anglerows),'torsion_sites':len(torsionrows),'observed_events':len(events),
        'max_internal_replay_chord_error_A':worst_replay,'max_length_direction_identity_error_A':worst_decomp,
        'max_internal_shapley_identity_error_A':worst_shapley,'compiled_vs_legacy_max_error_A':fast_error,
        'fold_center_index_1based':fold+1,'table_rows':{n:len(rs) for n,rs in tables.items()},'elapsed_seconds':time.monotonic()-start}
    jsave(folder/'qa.json',qa)
    completion={'complete':True,'passed':True,'molecule_id':mol,'signature':signature,'files':file_records(folder,exclude=('completion.json',)),
                'elapsed_seconds':time.monotonic()-start}
    jsave(folder/'completion.json',completion)
    return qa
