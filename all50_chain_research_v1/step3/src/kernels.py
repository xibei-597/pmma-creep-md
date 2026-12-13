"""PMMA geometry and descriptive finite-window statistics, Å / rad / ps.

Definitions preserve old step3. No event-rate, equilibrium, or causality claim.
Geometry is processed by frame; analysis only holds one chain at a time.
"""
from __future__ import annotations
import numpy as np
from io_utils import table, jsave

KINDS = ['ester_root','alpha_methyl','ester_methyl']
ANGLE_KINDS = KINDS + ['ester_plane']
ALL_KINDS = ANGLE_KINDS + ['backbone_torsion','backbone_angle']
GEOMETRY_SHAPES = {'ester_root':(999,), 'ester_carbonyl':(999,), 'ester_plane':(999,),
    'alpha_methyl':(999,3),'ester_methyl':(999,3), 'carbonyl_lab':(999,3),
    'carbonyl_local':(999,3),'backbone_tangent_lab':(999,3),
    'backbone_dihedrals':(1997,), 'backbone_angles':(1998,)}

def unit(v):
    norm = np.linalg.norm(v,axis=-1,keepdims=True)
    if not np.isfinite(v).all() or np.any(norm<1e-10): raise ValueError('Undefined local direction')
    return v/norm

def cdiff(a,b): return np.arctan2(np.sin(a-b), np.cos(a-b))

def torsion(x):
    e=unit(x[...,2,:]-x[...,1,:]);v=x[...,0,:]-x[...,1,:];w=x[...,3,:]-x[...,2,:]
    v=unit(v-np.sum(v*e,axis=-1)[...,None]*e)
    w=unit(w-np.sum(w*e,axis=-1)[...,None]*e)
    return np.arctan2(np.sum(np.cross(e,v)*w,axis=-1), np.sum(v*w,axis=-1))

def local_frame(previous,center,following):
    bm,bp=unit(previous-center),unit(following-center)
    z=unit(bp-bm); y=unit(np.cross(bm,bp)); x=unit(np.cross(y,z))
    return np.stack([x,y,z],axis=-1)

def geometry_chain(coords,site_local,backbone_local,bounds=None):
    """One frame, arbitrary ID-sorted coordinates; site columns match CONTRACT."""
    x=np.asarray(coords); s=np.asarray(site_local); bb=np.asarray(backbone_local)
    length=None if bounds is None else np.diff(np.asarray(bounds),axis=1)[:,0]
    def vec(v): return v if length is None else v-length*np.rint(v/length)
    def phi(cols):
        q=x[s[:,cols]]; b=vec(np.diff(q,axis=-2))
        q=np.concatenate([np.zeros((*b.shape[:-2],1,3)),np.cumsum(b,axis=-2)],axis=-2)
        return torsion(q)
    out={'ester_root':phi([0,1,4,6]),'ester_carbonyl':phi([0,1,4,5]),'ester_plane':phi([1,4,6,7])}
    out['alpha_methyl']=np.stack([phi([0,1,3,h]) for h in [8,9,10]],axis=-1)
    out['ester_methyl']=np.stack([phi([4,6,7,h]) for h in [11,12,13]],axis=-1)
    fm=local_frame(vec(x[s[:,0]]-x[s[:,1]]),np.zeros((len(s),3)),vec(x[s[:,2]]-x[s[:,1]]))
    co=unit(vec(x[s[:,5]]-x[s[:,4]]))
    out['carbonyl_lab']=co;out['carbonyl_local']=np.einsum('si,sij->sj',co,fm)
    out['backbone_tangent_lab']=fm[:,:,2]
    b=vec(np.diff(x[bb],axis=0));u=unit(b)
    out['backbone_angles']=np.arccos(np.clip(-np.sum(u[:-1]*u[1:],axis=-1),-1,1))
    q=np.stack([np.zeros_like(b[:-2]),b[:-2],b[:-2]+b[1:-1],b[:-2]+b[1:-1]+b[2:]],axis=1)
    out['backbone_dihedrals']=torsion(q)
    return out

def extract_geometry(a,bounds,mapping,chains):
    """Generator prevents simultaneous all-chain time histories in memory."""
    for chain in chains:
        mask=mapping['site_mol']==chain
        s=mapping['site_ids'][mask]-1
        yield chain,geometry_chain(a[:,3:6],s,mapping['backbone_ids'][chain-1]-1,bounds)

def angle_activity(phi,k):
    v=np.abs(cdiff(phi[k:],phi[:-k]))
    return v.mean(axis=-1) if phi.ndim==3 else v

def backbone_activity(d,k,kind='torsion'):
    phi=d['backbone_dihedrals'] if kind=='torsion' else d['backbone_angles']
    value=np.abs(cdiff(phi[k:],phi[:-k]));reach=3 if kind=='torsion' else 2
    indices=d['backbone_index_1based'][:,None]-1+np.arange(-reach,1)[None,:]
    valid=(indices>=0)&(indices<phi.shape[1])
    return (value[:,indices.clip(0,phi.shape[1]-1)]*valid[None,:,:]).sum(-1)/valid.sum(-1)[None,:]

def signals(d,k):
    return {**{key:angle_activity(d[key],k) for key in ANGLE_KINDS},
            'backbone_torsion':backbone_activity(d,k),'backbone_angle':backbone_activity(d,k,'angle')}

def two_way_center(x): return x-x.mean(0,keepdims=True)-x.mean(1,keepdims=True)+x.mean()

def corr(x,y):
    x=np.asarray(x).ravel();y=np.asarray(y).ravel();x=x-x.mean();y=y-y.mean()
    den=np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.dot(x,y)/den) if den>1e-12 else None

def lag_pair(x,y,shift):
    if shift>0: return x[:-shift],y[shift:]
    if shift<0: return x[-shift:],y[:shift]
    return x,y

def shifted_reference(a,b):
    a=two_way_center(a);b=two_way_center(b)
    den=np.linalg.norm(a)*np.linalg.norm(b)
    if den<=1e-12 or len(a)<2: return None,None,None,0
    # FFT is only across sites: time series and their lag alignment are preserved.
    values=np.fft.irfft(np.conj(np.fft.rfft(a,axis=1))*np.fft.rfft(b,axis=1),n=a.shape[1],axis=1).sum(0)/den
    offsets=np.arange(4,a.shape[1]-3)
    if len(offsets)<5: raise ValueError('Too few spatial mismatch references')
    return float(values[0]),float(np.quantile(values[offsets],.05)),float(np.quantile(values[offsets],.95)),len(offsets)

def window_mask(t,limits): return (t>=limits[0])&(t<=limits[1])

def stage_protocol(times,cond):
    t=np.asarray(times); main=t<float(cond['onset_ps']);before23=t[t<float(cond['t23_ps'])]
    if not main.any() or not len(before23): raise ValueError('Incomplete stage protocol')
    end=float(t[main][-1]);pre=float(before23[-1]);on=float(cond['onset_ps'])
    windows={'baseline':[20.,40.],'pre_acceleration':[pre-20,pre],'late_pre_onset':[end-20,end],
             'main':[float(t[0]),end]}
    diag=t[~main]
    if len(diag): windows['transition']=[float(diag[0]),float(diag[-1])]
    if cond['condition']=='MD_373K_150MPa':
        correlations={'early':[20.,150.],'middle':[220.,350.],'late':[352.,396.]}
    else:
        # Non-baseline conditions use their own physical stage boundaries; no 396ps copied.
        correlations={'early':[20.,min(150.,pre)],'middle':[max(20.,pre-130),pre],
                      'late':[float(t[t>=float(cond['t23_ps'])][0]),end]}
    return {'windows_ps':windows,'correlation_windows_ps':correlations,'main_mask':main,
            'main_end_ps':end,'pre_end_ps':pre,'onset_ps':on,'sample_interval_ps':float(np.diff(t)[0])}

def analyze_chain(d,cond,outdir,chain):
    """Full 999 sites; all primary and diagnostic pairs must stay in their regime."""
    from pathlib import Path
    outdir=Path(outdir);t=np.asarray(d['times_ps']);p=stage_protocol(t,cond);dt=p['sample_interval_ps']
    if not np.allclose(np.diff(t),dt) or not np.isclose(dt,2): raise ValueError('Expected 2ps saving interval')
    n=len(d['q_atom_ids']);base=window_mask(t,p['windows_ps']['baseline']);late=window_mask(t,p['windows_ps']['late_pre_onset'])
    if base.sum()!=11 or late.sum()!=11 or n!=999: raise ValueError('Incomplete chain/windows')
    act={k:signals(d,k) for k in [1,5]}
    site=[{'molecule_id':chain,'backbone_index_1based':int(j),'q_atom_id':int(q)} for j,q in zip(d['backbone_index_1based'],d['q_atom_ids'])]
    for kind in ANGLE_KINDS:
        z0=np.exp(1j*d[kind][base]).mean(0);z1=np.exp(1j*d[kind][late]).mean(0)
        fields={kind+'_baseline_resultant':abs(z0),kind+'_late_resultant':abs(z1),kind+'_baseline_late_C1':np.real(z1*np.conj(z0))}
        if z0.ndim==1: fields[kind+'_circular_mean_shift_deg']=np.rad2deg(np.angle(z1*np.conj(z0)))
        for k in [1,5]:
            valid=(t[:-k]>=20)&(t[k:]<p['onset_ps'])
            fields[kind+f'_mean_abs_delta_{int(k*dt)}ps_deg']=np.rad2deg(act[k][kind][valid]).mean(0)
        for key,v in fields.items():
            if v.ndim>1:v=v.mean(-1)
            for j in range(n):site[j][key]=float(v[j])
    local_base=d['carbonyl_local'][base].mean(0);lab_base=d['carbonyl_lab'][base].mean(0)
    fields={'carbonyl_local_baseline_late_C1':np.sum(local_base*d['carbonyl_local'][late].mean(0),axis=-1),
      'carbonyl_lab_baseline_late_C1':np.sum(lab_base*d['carbonyl_lab'][late].mean(0),axis=-1),
      'carbonyl_P2z_baseline':((3*d['carbonyl_lab'][base,:,2]**2-1)/2).mean(0),
      'carbonyl_P2z_late':((3*d['carbonyl_lab'][late,:,2]**2-1)/2).mean(0)}
    for key,v in fields.items():
        for j in range(n):site[j][key]=float(v[j])
    table(outdir/'site_summary.csv',site)
    frame=[]
    for i,ti in enumerate(t):
        r={'condition':cond['condition'],'molecule_id':chain,'time_ps':float(ti),'regime':'main' if p['main_mask'][i] else 'diagnostic','site_count':n,
           'carbonyl_P2z':float(((3*d['carbonyl_lab'][i,:,2]**2-1)/2).mean()),
           'carbonyl_local_baseline_C1':float((d['carbonyl_local'][i]*local_base).sum(-1).mean()),
           'carbonyl_lab_baseline_C1':float((d['carbonyl_lab'][i]*lab_base).sum(-1).mean())}
        for k in [1,5]:
            pair_ok=i>=k and bool(p['main_mask'][i])==bool(p['main_mask'][i-k])
            r[f'pair_valid_{int(k*dt)}ps']=pair_ok
            for kind in ALL_KINDS:r[f'{kind}_abs_delta_{int(k*dt)}ps_deg']=float(np.rad2deg(act[k][kind][i-k]).mean()) if pair_ok else None
        frame.append(r)
    table(outdir/'frame_metrics.csv',frame)
    activity=[];hist=[];orientation=[]
    for wn,limits in p['windows_ps'].items():
        w=window_mask(t,limits)
        for k in [1,5]:
            valid=(t[:-k]>=limits[0])&(t[k:]<=limits[1])
            for kind in ALL_KINDS:
                v=np.rad2deg(act[k][kind][valid])
                activity.append({'condition':cond['condition'],'molecule_id':chain,'window':wn,'group':kind,'interval_ps':int(k*dt),'site_count':n,'time_origin_count':int(valid.sum()),
                  'mean_abs_delta_deg':float(v.mean()) if v.size else None,'median_abs_delta_deg':float(np.median(v)) if v.size else None,'p90_abs_delta_deg':float(np.quantile(v,.9)) if v.size else None})
        for kind in ANGLE_KINDS:
            v=np.rad2deg(d[kind][w]).ravel();edges=np.linspace(-180,180,73);counts,_=np.histogram(v,edges)
            for left,right,count in zip(edges[:-1],edges[1:],counts):hist.append({'condition':cond['condition'],'molecule_id':chain,'window':wn,'group':kind,'left_deg':left,'right_deg':right,'count':int(count),'sample_count':len(v),'probability_density_per_deg':float(count/(len(v)*(right-left)))})
        orientation.append({'condition':cond['condition'],'molecule_id':chain,'window':wn,'frame_count':int(w.sum()),'site_count':n,
          'carbonyl_P2z':float(((3*d['carbonyl_lab'][w,:,2]**2-1)/2).mean()),
          'carbonyl_local_baseline_C1':float((d['carbonyl_local'][w]*local_base).sum(-1).mean()),
          'carbonyl_lab_baseline_C1':float((d['carbonyl_lab'][w]*lab_base).sum(-1).mean())})
    table(outdir/'window_activity.csv',activity);table(outdir/'angular_distributions.csv',hist);table(outdir/'orientation.csv',orientation)
    correlations=[]
    cw={**p['correlation_windows_ps']}
    if 'transition' in p['windows_ps']:cw['transition']=p['windows_ps']['transition']
    for wn,limits in cw.items():
        indices=np.flatnonzero(window_mask(t,limits))
        if not len(indices):continue
        for k in range(11):
            pairs=indices[indices+k<=indices[-1]]
            if not len(pairs):continue
            for kind,h in [('ester_root',1),('ester_plane',1),('alpha_methyl',1),('alpha_methyl',3),('ester_methyl',1),('ester_methyl',3)]:
                value=np.cos(h*cdiff(d[kind][pairs+k],d[kind][pairs])).mean()
                correlations.append({'condition':cond['condition'],'molecule_id':chain,'window':wn,'observable':kind+f'_C{h}','lag_ps':int(k*dt),'correlation':float(value),'time_origins':len(pairs),'site_count':n})
            for kind in ['carbonyl_lab','carbonyl_local','backbone_tangent_lab']:
                dot=(d[kind][pairs+k]*d[kind][pairs]).sum(-1);value=((3*dot**2-1)/2).mean()
                correlations.append({'condition':cond['condition'],'molecule_id':chain,'window':wn,'observable':kind+'_C2','lag_ps':int(k*dt),'correlation':float(value),'time_origins':len(pairs),'site_count':n})
    table(outdir/'finite_window_correlations.csv',correlations)
    coupling=[];sensitivity=[]
    for k in [1,5]:
        valid=(t[:-k]>=20)&(t[k:]<p['onset_ps'])
        for kind in KINDS:
            x=act[k][kind][valid]
            for bk in ['backbone_torsion','backbone_angle']:
                y=act[k][bk][valid]
                for lag in range(-20,21,2):
                    a,b=lag_pair(x,y,lag//2);value,q05,q95,ns=shifted_reference(a,b)
                    coupling.append({'condition':cond['condition'],'molecule_id':chain,'side_group':kind,'backbone_metric':bk,'lag_ps':lag,'interval_ps':int(k*dt),'start_ps':20,'end_ps':p['main_end_ps'],
                      'overlapping_intervals':abs(lag)<k*dt,'correlation_residual':value,'spatial_mismatch_q05':q05,'spatial_mismatch_q95':q95,'spatial_offsets':ns,'paired_time_origins':len(a),'site_count':n})
                for end in [p['pre_end_ps'],p['main_end_ps']]:
                    v=(t[:-k]>=20)&(t[k:]<=end);a=act[k][kind][v];b=act[k][bk][v]
                    value,q05,q95,ns=shifted_reference(a,b)
                    sensitivity.append({'condition':cond['condition'],'molecule_id':chain,'side_group':kind,'backbone_metric':bk,'interval_ps':int(k*dt),'start_ps':20,'end_ps':end,'lag_ps':0,
                       'correlation_residual':value,'spatial_mismatch_q05':q05,'spatial_mismatch_q95':q95,'paired_time_origins':len(a),'site_count':n})
    table(outdir/'side_backbone_lag_coupling.csv',coupling);table(outdir/'coupling_sensitivity.csv',sensitivity)
    summary={'condition':cond['condition'],'molecule_id':chain,'sites':n,'frames':len(t),'main_frames':int(p['main_mask'].sum()),'diagnostic_frames':int((~p['main_mask']).sum()),
      'main_end_ps':p['main_end_ps'],'local_memory':float(fields['carbonyl_local_baseline_late_C1'].mean()),'lab_memory':float(fields['carbonyl_lab_baseline_late_C1'].mean())}
    jsave(outdir/'summary.json',summary)
    return summary
