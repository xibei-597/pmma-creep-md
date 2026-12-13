"""Descriptive matched-window operations; correlated chains are not replicates."""
import numpy as np


def finite_mean(a,axis=None):
    a=np.asarray(a,dtype=np.float64);ok=np.isfinite(a)
    sums=np.where(ok,a,0).sum(axis=axis);n=ok.sum(axis=axis)
    return np.divide(sums,n,out=np.full(np.shape(sums),np.nan),where=n>0)


def ratio(num,den):
    num,den=np.asarray(num,dtype=float),np.asarray(den,dtype=float)
    return np.divide(num,den,out=np.full(np.broadcast_shapes(num.shape,den.shape),np.nan),where=den>0)


def pooled_retention(retained,reference):
    r,d=np.asarray(retained),np.asarray(reference)
    good=(d>0)&(r>=0)&np.isfinite(r)&np.isfinite(d)
    if np.any(r[good]>d[good]):raise ValueError('Retained count exceeds reference')
    numerator=float(r[good].sum(dtype=np.float64));denominator=float(d[good].sum(dtype=np.float64))
    return {'value':float(numerator/denominator) if denominator else np.nan,
            'numerator':numerator,'denominator':denominator,'valid_site_intervals':int(good.sum())}


def pooled_cooperation(sums):
    a=np.asarray(sums,dtype=float).reshape(-1,3);ok=np.isfinite(a).all(axis=1)
    v=a[ok].sum(axis=0)
    den=np.sqrt(v[1]*v[2]) if v[1]>=0 and v[2]>=0 else np.nan
    return float(v[0]/den) if den>1e-20 else np.nan


def paired_interval_indices(times,indices,dt,minimum_reference):
    t=np.asarray(times);ii=np.asarray(indices,dtype=int);k=int(dt//2)
    good=(ii>=k)&(t[ii]-dt>=minimum_reference)
    jj=ii[good]
    if len(jj) and not np.all(t[jj]-t[jj-k]==dt):raise ValueError('Interval does not match real saved times')
    return jj


def residual(x,return_info=False):
    """Verified additive least-squares projection on the common observed cells."""
    a=np.asarray(x,dtype=float)
    if a.ndim!=2:raise ValueError('Residual projection requires a time-by-site matrix')
    mask=np.isfinite(a);out=np.full(a.shape,np.nan);n=int(mask.sum())
    info={'converged':True,'degrees_of_freedom':0,'observed_cells':n,'status':'no_observations','max_observed_effect_mean':0.}
    if n:
        values=a[mask]
        if mask.all():
            out=a-a.mean(0,keepdims=True)-a.mean(1,keepdims=True)+a.mean()
            info['degrees_of_freedom']=(a.shape[0]-1)*(a.shape[1]-1)
        else:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            from scipy.sparse.linalg import lsmr
            rr,cc=np.nonzero(mask);ur,ir=np.unique(rr,return_inverse=True);uc,ic=np.unique(cc,return_inverse=True)
            nr,nc=len(ur),len(uc);edges=np.r_[ir,ic+nr];ends=np.r_[ic+nr,ir]
            graph=coo_matrix((np.ones(2*n),(edges,ends)),shape=(nr+nc,nr+nc)).tocsr()
            components=connected_components(graph,directed=False,return_labels=False)
            dof=n-(nr+nc-components);info['degrees_of_freedom']=int(dof)
            if dof<=0:
                out[mask]=0.
            else:
                columns=np.r_[ir,ic+nr]
                scale_columns=np.sqrt(np.bincount(columns,minlength=nr+nc))
                # Unit-norm columns preserve the fitted subspace while making
                # rare-site and frequent-time effects equally well resolved.
                design=coo_matrix((1/scale_columns[columns],(np.r_[np.arange(n),np.arange(n)],columns)),shape=(n,nr+nc)).tocsr()
                fit=lsmr(design,values,atol=1e-15,btol=1e-15,conlim=1e12,maxiter=max(1000,4*(nr+nc)))
                out[mask]=values-design@fit[0]
                if fit[1] not in (0,1,2,4,5):raise ArithmeticError(f'Additive projection did not converge: LSMR stop={fit[1]}')
        means=np.r_[finite_mean(out,0),finite_mean(out,1)];means=means[np.isfinite(means)]
        error=float(abs(means).max()) if len(means) else 0.
        scale=max(1.,float(np.sqrt(np.mean(values**2))))
        info['max_observed_effect_mean']=error
        if error>1e-10*scale:raise ArithmeticError('Additive projection retains nonzero observed row/column means')
        norm=float(np.linalg.norm(out[mask]));zero=norm<=1e-10*max(1.,float(np.linalg.norm(values)))
        if zero:out[mask]=0.
        info['status']='no_residual_degrees_of_freedom' if info['degrees_of_freedom']<=0 else ('zero_residual_variance' if zero else 'ok')
    return (out,info) if return_info else out


def correlation(a,b):
    a,b=np.asarray(a).ravel(),np.asarray(b).ravel();ok=np.isfinite(a)&np.isfinite(b)
    if ok.sum()<8:return np.nan
    x,y=a[ok],b[ok];x=x-x.mean();y=y-y.mean();den=np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.dot(x,y)/den) if den>1e-20 else np.nan


def spatial_mismatch(a,b,offsets):
    """Pairwise-finite Pearson for each cyclic shift, via exact FFT sums.

    Each shift has its own common observed cells and therefore its own count,
    mean and variance. Ill-conditioned subtraction falls back to the literal
    calculation; missing observations are never replaced by observed zeros.
    """
    a,b=np.asarray(a,float),np.asarray(b,float);offsets=np.asarray(offsets,dtype=int)
    if a.ndim!=2 or a.shape!=b.shape:raise ValueError('Mismatch input shape differs')
    result=np.full(len(offsets),np.nan)
    if not len(offsets) or not a.size:return result
    ma,mb=np.isfinite(a),np.isfinite(b)
    if not ma.any() or not mb.any():return result
    # Global centering is Pearson-invariant and avoids large offsets causing
    # cancellation in per-shift second central moments.
    x=np.where(ma,a-a[ma].mean(),0.);y=np.where(mb,b-b[mb].mean(),0.)
    if not np.any(x) or not np.any(y):return result
    fx,fy=np.fft.rfft(x,axis=1),np.fft.rfft(y,axis=1)
    fm=np.fft.rfft(ma.astype(float),axis=1)
    fn=fm if np.array_equal(ma,mb) else np.fft.rfft(mb.astype(float),axis=1)
    fxx,fyy=np.fft.rfft(x*x,axis=1),np.fft.rfft(y*y,axis=1)
    ns=a.shape[1];ix=(-offsets)%ns
    def cross(u,v):
        products=np.conj(u)*v
        # Explicit pairwise reduction controls accumulation with long series.
        while len(products)>1:
            half=len(products)//2
            reduced=products[:2*half:2]+products[1:2*half:2]
            if len(products)%2:reduced=np.concatenate((reduced,products[-1:]),axis=0)
            products=reduced
        return np.fft.irfft(products[0],n=ns)[ix]
    n=np.rint(cross(fm,fn));sx,sy=cross(fx,fn),cross(fm,fy)
    sxx,syy,sxy=cross(fxx,fn),cross(fm,fyy),cross(fx,fy)
    good=n>=8
    vx=sxx-np.divide(sx*sx,n,out=np.zeros_like(n),where=n>0)
    vy=syy-np.divide(sy*sy,n,out=np.zeros_like(n),where=n>0)
    # FFT roundoff is set by global energy, even when a particular shifted
    # overlap has zero energy. A purely local relative check misses that case.
    # Propagate conservative global energy scales through covariance/variance
    # subtraction; use literal Pearson for every ill-conditioned overlap.
    factor=128*np.finfo(float).eps*(3+np.ceil(np.log2(max(2,ns)))+np.ceil(np.log2(max(2,len(a)))))
    ex,ey=float(np.sum(x*x)),float(np.sum(y*y));nx,ny=int(ma.sum()),int(mb.sum())
    esx=factor*np.sqrt(ex*ny);esy=factor*np.sqrt(ey*nx)
    esxx=factor*np.sqrt(float(np.sum(x**4))*ny);esyy=factor*np.sqrt(float(np.sum(y**4))*nx)
    esxy=factor*np.sqrt(ex*ey)
    invn=np.divide(1.,n,out=np.zeros_like(n),where=n>0)
    evx=esxx+(2*abs(sx)*esx+esx*esx)*invn
    evy=esyy+(2*abs(sy)*esy+esy*esy)*invn
    ecov=esxy+(abs(sx)*esy+abs(sy)*esx+esx*esy)*invn
    den=np.sqrt(np.maximum(vx,0)*np.maximum(vy,0))
    covariance=sxy-sx*sy*invn
    error=np.full(len(n),np.inf);candidate=good & (vx>8*evx) & (vy>8*evy) & (den>1e-20)
    error[candidate]=ecov[candidate]/den[candidate]+abs(covariance[candidate]/den[candidate])*(evx[candidate]/vx[candidate]+evy[candidate]/vy[candidate])
    unstable=good & (~candidate | (error>2e-11))
    stable=good & ~unstable & (den>1e-20)
    result[stable]=covariance[stable]/den[stable]
    # The literal threshold and cancellation handling must match correlation.
    fallback=np.flatnonzero(unstable | (good & (den<=1e-20)))
    for k in fallback:result[k]=correlation(a,np.roll(b,int(offsets[k]),axis=1))
    return result


def association(a,b):
    if np.shape(a)!=np.shape(b):raise ValueError('Association shape mismatch')
    good=np.isfinite(a)&np.isfinite(b)
    x,xi=residual(np.where(good,a,np.nan),True);y,yi=residual(np.where(good,b,np.nan),True)
    value=correlation(x,y);offsets=np.arange(4,x.shape[1]-3)
    null=np.full(len(offsets),np.nan)
    if np.isfinite(x).all() and np.isfinite(y).all():
        den=np.linalg.norm(x)*np.linalg.norm(y)
        if den>1e-20:
            v=np.fft.irfft(np.conj(np.fft.rfft(x,axis=1))*np.fft.rfft(y,axis=1),n=x.shape[1],axis=1).sum(0)/den
            null=v[offsets]
    else:null=spatial_mismatch(x,y,offsets)
    null=null[np.isfinite(null)]
    return {'correlation_residual':value,'spatial_mismatch_q05':float(np.quantile(null,.05)) if len(null) else np.nan,
            'spatial_mismatch_q95':float(np.quantile(null,.95)) if len(null) else np.nan,
            'valid_site_time_pairs':int(good.sum()),'spatial_offsets':len(null),
            'paired_time_origins':len(x),'site_count':x.shape[1],
            'residual_degrees_of_freedom':xi['degrees_of_freedom'],'residual_converged':xi['converged'] and yi['converged'],
            'left_residual_status':xi['status'],'right_residual_status':yi['status'],
            'max_observed_effect_mean':max(xi['max_observed_effect_mean'],yi['max_observed_effect_mean'])}


def verify():
    # Equal weighting of site ratios would incorrectly give .5; counts give .01.
    a=pooled_retention(np.array([1,0,-1]),np.array([1,99,-1]))
    assert a['value']==.01 and a['denominator']==100 and a['valid_site_intervals']==2
    assert np.isnan(pooled_retention([0],[0])['value'])
    assert np.isnan(pooled_cooperation(np.zeros((4,3))))
    assert abs(pooled_cooperation([[1,1,1],[9,9,9]])-1)<1e-12
    t=np.arange(31)*2
    ii=np.flatnonzero((t>=20)&(t<=40))
    assert np.array_equal(t[paired_interval_indices(t,ii,10,20)],np.arange(30,41,2))
    assert np.array_equal(t[paired_interval_indices(t,ii,2,20)],np.arange(22,41,2))
    rng=np.random.default_rng(29405);x=rng.normal(size=(30,51));y=rng.normal(size=(30,51))
    x+=np.arange(30)[:,None]+np.arange(51)[None,:]
    xc,yc=residual(x),residual(y)
    assert np.max(abs(xc.mean(0)))<1e-12 and np.max(abs(xc.mean(1)))<1e-12
    direct=[correlation(xc,np.roll(yc,int(s),axis=1)) for s in range(4,48)]
    result=association(x,y)
    assert abs(result['spatial_mismatch_q05']-np.quantile(direct,.05))<1e-12
    assert abs(result['spatial_mismatch_q95']-np.quantile(direct,.95))<1e-12
    # Nonrectangular missing cells retain zero observed row/column residual means.
    x[0,:3]=np.nan;x[3:7,5]=np.nan
    r=residual(x)
    assert np.nanmax(abs(finite_mean(r,0)))<1e-10 and np.nanmax(abs(finite_mean(r,1)))<1e-10
    sparse=np.full((20,20),np.nan);mask=np.eye(20,dtype=bool)|np.eye(20,k=1,dtype=bool);rr,cc=np.nonzero(mask)
    sparse[mask]=rr+2*cc
    r,info=residual(sparse,True)
    assert info['degrees_of_freedom']==0 and np.linalg.norm(r[mask])==0 and np.isnan(association(sparse,sparse)['correlation_residual'])
    disconnected=np.full((12,12),np.nan)
    for lo in (0,6):disconnected[lo:lo+6,lo:lo+6]=rng.normal(size=(6,6))+np.arange(6)[:,None]
    r,info=residual(disconnected,True)
    assert info['degrees_of_freedom']==50 and info['max_observed_effect_mean']<1e-10
    return {'passed':True,'checks':['pooled_contact_denominators','zero_denominator_not_zero_retention',
        'cooperation_sum_before_ratio','true_2_10ps_window_endpoints','two_way_residual',
        'FFT_mismatch_against_direct_shifts','missing_cell_additive_projection','sparse_saturated_additive_model_has_no_correlation',
        'disconnected_observation_graph_rank_and_projection'],
        'inferential_p_values':False,'independent_chain_replicates':False}
