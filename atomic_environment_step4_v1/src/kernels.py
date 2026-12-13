"""Neighbor-identity-preserving local deformation and periodic local void geometry."""
import numpy as np
from numba import njit

@njit(cache=True)
def fit_nonaffine(ref_frac,cur_frac,ref_L,centers,offsets,neighbors,cutoff):
    n=len(centers);out=np.full((n,5),np.nan)
    for a in range(n):
        i=centers[a];dui=cur_frac[i]-ref_frac[i];dui-=np.rint(dui)
        xx=np.zeros((3,3));xy=np.zeros((3,3));count=0
        for k in range(offsets[a],offsets[a+1]):
            j=neighbors[k];v=ref_frac[j]-ref_frac[i];v-=np.rint(v);x=v*ref_L
            if np.dot(x,x)>cutoff*cutoff+1e-10:continue
            du=cur_frac[j]-ref_frac[j];du-=np.rint(du)
            y=(v+du-dui)*ref_L
            xx+=np.outer(x,x);xy+=np.outer(x,y);count+=1
        out[a,2]=count
        if count<4:continue
        e=np.linalg.eigvalsh(xx)
        if e[0]<=0 or e[-1]/e[0]>1e6:continue
        A=np.linalg.solve(xx,xy);rss=0.
        for k in range(offsets[a],offsets[a+1]):
            j=neighbors[k];v=ref_frac[j]-ref_frac[i];v-=np.rint(v);x=v*ref_L
            if np.dot(x,x)>cutoff*cutoff+1e-10:continue
            du=cur_frac[j]-ref_frac[j];du-=np.rint(du)
            y=(v+du-dui)*ref_L;err=y-x@A;rss+=np.dot(err,err)
        out[a,0]=rss;out[a,1]=rss/count;out[a,3]=e[-1]/e[0];out[a,4]=np.linalg.det(A)
    return out

@njit(cache=True)
def local_void_fraction(labels,spacing,centers,radius):
    n=len(centers);out=np.empty(n);nx,ny,nz=labels.shape
    m=int(np.ceil(radius/np.min(spacing)))+1
    for a in range(n):
        pos=centers[a];idx=np.floor(pos/spacing).astype(np.int64);nv=0;nt=0
        for i in range(idx[0]-m,idx[0]+m+1):
            dx=(i+.5)*spacing[0]-pos[0]
            for j in range(idx[1]-m,idx[1]+m+1):
                dy=(j+.5)*spacing[1]-pos[1]
                if dx*dx+dy*dy>radius*radius:continue
                for k in range(idx[2]-m,idx[2]+m+1):
                    dz=(k+.5)*spacing[2]-pos[2]
                    if dx*dx+dy*dy+dz*dz<=radius*radius:
                        nt+=1;nv+=int(labels[i%nx,j%ny,k%nz]>0)
        out[a]=nv/nt if nt>0 else np.nan
    return out
