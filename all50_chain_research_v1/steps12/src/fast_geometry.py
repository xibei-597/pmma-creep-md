"""Compiled canonical-chain endpoint replay; mathematical definition unchanged."""
from common import np
from numba import njit

@njit(cache=True)
def chords(lengths,angles,phi):
    out=np.empty(lengths.shape[0])
    for f in range(lengths.shape[0]):
        a=np.zeros(3);b=np.array([lengths[f,0],0.,0.])
        c=np.array([lengths[f,0]-lengths[f,1]*np.cos(angles[f,0]),lengths[f,1]*np.sin(angles[f,0]),0.])
        for i in range(3,lengths.shape[1]+1):
            e=c-b;e=e/np.sqrt((e*e).sum())
            v=a-b;v=v-(v*e).sum()*e;v=v/np.sqrt((v*v).sum())
            theta=angles[f,i-2];torsion=phi[f,i-3]
            cross=np.array([e[1]*v[2]-e[2]*v[1],e[2]*v[0]-e[0]*v[2],e[0]*v[1]-e[1]*v[0]])
            direction=-np.cos(theta)*e+np.sin(theta)*(np.cos(torsion)*v+np.sin(torsion)*cross)
            new=c+lengths[f,i-1]*direction;a=b;b=c;c=new
        out[f]=np.sqrt((c*c).sum())
    return out

def shapley(lengths,angles,phi,ib,it):
    before=[v[ib] for v in (lengths,angles,phi)];after=[v[it] for v in (lengths,angles,phi)]
    value=np.stack([chords(*[after[j] if mask&(1<<j) else before[j] for j in range(3)]) for mask in range(8)],axis=-1)
    contrib=np.zeros((len(ib),3))
    for j in range(3):
        for mask in range(8):
            if mask&(1<<j):continue
            weight=1/6 if mask.bit_count()==1 else 1/3
            contrib[:,j]+=weight*(value[:,mask|(1<<j)]-value[:,mask])
    return contrib,value[:,-1]-value[:,0]
