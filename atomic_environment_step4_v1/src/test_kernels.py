"""Physical invariance and analytical tests, independent of the production data."""
from common import *
from kernels import fit_nonaffine,local_void_fraction

def main():
    rng=np.random.default_rng(47)
    X=rng.normal(size=(24,3));X/=np.linalg.norm(X,axis=1)[:,None];X*=rng.uniform(.8,2.5,(24,1))
    pos=np.vstack([np.zeros(3),X]);L=np.array([40.,40.,40.]);ref=(pos+20)/L
    centers=np.array([0]);off=np.array([0,24]);nbr=np.arange(1,25)
    angle=.8;R=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
    checks=[]
    for name,A in [('identity',np.eye(3)),('rotation',R),('shear',np.array([[1,.2,0],[0,1,.1],[0,0,1]]))]:
        cur=((pos@A+np.array([.5,-.7,.2])+20)/L)%1
        fit=fit_nonaffine(ref,cur,L,centers,off,nbr,5.)[0]
        assert fit[0]<1e-20;checks.append({'test':name,'rss_A2':fit[0],'passed':True})
    cur=ref.copy();cur[7,0]+=.2/40
    fit=fit_nonaffine(ref,cur,L,centers,off,nbr,5.)[0]
    Y=(cur[1:]-cur[0])*L
    A=np.linalg.lstsq(X,Y,rcond=None)[0];expected=np.sum((Y-X@A)**2)
    assert abs(fit[0]-expected)<1e-12 and fit[0]>0 and abs(fit[1]*24-fit[0])<1e-12
    checks.append({'test':'independent_least_squares_nonaffine','rss_A2':fit[0],'passed':True})
    wrapped_ref=(ref+.499)%1;wrapped_cur=(cur+.499)%1
    fit2=fit_nonaffine(wrapped_ref,wrapped_cur,L,centers,off,nbr,5.)[0]
    assert abs(fit2[0]-fit[0])<1e-12
    checks.append({'test':'periodic_crossing_invariance','rss_A2':fit2[0],'passed':True})
    deg=np.zeros((25,3));deg[:,0]=np.arange(25)*.1/40
    f=fit_nonaffine(deg,deg,L,centers,off,nbr,5.)[0];assert np.isnan(f[0])
    grid=np.zeros((16,16,16),np.int32);grid[:2]=1
    points=np.array([[.5,8.,8.],[16.5,8.,8.]])
    phi=local_void_fraction(grid,np.ones(3),points,3.);assert phi[0]==phi[1] and 0<phi[0]<1
    checks.extend([{'test':'degenerate_geometry_rejected','passed':True},{'test':'periodic_void_sphere','passed':True}])
    jsave('qa/kernel_tests.json',checks);print('7 analytical and physical invariance checks passed.')

if __name__=='__main__':main()
