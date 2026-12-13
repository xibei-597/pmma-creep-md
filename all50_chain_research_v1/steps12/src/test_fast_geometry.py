"""Independent reference checks for optimized full-chain Shapley replay."""
import unittest
from common import np
from kernels import reconstruct, internal_shapley
from fast_geometry import chords, shapley

class CompiledGeometryTests(unittest.TestCase):
    def test_full_chain_endpoint_against_original_reconstruction(self):
        rng=np.random.default_rng(4316)
        length=rng.uniform(1.4,1.8,(4,1999));angle=rng.uniform(1.6,2.3,(4,1998));phi=rng.uniform(-np.pi,np.pi,(4,1997))
        x=reconstruct(length,angle,phi)
        np.testing.assert_allclose(chords(length,angle,phi),np.linalg.norm(x[:,-1]-x[:,0],axis=-1),atol=1e-7,rtol=0)

    def test_three_factor_pairing_against_original_shapley(self):
        rng=np.random.default_rng(130027)
        l=rng.uniform(1.4,1.8,(6,99));a=rng.uniform(1.6,2.3,(6,98));p=rng.uniform(-np.pi,np.pi,(6,97));x=reconstruct(l,a,p)
        ib=np.array([0,1,2,0,1,2]);it=np.array([3,4,5,5,3,4])
        actual,delta=shapley(l,a,p,ib,it);expected,refdelta=internal_shapley(x[ib],x[it])
        np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=0)
        np.testing.assert_allclose(delta,refdelta,atol=1e-8,rtol=0)

    def test_single_factor_zero_contributions(self):
        rng=np.random.default_rng(50)
        base=[rng.uniform(1.4,1.8,(1,99)),rng.uniform(1.6,2.3,(1,98)),rng.uniform(-np.pi,np.pi,(1,97))]
        for changed in range(3):
            pair=[np.concatenate([q,q*(1.02 if j==changed else 1)],axis=0) for j,q in enumerate(base)]
            actual,delta=shapley(*pair,np.array([0]),np.array([1]))
            np.testing.assert_allclose(actual[:,[j for j in range(3) if j!=changed]],0,atol=1e-10,rtol=0)
            np.testing.assert_allclose(actual.sum(-1),delta,atol=1e-10,rtol=0)

if __name__=='__main__':unittest.main(verbosity=2)
