import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from aegisloop.complementarity import PARTS, align, fit_weight
from aegisloop.complementarity_results import correlation, oracle, regimes, rolling
from aegisloop.gaussian import gaussian_scores
from aegisloop.mixture import GaussianPair, absolute_normal


@pytest.mark.parametrize("w",[[1.,0.],[0.,1.],[.4,.6]])
def test_gaussian_reduction(w):
    means = np.array([[1.,1.],[2.,2.]])
    scales = np.array([[.4,.4],[3.,3.]])
    pair = GaussianPair(means,scales,w)
    y = np.array([-1.,.5])
    np.testing.assert_allclose(pair.scores(y),gaussian_scores(y,means[:,0],scales[:,0]))
    if min(w)==0:
        means[:,np.argmin(w)] += 8
        np.testing.assert_allclose(pair.scores(y),gaussian_scores(y,means[:,np.argmax(w)],scales[:,np.argmax(w)]))
    assert absolute_normal(-3.,0.)==3.


def test_independent_crps_quantile_and_moments():
    w = np.array([.3,.7])
    mu,sd = np.array([-2.,3.]),np.array([1.5,.75])
    y = .5
    pair = GaussianPair(mu[None,:],sd[None,:],w)
    def cdf(x):
        return (w*ndtr((x-mu)/sd)).sum()
    ref = quad(lambda x:cdf(x)**2,-np.inf,y)[0]+quad(lambda x:(1-cdf(x))**2,y,np.inf)[0]
    nll,crps = pair.scores([y])
    assert crps[0]==pytest.approx(ref,abs=1e-10)
    for p in (.05,.25,.75,.95):
        assert cdf(pair.quantile(p)[0])==pytest.approx(p,abs=1e-13)
    np.testing.assert_allclose(pair.moments(), [[1.5],[(w*(sd**2+mu**2)).sum()-1.5**2]])
    flipped = GaussianPair(mu[None,::-1],sd[None,::-1],w[::-1])
    np.testing.assert_allclose(flipped.scores([y]),(nll,crps))


@pytest.mark.parametrize("w",[[1,1],[-.01,1.01],[np.nan,0]])
def test_invalid_weights(w):
    with pytest.raises(ValueError):
        GaussianPair([[1,2]],[[1,2]],w)


def test_nll_survives_underflow_of_component_densities():
    pair = GaussianPair([[0,100]],[[1,1]],[.5,.5])
    assert pair.scores([2000])[0][0]==pytest.approx(.5*1900**2+.5*np.log(2*np.pi)+np.log(2))


def test_weight_and_oracle_conventions():
    y = np.zeros(2)
    m,s = np.zeros((2,2)),np.ones((2,2))
    weight,curve = fit_weight(PARTS[1],y,m,s)
    assert weight==.5 and len(curve)==101
    with pytest.raises(ValueError):
        fit_weight(PARTS[2],y,m,s)
    assert correlation([1,1],[2,3]) is None
    r = oracle(np.array([2.,0.,1.]),np.array([1.,3.,1.]))
    assert (r["label"],r["ties"],r["ridge"],r["mlp"])==("ex_post_minimum_individual_crps",1,1,1)
    assert r["crps_z"]==pytest.approx(2/3)


def test_causal_masks_and_elapsed_time_rolling():
    t = np.datetime64("2013-01-01T00")+np.array([0,1,168],dtype="timedelta64[h]")
    origin = t-np.timedelta64(1,"h")
    align(t,origin,t.copy())
    with pytest.raises(ValueError):
        align(t,origin,t[::-1])
    with pytest.raises(ValueError):
        align(t,t,t)
    v,n = rolling(t,np.array([12.,2.,4.]))
    np.testing.assert_array_equal(n,[1,2,2])
    np.testing.assert_allclose(v,[12.,7.,3.])
    h = np.arange(21).reshape(3,7)
    a = regimes(h,np.zeros(3,bool),[1,4,2])
    h[-1] = -100
    b = regimes(h,np.zeros(3,bool),[1,4,2])
    for k in a:
        np.testing.assert_array_equal(a[k][:2],b[k][:2])
    assert not a["variability_high"][0]
