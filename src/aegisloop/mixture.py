"""Reference scores and moments for two Gaussian experts with constant weights."""

import numpy as np
from scipy.special import erf, ndtr, ndtri, logsumexp


def absolute_normal(a, v):
    """E|N(a,v)| with the continuous point-mass limit."""
    if np.any(np.asarray(v)<0):
        raise ValueError("Negative variance")
    sd = np.sqrt(v)
    z = np.divide(a,sd,out=np.zeros_like(a,dtype=float),where=sd>0)
    return np.where(sd==0,np.abs(a),sd*np.sqrt(2/np.pi)*np.exp(-.5*z*z)+a*erf(z/np.sqrt(2)))


class GaussianPair:
    """Rows are forecasts, columns are Ridge and MLP (or any ordered pair)."""

    def __init__(self, means, scales, weights):
        self.m,self.s,self.w = (np.asarray(v,dtype=np.float64) for v in (means,scales,weights))
        if (self.m.ndim!=2 or self.m.shape[1]!=2 or not len(self.m) or self.m.shape!=self.s.shape
                or self.w.shape!=(2,) or np.any(self.w<0) or abs(self.w.sum()-1)>1e-14
                or not all(np.isfinite(v).all() for v in (self.m,self.s,self.w)) or np.any(self.s<=0)):
            raise ValueError("Expected aligned Gaussian pairs and two probability weights")

    def moments(self):
        mean = (self.m*self.w).sum(axis=1)
        return mean, (self.w*(self.s**2+(self.m-mean[:,None])**2)).sum(axis=1)

    def scores(self,y):
        y = np.asarray(y,dtype=float)
        if y.shape!=(len(self.m),) or not np.isfinite(y).all():
            raise ValueError("Invalid target vector")
        e = y[:,None]-self.m
        with np.errstate(divide="ignore"):
            logpdf = np.log(self.w)-np.log(self.s)-.5*np.log(2*np.pi)-.5*(e/self.s)**2
        nll = -logsumexp(logpdf,axis=1)
        cross = absolute_normal(self.m[:,0]-self.m[:,1],(self.s**2).sum(axis=1))
        crps = ((self.w*absolute_normal(e,self.s**2)).sum(axis=1)
                -(self.s*self.w**2).sum(axis=1)/np.sqrt(np.pi)-self.w.prod()*cross)
        return nll,crps

    def quantile(self,p):
        if not 0<p<1:
            raise ValueError("Expected interior probability")
        bounds = self.m+self.s*ndtri(p)
        lo,hi = bounds.min(axis=1),bounds.max(axis=1)
        for _ in range(56):
            mid = (lo+hi)*.5
            below = (ndtr((mid[:,None]-self.m)/self.s)*self.w).sum(axis=1)<p
            lo,hi = np.where(below,mid,lo),np.where(below,hi,mid)
        return (lo+hi)*.5
