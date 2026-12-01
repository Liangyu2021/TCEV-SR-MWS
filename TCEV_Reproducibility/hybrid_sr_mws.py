# -*- coding: utf-8 -*-
"""Hybrid SR-MWS: quadratic CDF loss plus constrained standardized likelihood."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'simulation_three_weight_comparison'/'fit_core'))
sys.path.insert(0,str(ROOT/'tcev_mle_validated'))
from simulation_three_weight_comparison.fit_core.cdf_ls import segment_initial, residual_jacobian, weights_for
from tcev_mle_validated.distribution import from_location_scale, nll


def fit_hybrid_sr_mws(x, lam, weighting='quadratic', scale_floor=.01, maxiter=1000, maxfun=None):
    x = np.sort(np.asarray(x, float)); center=x.mean(); scale=x.std(ddof=1)
    if len(x)<10 or scale<=0 or not 0 <= lam <= 1: raise ValueError('invalid data or lambda')
    y=(x-center)/scale; p=np.arange(1,len(x)+1)/(len(x)+1); w=weights_for(p,weighting)
    q0, _, _ = segment_initial(y)
    lo=np.array([y.min()-20,np.log(scale_floor),y.min()-20,np.log(scale_floor)])
    hi=np.array([y.max()+20,np.log(100.),y.max()+20,np.log(100.)])
    q0=np.clip(q0,lo+1e-9,hi-1e-9)
    def parts(q):
        residual,_=residual_jacobian(q,y,p,w); d=float(residual@residual)
        par=from_location_scale(q[0],np.exp(q[1]),q[2],np.exp(q[3]))
        ell=float(nll(y,par)/len(y))
        return d,ell
    d0,l0=parts(q0)
    def objective(q):
        d,l=parts(q)
        return (1-lam)*d/max(d0,1e-14)+lam*(l-l0)/(abs(l0)+1e-12)
    options={'maxiter':maxiter,'ftol':1e-12,'gtol':1e-8}
    if maxfun is not None:
        if maxfun < 1:
            raise ValueError('maxfun must be positive when supplied')
        options['maxfun']=int(maxfun)
    res=minimize(objective,q0,method='L-BFGS-B',bounds=list(zip(lo,hi)),options=options)
    q=res.x; params=from_location_scale(center+scale*q[0],scale*np.exp(q[1]),center+scale*q[2],scale*np.exp(q[3]))
    return params, bool(res.success), int(res.nfev), float(objective(q))

def select_lambda_tail_cv(x, weighting='linear', candidates=(0.,.1,.25,.5,.75,1.), folds=5):
    """Choose lambda without return-level truth, using held-out upper-tail log score."""
    x=np.sort(np.asarray(x,float)); blocks=np.array_split(np.arange(len(x)),folds); scores=[]
    for lam in candidates:
        value=0.; ok=True
        for hold in blocks:
            train=np.delete(x,hold)
            try:
                p,success,_,_=fit_hybrid_sr_mws(train,lam,weighting=weighting)
                if not success: raise RuntimeError()
                # Proper log score, restricted to validation observations above
                # the training 80th percentile; lower values are better.
                u=np.quantile(train,.8); tail=x[hold][x[hold]>=u]
                if len(tail): value+=nll(tail,p)/len(tail)
            except Exception: ok=False; value=np.inf; break
        scores.append(value if ok else np.inf)
    lam=float(candidates[int(np.argmin(scores))])
    return lam, np.asarray(scores,float)
