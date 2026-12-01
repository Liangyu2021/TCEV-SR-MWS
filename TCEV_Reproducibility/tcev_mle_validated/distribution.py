# -*- coding: utf-8 -*-
"""Shared TCEV distribution kernels from ../tcev_lmom_validated/lmoments.py.
Parameter order: alpha1,beta1,alpha2,beta2; same full-real-line product CDF.
See LICENSE.upstream for retained reference-code attribution.
"""
import numpy as np
from scipy.optimize import brentq

def from_location_scale(e1, t1, e2, t2):
    q = np.asarray([e1, t1, e2, t2], dtype=float)
    if not np.all(np.isfinite(q)) or min(t1, t2) <= 0:
        raise ValueError('Finite locations and positive scales required')
    return np.array([1/t1, e1, 1/t2, e2] if t1 <= t2 else [1/t2, e2, 1/t1, e1])


def location_scale(params):
    a, b, c, d = np.asarray(params, dtype=float)
    if not np.all(np.isfinite(params)) or min(a, c) <= 0:
        raise ValueError('Invalid alpha/beta parameters')
    return np.array([b, 1/a, d, 1/c])


def cdf(x, params):
    a, b, c, d = params
    log_h = np.logaddexp(-a*(np.asarray(x)-b), -c*(np.asarray(x)-d))
    return np.exp(-np.exp(np.minimum(log_h, 7.)))


def ppf(probabilities, params):
    p = np.asarray(probabilities, dtype=float)
    if np.any((p <= 0) | (p >= 1)) or not np.all(np.isfinite(p)):
        raise ValueError('Need probabilities strictly inside (0,1)')
    e1, t1, e2, t2 = location_scale(params)
    def one(probability):
        z = -np.log(-np.log(probability))
        lo = max(e1+t1*z, e2+t2*z)
        hi = max(e1+t1*(z+np.log(2)), e2+t2*(z+np.log(2)))
        margin = 1e-11*max(1., abs(lo), abs(hi), t1, t2)
        return brentq(lambda value: np.logaddexp((e1-value)/t1, (e2-value)/t2)+z,
                      lo-margin, hi+margin, xtol=1e-11, rtol=1e-13)
    answer = np.array([one(probability) for probability in p.ravel()]).reshape(p.shape)
    return float(answer) if answer.ndim == 0 else answer


def nll(x, params):
    a, b, c, d = params
    v1, v2 = -a*(np.asarray(x)-b), -c*(np.asarray(x)-d)
    log_h = np.logaddexp(v1, v2)
    if np.max(log_h) > 700:
        return np.inf
    return float(np.sum(np.exp(log_h)-np.logaddexp(np.log(a)+v1, np.log(c)+v2)))


