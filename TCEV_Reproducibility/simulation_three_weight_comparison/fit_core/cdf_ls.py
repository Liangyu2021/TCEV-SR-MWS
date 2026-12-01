# -*- coding: utf-8 -*-
"""CDF-space TCEV unweighted least squares: mean((F(x_i)-i/(n+1))**2).

Numerical box defaults match ../tcev_mle_validated, not historical settings.
ULS means equal observation weights, not unrestricted parameter optimisation.
Weighted controls share the exact same solver for a transparent ablation;
they are NOT claimed to reproduce the original SR-MWS MATLAB implementation.
"""
from dataclasses import dataclass, field
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import gumbel_r, qmc
from distribution import from_location_scale, location_scale, cdf, ppf, nll


class FitFailure(RuntimeError):
    def __init__(self, message, starts):
        super().__init__(message)
        self.starts = starts


def check_sample(x):
    x = np.asarray(x, dtype=float)
    if x.ndim!=1 or len(x)<10 or not np.all(np.isfinite(x)) or np.ptp(x)<=0:
        raise ValueError('Need at least 10 finite nonconstant observations; no silent deletion')
    return np.sort(x)


def plotting_positions(n):
    if not isinstance(n, (int, np.integer)) or n<1:
        raise ValueError('Positive integer sample size required')
    return np.arange(1, n+1, dtype=float)/(n+1)


def weights_for(probability, mode='uniform'):
    p = np.asarray(probability, dtype=float)
    if mode=='uniform':
        return np.ones_like(p)
    if mode=='linear':
        weight = p
    elif mode=='quadratic':
        weight = p*p
    elif mode=='exponential':
        weight = np.exp(p)
    else:
        raise ValueError('Unknown fixed empirical-probability weighting')
    return weight/weight.mean()


def residual_jacobian(q, y, probability, weight=None):
    """Residuals and analytic Jacobian in e1,log(t1),e2,log(t2).

    Scale residuals by sqrt(n) so squared norm equals mean squared error.
    Exponents are evaluated stably; derivatives in machine-zero CDF regions
    are zero without using an overflow-prone exp(z)*F product.
    """
    q = np.asarray(q, dtype=float)
    theta = np.exp(q[[1, 3]])
    z = (q[[0, 2]]-y[:, None])/theta
    log_h = np.logaddexp(z[:, 0], z[:, 1])
    h = np.exp(np.minimum(log_h, 7.))
    values = np.exp(-h)
    fh = np.zeros_like(z)
    mask = values>0
    fh[mask] = np.exp(z[mask]-h[mask, None])
    jac = np.column_stack([-fh[:, 0]/theta[0], fh[:, 0]*z[:, 0],
                           -fh[:, 1]/theta[1], fh[:, 1]*z[:, 1]])
    factor = np.full(len(y), 1/np.sqrt(len(y))) if weight is None else np.sqrt(weight/len(y))
    return factor*(values-probability), factor[:, None]*jac


def segment_initial(y, minimum_segment=3):
    """Manuscript SR segmentation, used only to initialise; no R>1.5 screen."""
    p = plotting_positions(len(y))
    z = -np.log(-np.log(p))
    best = None
    for split in range(minimum_segment, len(y)-minimum_segment+1):
        if y[split-1]==y[split] or np.ptp(y[:split])==0 or np.ptp(y[split:])==0:
            continue
        a1, b1 = np.polyfit(y[:split], z[:split], 1)
        a2, b2 = np.polyfit(y[split:], z[split:], 1)
        if min(a1, a2)<=0:
            continue
        loss = np.sum((z[:split]-a1*y[:split]-b1)**2)+np.sum((z[split:]-a2*y[split:]-b2)**2)
        if best is None or loss<best[0]:
            best = (loss, split, a1, b1, a2, b2)
    if best is None:
        raise ValueError('No valid two-segment positive-slope SR initialisation')
    _, split, a1, b1, a2, b2 = best
    return np.array([-b1/a1, np.log(1/a1), -b2/a2, np.log(1/a2)]), float(a1/a2), int(split)


@dataclass
class ULSFit:
    params: np.ndarray
    success: bool
    status: str
    objective: float
    boundary: bool
    seconds: float
    evaluations: int
    log_likelihood: float
    starts: list = field(default_factory=list)
    details: dict = field(default_factory=dict)
    method: str = 'TCEV_ULS'

    @property
    def location_scale(self):
        return location_scale(self.params)

    @property
    def usable(self):
        return bool(self.success)

    @property
    def prediction_usable(self):
        return bool(self.success)


def fit_cdf_ls(x, weighting='uniform', initial_strategy='multistart',
               scale_floor_ratio=.01, scale_ceiling_ratio=100., location_margin=20.,
               seed=20261126, starts=24, max_nfev=1200, score_tolerance=1e-7):
    """Shared CDF LS engine; weighting depends only on fixed empirical ranks.

    By default no SR applicability screen is applied. The SR slope ratio is
    recorded for diagnosis. sr_single requires one valid segment initialisation
    and ignores starts/seed for optimisation; this is explicitly labelled.
    """
    begun = time.perf_counter()
    x = check_sample(x)
    if not (np.isfinite(scale_floor_ratio) and np.isfinite(scale_ceiling_ratio)
            and 0<scale_floor_ratio<scale_ceiling_ratio and np.isfinite(location_margin)
            and location_margin>0 and isinstance(starts,(int,np.integer)) and starts>=1
            and isinstance(max_nfev,(int,np.integer)) and max_nfev>=1
            and np.isfinite(score_tolerance) and score_tolerance>0):
        raise ValueError('Invalid bounds or optimisation budget')
    if initial_strategy not in ['multistart', 'sr_single']:
        raise ValueError('initial_strategy must be multistart or sr_single')
    center, scale = float(np.mean(x)), float(np.std(x, ddof=1))
    if not np.isfinite(center) or not np.isfinite(scale) or scale<=0:
        raise ValueError('Nonfinite or numerically zero sample location/scale')
    y = (x-center)/scale
    p = plotting_positions(len(x))
    weight = weights_for(p, weighting)
    lower = np.array([y.min()-location_margin, np.log(scale_floor_ratio),
                      y.min()-location_margin, np.log(scale_floor_ratio)])
    upper = np.array([y.max()+location_margin, np.log(scale_ceiling_ratio),
                      y.max()+location_margin, np.log(scale_ceiling_ratio)])
    try:
        segment, ratio, split = segment_initial(y)
    except ValueError:
        segment, ratio, split = None, None, None
    mu, theta = gumbel_r.fit(y)
    fixed = [] if segment is None else [segment]
    fixed.append([mu-theta*np.log(2), np.log(theta), mu-theta*np.log(2), np.log(theta)])
    for quantile, narrow, wide in [(0.1, .1, 1.), (.3, .3, 2.), (.5, .5, 1.), (.1, .5, 3.),
                                  (.05, .03, 2.), (.5, 1., 5.), (.2, .2, 10.)]:
        fixed.append([np.quantile(y, quantile), np.log(narrow), mu, np.log(wide)])
    if initial_strategy=='sr_single':
        if segment is None:
            raise FitFailure('SR-only initialisation unavailable; no silent fallback', [])
        points = np.array([segment])
    else:
        selected = np.asarray(fixed[:min(8, starts)])
        draws = qmc.LatinHypercube(4, seed=seed).random(max(0, starts-len(selected)))
        random_lower = np.array([y.min()-1., np.log(.03), y.min()-3., np.log(.1)])
        random_upper = np.array([y.max(), np.log(3.), y.max(), np.log(10.)])
        points = np.vstack([selected, random_lower+(random_upper-random_lower)*draws])
    margin=np.minimum(1e-10,(upper-lower)/100.)
    points = np.clip(points, lower+margin, upper-margin)
    diagnostics, candidates, total_calls = [], [], 0
    for index, point in enumerate(points):
        counts = [0, 0]
        def fun(q):
            counts[0] += 1
            return residual_jacobian(q, y, p, weight)[0]
        def jac(q):
            counts[1] += 1
            return residual_jacobian(q, y, p, weight)[1]
        result = least_squares(fun, point, jac=jac, method='trf', bounds=(lower, upper),
                               ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=max_nfev)
        residual, derivative = residual_jacobian(result.x, y, p, weight)
        grad = derivative.T@residual  # gradient of objective/2
        projected = result.x-np.clip(result.x-grad, lower, upper)
        score = float(np.max(np.abs(projected)))
        value = float(residual@residual)
        sensitivity = float(np.linalg.norm(derivative))
        accepted = bool(result.success and np.isfinite(value) and score<=score_tolerance
                        and sensitivity>1e-12)
        total_calls += counts[0]+counts[1]
        entry = dict(start=index, initial=point.tolist(), final=result.x.tolist(),
                     optimizer_success=bool(result.success), accepted=accepted,
                     message=str(result.message), objective=value, projected_score_norm=score,
                     residual_evaluations=counts[0], jacobian_evaluations=counts[1],
                     scipy_nfev=int(result.nfev), scipy_optimality=float(result.optimality))
        diagnostics.append(entry)
        if accepted:
            candidates.append((value, result, score))
    if not candidates:
        raise FitFailure('No converged CDF LS candidate meeting diagnostics', diagnostics)
    objective, result, score = min(candidates, key=lambda v: v[0])
    q = result.x
    params = from_location_scale(center+scale*q[0], scale*np.exp(q[1]),
                                 center+scale*q[2], scale*np.exp(q[3]))
    loc = location_scale(params)
    error = cdf(x, params)-p
    checked_objective = float(np.mean(weight*error*error))
    np.testing.assert_allclose(checked_objective, objective, rtol=1e-9, atol=1e-13)
    active_indices = np.flatnonzero(np.minimum(q-lower, upper-q)<1e-5).tolist()
    floor_active = bool(min(loc[[1, 3]])/scale<=scale_floor_ratio*(1+1e-5))
    singular = np.linalg.svd(result.jac, compute_uv=False)
    condition = float(singular[0]/singular[-1]) if singular[-1]>0 else float('inf')
    boundary = bool(active_indices)
    status = 'converged_scale_floor' if floor_active else ('converged_other_box_boundary' if boundary else 'converged_interior')
    details = dict(weighting=weighting, residual_space='CDF', plotting_position='Weibull: i/(n+1)',
                   initial_strategy=initial_strategy, seed=int(seed), attempted_starts=len(points),
                   accepted_starts=len(candidates), projected_score_norm=score,
                   scale_floor_ratio=scale_floor_ratio, scale_ceiling_ratio=scale_ceiling_ratio,
                   location_margin_SD=location_margin, scale_floor_active=floor_active,
                   active_coordinate_indices=active_indices, jacobian_condition_number=condition,
                   near_equal_scales=bool(loc[3]/loc[1]<1.01),
                   poisson_rate_order_ok=bool(loc[0]/loc[1]>=loc[2]/loc[3]),
                   physical_rate_order_imposed=False, global_optimality_proven=False,
                   SR_slope_ratio=ratio, SR_split=split, SR_screen_enforced=False,
                   SR_screen_pass=None if ratio is None else bool(ratio>1.5),
                   unweighted_CDF_RMSE=float(np.sqrt(np.mean(error**2))),
                   in_sample_upper20_CDF_RMSE=float(np.sqrt(np.mean(error[p>=.8]**2))),
                   weight_argument='fixed empirical plotting probability, not fitted CDF')
    method = 'TCEV_ULS' if weighting=='uniform' else 'TCEV_WLS_control_'+weighting
    if initial_strategy=='sr_single':
        method += '_SR_initial_only'
    return ULSFit(params, True, status, objective, boundary, time.perf_counter()-begun,
                  total_calls, -nll(x, params), diagnostics, details, method)


def fit_uls(x, **settings):
    if 'weighting' in settings:
        raise ValueError('fit_uls always uses weight=1; use fit_cdf_ls for weighted controls')
    return fit_cdf_ls(x, weighting='uniform', **settings)


def record(fit):
    e1, t1, e2, t2 = fit.location_scale
    answer = dict(method=fit.method, success=fit.success, status=fit.status, objective=fit.objective,
                  boundary=fit.boundary, seconds=fit.seconds, evaluations=fit.evaluations,
                  alpha1=fit.params[0], beta1=fit.params[1], alpha2=fit.params[2], beta2=fit.params[3],
                  epsilon1=e1, theta1=t1, epsilon2=e2, theta2=t2,
                  log_lambda1=e1/t1, log_lambda2=e2/t2, log_likelihood=fit.log_likelihood)
    answer.update(fit.details)
    return answer
