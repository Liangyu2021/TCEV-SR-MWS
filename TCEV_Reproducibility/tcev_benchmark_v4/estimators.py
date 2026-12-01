# -*- coding: utf-8 -*-
"""Reusable TCEV estimators, independent of all published case parameters.

Parameter order: alpha1,beta1,alpha2,beta2, alpha=1/theta, beta=epsilon.
IML implements Campos-Aranda (2021) equations 24/25 simultaneously.
Stabilised IML adds a disclosed likelihood backtracking line search.
MOF implements Rosenbrock rotating-coordinate likelihood minimisation; it is
not claimed to be the author's unavailable Basic TCEVROS executable.
"""
from dataclasses import dataclass, field
from typing import Optional
import time
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import brentq


@dataclass
class FitResult:
    method: str
    params: np.ndarray
    success: bool
    status: str
    log_likelihood: float
    iterations: int
    evaluations: int
    seconds: float
    fixed_point_residual: float = np.nan
    score_norm: float = np.nan
    boundary: bool = False
    identifiable: Optional[bool] = None
    history: list = field(default_factory=list)
    details: dict = field(default_factory=dict)

    @property
    def usable(self):
        return bool(self.success and not self.boundary and
                    np.all(np.isfinite(self.params)))

    @property
    def location_scale(self):
        a, b, c, d = self.params
        return np.array([b, 1/a, d, 1/c])


def canonical(params):
    a, b, c, d = np.asarray(params, dtype=float)
    if min(a, c) <= 0 or not np.all(np.isfinite([a, b, c, d])):
        raise ValueError('Invalid finite positive inverse scale')
    return np.array([a, b, c, d] if a >= c else [c, d, a, b])


def from_location_scale(e1, t1, e2, t2):
    if min(t1, t2) <= 0:
        raise ValueError('theta must be positive')
    return canonical([1/t1, e1, 1/t2, e2])


def check_data(x, positive=False):
    values = np.asarray(x, dtype=float)
    if values.ndim != 1 or len(values) < 10 or not np.all(np.isfinite(values)):
        raise ValueError('At least 10 finite one-dimensional observations are required')
    if np.ptp(values) <= 0:
        raise ValueError('Constant data cannot identify TCEV parameters')
    if positive and np.min(values) <= 0:
        raise ValueError('Literal IML equations here require strictly positive data; no silent shifting')
    return np.sort(values)


def transformed_cdf(x, params):
    a, b, c, d = params
    return -np.logaddexp(-a*(np.asarray(x)-b), -c*(np.asarray(x)-d))


def cdf(x, params):
    with np.errstate(over='ignore', under='ignore'):
        return np.exp(-np.exp(-transformed_cdf(x, params)))


def nll(x, params):
    a, b, c, d = np.asarray(params, dtype=float)
    if min(a, c) <= 0 or not np.all(np.isfinite(params)):
        return float('inf')
    v1, v2 = -a*(x-b), -c*(x-d)
    intensity = np.logaddexp(v1, v2)
    if np.max(intensity) > 700:
        return float('inf')
    return float(np.sum(np.exp(intensity)-np.logaddexp(v1+np.log(a), v2+np.log(c))))


def ppf(probabilities, params):
    probabilities = np.asarray(probabilities, dtype=float)
    if np.any((probabilities <= 0) | (probabilities >= 1)):
        raise ValueError('Probabilities must be strictly between zero and one')
    a, b, c, d = params
    def one(p):
        target = -np.log(-np.log(p))
        lo = max(b+target/a, d+target/c)
        hi = max(b+(target+np.log(2))/a, d+(target+np.log(2))/c)
        margin = 1e-10*max(1., abs(lo), abs(hi), 1/a, 1/c)
        return brentq(lambda q: transformed_cdf(q, params)-target,
                      lo-margin, hi+margin, xtol=1e-9, rtol=1e-12)
    answer = np.array([one(p) for p in probabilities.ravel()]).reshape(probabilities.shape)
    return float(answer) if answer.ndim == 0 else answer


def rvs(params, size, rng):
    """Max of two independent Gumbels: exactly the product CDF, not a mixture."""
    a, b, c, d = params
    return np.maximum(rng.gumbel(b, 1/a, size), rng.gumbel(d, 1/c, size))


def automatic_initial(x):
    """Fixed empirical anchors .10/.80/.98; no case ID or truth is accepted.

    This is an explicitly declared automation of graphical initialisation,
    not a setting documented for the historical Basic executable.
    """
    x = check_data(x)
    probability = np.array([.1, .8, .98])
    q = np.quantile(x, probability)
    z = -np.log(-np.log(probability))
    if min(np.diff(q)) <= 0:
        raise ValueError('Tied empirical anchors: provide an explicit valid initial estimate')
    t1, t2 = np.diff(q)/np.diff(z)
    return from_location_scale(q[0]-t1*z[0], t1, q[1]-t2*z[1], t2)


def weibull_plotting_positions(n):
    """Weibull non-exceedance positions used by Campos-Aranda (2021), Eq. 26."""
    if int(n) < 3:
        raise ValueError('At least three observations are required for Weibull anchors')
    return np.arange(1, int(n) + 1, dtype=float)/(int(n) + 1)


def literature_weibull_initial(x, anchor_probabilities=(.10, .80, .98),
                               return_details=False):
    """Automated, reproducible version of the paper's graphical start.

    The paper first orders the observations, assigns Weibull plotting positions
    m/(n+1), and selects three points (F1,X1), (F2,X2), (F3,X3) on a
    Gumbel-Powell plot.  Manual selection cannot be repeated objectively for
    thousands of Monte-Carlo samples.  Here, the *pre-specified* probabilities
    0.10, 0.80 and 0.98 are mapped to their nearest distinct Weibull-ranked
    observations.  No fitted result, case label, or simulation truth is used.

    This is therefore a reproducible automation of Eqs. 26--32, not a claim
    that the unavailable historical BASIC executable made the same selections.
    """
    values = check_data(x)
    target = np.asarray(anchor_probabilities, dtype=float)
    if target.shape != (3,) or not np.all(np.isfinite(target)) or np.any((target <= 0) | (target >= 1)):
        raise ValueError('anchor_probabilities must be three finite values strictly between zero and one')
    if not np.all(np.diff(target) > 0):
        raise ValueError('anchor_probabilities must be strictly increasing')
    positions = weibull_plotting_positions(len(values))
    ranks = np.array([int(np.argmin(np.abs(positions-p))) for p in target], dtype=int)
    if len(np.unique(ranks)) != 3:
        raise ValueError('Weibull anchor probabilities selected duplicate sample ranks')
    p = positions[ranks]
    q = values[ranks]
    if np.any(np.diff(q) <= 0):
        raise ValueError('Weibull anchor observations must be strictly increasing')
    z = -np.log(-np.log(p))
    theta1 = (q[1]-q[0])/(z[1]-z[0])
    theta2 = (q[2]-q[1])/(z[2]-z[1])
    if min(theta1, theta2) <= 0 or not np.all(np.isfinite([theta1, theta2])):
        raise ValueError('Invalid Gumbel scales from Weibull anchors')
    params = from_location_scale(q[0]-theta1*z[0], theta1,
                                 q[1]-theta2*z[1], theta2)
    details = dict(initialization='weibull_graphical_automation',
                   requested_anchor_probabilities=target.tolist(),
                   selected_ranks=(ranks+1).tolist(),
                   selected_weibull_probabilities=p.tolist(),
                   selected_observations=q.tolist())
    return (params, details) if return_details else params


def iml_step(log_lambda, theta, x):
    """Old state -> all four new parameters; never mix old lambda/new theta."""
    exponent = -x[:, None]/theta
    log_psi = logsumexp(log_lambda+exponent-np.log(theta), axis=1)
    ratio = exponent-log_psi[:, None]
    ratio_sum = logsumexp(ratio, axis=0)
    updated_lambda = log_lambda+ratio_sum-np.log(theta)-logsumexp(exponent, axis=0)
    log_x = np.log(x)[:, None]
    updated_theta = np.exp(logsumexp(log_x+ratio, axis=0)-np.logaddexp(
        logsumexp(log_x+exponent, axis=0), ratio_sum))
    return updated_lambda, updated_theta


def stationarity(x, params):
    """Mean NLL score in epsilon/SD, log(theta/SD) coordinates.

    A common, independently evaluated convergence diagnostic for both MLE
    algorithms. It is not a guarantee of global optimality.
    """
    scale = np.std(x, ddof=1)
    a, b, c, d = params
    theta = np.array([1/a, 1/c])/scale
    epsilon = np.array([b, d])/scale
    z = (epsilon-x[:, None]/scale)/theta
    with np.errstate(over='ignore', invalid='ignore'):
        h = np.exp(z)
        log_rates = z-np.log(theta)
        responsibility = np.exp(log_rates-logsumexp(log_rates, axis=1)[:, None])
        location_score = np.mean((h-responsibility)/theta, axis=0)
        scale_score = np.mean(responsibility*(z+1)-h*z, axis=0)
    return np.array([location_score[0], scale_score[0], location_score[1], scale_score[1]])


def fixed_residual(x, params):
    if np.min(x) <= 0:
        return np.nan
    a, b, c, d = params
    log_lambda = np.array([a*b, c*d])
    theta = np.array([1/a, 1/c])
    with np.errstate(all='ignore'):
        updated_lambda, updated_theta = iml_step(log_lambda, theta, x)
        change = np.r_[updated_lambda-log_lambda, np.log(updated_theta/theta)]
    return float(np.max(np.abs(change))) if np.all(np.isfinite(change)) else float('inf')


def projected_score(x, params, scale_floor_ratio=None):
    score = stationarity(x, params)
    if scale_floor_ratio is not None:
        theta_ratio = (1/params[[0, 2]])/np.std(x, ddof=1)
        for component in range(2):
            at_lower_bound = theta_ratio[component] <= scale_floor_ratio*(1+1e-5)+1e-10
            index = 2*component+1
            if at_lower_bound and score[index] > 0:
                score[index] = 0.
    return score


def finish(method, x, params, success, status, iterations, evaluations,
           started, history, details=None, diagnostic_scale_ratio=1e-6):
    params = canonical(params)
    theta = 1/params[[0, 2]]
    boundary = bool(min(theta)/np.std(x, ddof=1) <= diagnostic_scale_ratio)
    # Unequal scales alone do NOT prove four-parameter identifiability.
    identifiable = False if np.isclose(theta[0], theta[1], rtol=1e-8, atol=0) else None
    score = stationarity(x, params)
    details = dict(details or {})
    details['near_equal_scales'] = bool(max(theta)/min(theta) <= 1.01)
    floor = details.get('scale_floor_ratio')
    details['projected_score_norm'] = float(np.max(np.abs(projected_score(x, params, floor))))
    details['constraint_active'] = bool(floor is not None and np.min(theta)/np.std(x, ddof=1) <= floor*(1+1e-5)+1e-10)
    return FitResult(method, params, bool(success), status, -nll(x, params),
                     iterations, evaluations, time.perf_counter()-started,
                     fixed_residual(x, params), float(np.max(np.abs(score))),
                     boundary, identifiable, history, details)


def fit_iml(x, initial=None, stabilized=True, max_iter=20000,
            max_evals=40000, tolerance=1e-7, score_tolerance=1e-5,
            scale_floor_ratio: Optional[float] = None):
    """IML with automatic stopping, no published iteration counts or final values.

    stabilized=False: literal simultaneous equations; can diverge.
    stabilized=True: interpolate in log-lambda/log-theta using NLL backtracking.
    A floor, if explicitly supplied, changes the estimation problem and is
    recorded. Default None imposes no fitted scale floor.
    """
    started = time.perf_counter()
    x = check_data(x, positive=True)
    if scale_floor_ratio is not None and (not np.isfinite(scale_floor_ratio) or scale_floor_ratio <= 0):
        raise ValueError('scale_floor_ratio must be None or finite and positive')
    was_automatic = initial is None
    initial = canonical(automatic_initial(x) if initial is None else initial)
    scale = np.std(x, ddof=1)
    if was_automatic and scale_floor_ratio is not None:
        q = np.array([initial[1], 1/initial[0], initial[3], 1/initial[2]])
        q[[1, 3]] = np.maximum(q[[1, 3]], scale_floor_ratio*scale*(1+1e-6))
        initial = from_location_scale(*q)
    y = x/scale
    a, b, c, d = initial
    state = np.array([a*b, c*d, np.log(1/a/scale), np.log(1/c/scale)])
    def decode(q):
        t = np.exp(q[2:])*scale
        return from_location_scale(q[0]*t[0], t[0], q[1]*t[1], t[1])
    def feasible(q):
        if not np.all(np.isfinite(q)) or np.max(np.abs(q[2:])) > 600:
            return False
        return scale_floor_ratio is None or np.min(q[2:]) >= np.log(scale_floor_ratio)
    if not feasible(state):
        raise ValueError('Initial estimate violates declared scale constraint')
    params, value = initial, nll(x, initial)
    evaluations, success, status = 1, False, 'max_iterations'
    history = [(0, value)]
    for iteration in range(1, max_iter+1):
        with np.errstate(all='ignore'):
            new_lambda, new_theta = iml_step(state[:2], np.exp(state[2:]), y)
            proposal = np.r_[new_lambda, np.log(new_theta)]
        if scale_floor_ratio is not None:
            proposal[2:] = np.maximum(proposal[2:], np.log(scale_floor_ratio))
        if not feasible(proposal):
            status = 'invalid_fixed_point_update'
            break
        direction = proposal-state
        residual = float(np.max(np.abs(direction)))
        relative_residual = residual/max(1., float(np.max(np.abs(state))))
        if relative_residual <= tolerance and np.max(np.abs(projected_score(x, params, scale_floor_ratio))) <= score_tolerance:
            success, status = True, 'fixed_point_and_score_tolerance' if scale_floor_ratio is None else 'projected_fixed_point_and_score_tolerance'
            break
        damping = 1.
        accepted = False
        while evaluations < max_evals:
            trial = state+damping*direction
            candidate = decode(trial) if feasible(trial) else None
            trial_value = nll(x, candidate) if candidate is not None else np.inf
            evaluations += 1
            if np.isfinite(trial_value) and (not stabilized or trial_value < value):
                accepted = True
                break
            if not stabilized or damping <= 2.**-30:
                break
            damping *= .5
        if not accepted:
            status = 'max_evaluations' if evaluations >= max_evals else 'line_search_stalled'
            break
        state, params, value = trial, candidate, trial_value
        history.append((iteration, value))
        if min(1/params[[0, 2]])/scale <= 1e-8:
            status = 'scale_collapse_detected_not_convergence'
            break
    method = 'IML_stabilized' if stabilized else 'IML_literal'
    if scale_floor_ratio is not None:
        method += '_constrained'
    return finish(method, x, params, success, status, iteration, evaluations,
                  started, history, dict(stabilized=stabilized, tolerance=tolerance,
                                        tolerance_is_relative_to_log_parameter_state=True,
                                        score_tolerance=score_tolerance,
                                        scale_floor_ratio=scale_floor_ratio,
                                        initial=initial.tolist(),
                                        automatic_initial=was_automatic))


def rotate(directions, displacement):
    """Rosenbrock full cumulative displacement + sequential Gram-Schmidt.

    directions are COLUMNS. Never use deferred normalisation/stale rows.
    Old orthogonal vectors complete the basis if displacement is rank deficient.
    """
    n = len(displacement)
    candidates = [directions[:, i:] @ displacement[i:] for i in range(n)]
    candidates.extend(directions[:, i] for i in range(n))
    basis = []
    for raw in candidates:
        vector = raw.copy()
        for _ in range(2):
            for unit in basis:
                vector -= np.dot(vector, unit)*unit
        length = np.linalg.norm(vector)
        if length > 1e-12:
            basis.append(vector/length)
        if len(basis) == n:
            return np.column_stack(basis)
    raise ArithmeticError('Unable to construct rotated basis')


def rosenbrock_search(fun, initial, max_evals=40000, step=.1, xtol=1e-7):
    """Rosenbrock search, not scipy Powell/BFGS or the banana test function.

    Expand successful steps by 2, reverse/contract failed steps by -.5;
    rotate after EACH direction has both succeeded and failed.
    Return the best ACCEPTED state, never the unprocessed stopping trial.
    """
    point = np.asarray(initial, dtype=float).copy()
    n = len(point)
    directions = np.eye(n)
    steps = np.full(n, step)
    moved, failed = np.zeros(n, bool), np.zeros(n, bool)
    displacement = np.zeros(n)
    value = fun(point)
    evaluations, stages = 1, 0
    history = [(1, value)]
    while evaluations < max_evals:
        for axis in range(n):
            trial = point+steps[axis]*directions[:, axis]
            candidate = fun(trial)
            evaluations += 1
            if np.isfinite(candidate) and candidate < value:
                point, value = trial, candidate
                displacement[axis] += steps[axis]
                moved[axis] = True
                steps[axis] *= 2.
                history.append((evaluations, value))
            else:
                failed[axis] = True
                steps[axis] *= -.5
            if evaluations >= max_evals:
                break
        if np.max(np.abs(steps)) < xtol:
            return point, value, True, 'step_tolerance', stages, evaluations, history
        if np.all(moved & failed):
            directions = rotate(directions, displacement)
            stages += 1
            steps = np.abs(steps)
            moved[:] = False
            failed[:] = False
            displacement[:] = 0.
    return point, value, False, 'max_evaluations', stages, evaluations, history


def fit_mof(x, initial=None, max_evals=40000, xtol=1e-10,
            score_tolerance=1e-5, scale_floor_ratio: Optional[float] = None):
    started = time.perf_counter()
    x = check_data(x)
    if scale_floor_ratio is not None and (not np.isfinite(scale_floor_ratio) or scale_floor_ratio <= 0):
        raise ValueError('scale_floor_ratio must be None or finite and positive')
    was_automatic = initial is None
    initial = canonical(automatic_initial(x) if was_automatic else initial)
    scale = np.std(x, ddof=1)
    if was_automatic and scale_floor_ratio is not None:
        q = np.array([initial[1], 1/initial[0], initial[3], 1/initial[2]])
        q[[1, 3]] = np.maximum(q[[1, 3]], scale_floor_ratio*scale*(1+1e-6))
        initial = from_location_scale(*q)
    a, b, c, d = initial
    first = np.array([b, 1/a, d, 1/c])/scale
    if scale_floor_ratio is not None:
        if min(first[1], first[3]) <= scale_floor_ratio:
            raise ValueError('Initial scales must exceed the explicitly declared floor')
        first[[1, 3]] = np.log(first[[1, 3]]-scale_floor_ratio)
    def decode(q):
        coordinates = q.copy()
        if scale_floor_ratio is not None:
            coordinates[[1, 3]] = scale_floor_ratio+np.exp(q[[1, 3]])
        return from_location_scale(*(coordinates*scale))
    def objective(q):
        if not np.all(np.isfinite(q)):
            return np.inf
        if scale_floor_ratio is None and min(q[1], q[3]) <= 0:
            return np.inf
        if scale_floor_ratio is not None and max(q[1], q[3]) > 600:
            return np.inf
        return nll(x, decode(q))
    if not np.isfinite(objective(first)):
        raise ValueError('Initial estimate violates declared scale constraint')
    q, value, success, status, stages, count, history = rosenbrock_search(
        objective, first, max_evals=max_evals, xtol=xtol)
    params = decode(q)
    score = float(np.max(np.abs(projected_score(x, params, scale_floor_ratio))))
    if success and score > score_tolerance:
        success, status = False, 'small_step_but_score_not_converged'
    method = 'MOF_Rosenbrock_reimplementation' if scale_floor_ratio is None else 'MOF_Rosenbrock_constrained'
    return finish(method, x, params, success, status,
                  stages, count, started, history,
                  dict(xtol=xtol, score_tolerance=score_tolerance,
                       scale_floor_ratio=scale_floor_ratio, initial=initial.tolist(),
                       coordinates='scaled location/scale' if scale_floor_ratio is None else 'scaled location/log-excess-scale-above-floor',
                       automatic_initial=was_automatic))


def fit_iml_literature(x, initial=None, max_iter=3000, tolerance=1e-7):
    """Reference-flow TCEV-IML reconstruction.

    It uses the simultaneous fixed-point updates of Campos-Aranda (2021),
    Eqs. 24--25, without the likelihood backtracking used by ``fit_iml``.
    When no initial estimate is supplied, Eqs. 26--32 are automated through
    ``literature_weibull_initial``.  The historical paper selected the three
    graph points manually, so this general-purpose implementation records its
    deterministic substitute rather than claiming byte-for-byte identity with
    the unavailable TCEVMV BASIC program.
    """
    started = time.perf_counter()
    values = check_data(x, positive=True)
    if initial is None:
        initial, start_details = literature_weibull_initial(values, return_details=True)
    else:
        initial = canonical(initial)
        start_details = dict(initialization='explicit_initial')
    a, b, c, d = initial
    log_lambda = np.array([a*b, c*d], dtype=float)
    theta = np.array([1/a, 1/c], dtype=float)
    params = initial.copy()
    value = nll(values, params)
    history = [(0, value)]
    evaluations = 1
    success, status = False, 'max_iterations'
    iteration = 0
    for iteration in range(1, max_iter+1):
        with np.errstate(all='ignore'):
            new_log_lambda, new_theta = iml_step(log_lambda, theta, values)
        if (not np.all(np.isfinite(np.r_[new_log_lambda, new_theta])) or
                np.any(new_theta <= 0)):
            status = 'invalid_fixed_point_update'
            break
        candidate = from_location_scale(new_log_lambda[0]*new_theta[0], new_theta[0],
                                        new_log_lambda[1]*new_theta[1], new_theta[1])
        candidate_value = nll(values, candidate)
        evaluations += 1
        if not np.isfinite(candidate_value):
            status = 'invalid_fixed_point_update'
            break
        delta = np.r_[new_log_lambda-log_lambda, np.log(new_theta/theta)]
        log_lambda, theta, params, value = new_log_lambda, new_theta, candidate, candidate_value
        history.append((iteration, value))
        # The article's stated rule (Spanish, p. 461) is followed literally:
        # repeat while log L decreases, and stop once it increases.  This is
        # intentionally distinct from a modern monotone likelihood line search.
        if len(history) >= 2 and history[-1][1] < history[-2][1]:
            success, status = True, 'literature_log_likelihood_increased'
            break
        relative_change = float(np.max(np.abs(delta))/max(1., np.max(np.abs(np.r_[log_lambda, np.log(theta)]))))
        if relative_change <= tolerance:
            success, status = True, 'fixed_point_tolerance'
            break
    return finish('IML_reference_substitution', values, params, success, status,
                  iteration, evaluations, started, history,
                  dict(**start_details, initial=initial.tolist(), stabilized=False,
                       update='simultaneous_equations_24_25',
                       stopping_rule='literal_paper_repeat_on_logL_decrease_stop_on_increase',
                       tolerance=tolerance))


def fit_iml_reference_stabilized(x, max_iter=3000, max_evals=6000,
                                 tolerance=1e-7, score_tolerance=1e-5):
    """Literature Weibull start plus a disclosed numerical safeguard for IML.

    The literal published stopping sentence is insufficient for automatic
    Monte-Carlo fitting: it can lead to the well-known unbounded/degenerate
    TCEV likelihood path.  This routine keeps the published Weibull-anchor
    initialization and simultaneous Eq. 24--25 update, but accepts only a
    finite likelihood-improving backtracked step.  It is the implementation
    suitable for fair repeated simulations; ``fit_iml_literature`` remains
    available for literal-process diagnostics.
    """
    values = check_data(x, positive=True)
    initial, start_details = literature_weibull_initial(values, return_details=True)
    result = fit_iml(values, initial=initial, stabilized=True, max_iter=max_iter,
                     max_evals=max_evals, tolerance=tolerance,
                     score_tolerance=score_tolerance)
    result.method = 'IML_reference_Weibull_stabilized'
    result.details.update(start_details)
    result.details.update(dict(reference_equations='Campos-Aranda_2021_24_25',
                               literal_paper_stopping_replaced=True,
                               stabilization='monotone_NLL_backtracking'))
    return result


def rosenbrock_reference_search(fun, initial, max_evals=8000, step_fraction=.1,
                                xtol=1e-7, fallback_step=1e-3):
    """Rosenbrock rotating-coordinate search in the paper's raw coordinates.

    The original TCEVROS source code was not published.  This transparent
    reconstruction retains its material choices: raw (epsilon, theta) input
    coordinates, relative 0.1*x0 trial steps, successful-step expansion by 2,
    failed-step reversal/contraction by -0.5, and rotated directions.
    """
    point = np.asarray(initial, dtype=float).copy()
    if point.ndim != 1 or not np.all(np.isfinite(point)):
        raise ValueError('Reference Rosenbrock initial point must be finite')
    n = len(point)
    directions = np.eye(n)
    scale = max(1., float(np.max(np.abs(point))))
    steps = step_fraction*np.where(np.abs(point) > 1e-12*scale, point, fallback_step*scale)
    value = fun(point)
    evaluations, stages = 1, 0
    moved, failed = np.zeros(n, bool), np.zeros(n, bool)
    displacement = np.zeros(n)
    history = [(1, value)]
    while evaluations < max_evals:
        for axis in range(n):
            trial = point+steps[axis]*directions[:, axis]
            trial_value = fun(trial)
            evaluations += 1
            if np.isfinite(trial_value) and trial_value < value:
                point, value = trial, trial_value
                displacement[axis] += steps[axis]
                moved[axis] = True
                steps[axis] *= 2.
                history.append((evaluations, value))
            else:
                failed[axis] = True
                steps[axis] *= -.5
            if evaluations >= max_evals:
                break
        if np.max(np.abs(steps)) <= xtol*scale:
            return point, value, True, 'raw_coordinate_step_tolerance', stages, evaluations, history
        if np.all(moved & failed):
            try:
                directions = rotate(directions, displacement)
            except ArithmeticError:
                return point, value, False, 'degenerate_rotation', stages, evaluations, history
            stages += 1
            steps = np.abs(steps)
            moved[:] = False
            failed[:] = False
            displacement[:] = 0.
    return point, value, False, 'max_evaluations', stages, evaluations, history


def fit_mof_literature(x, initial=None, max_evals=8000, xtol=1e-7):
    """Reference-flow TCEV-MOF: raw-coordinate Rosenbrock minimisation of -log L."""
    started = time.perf_counter()
    values = check_data(x)
    if initial is None:
        initial, start_details = literature_weibull_initial(values, return_details=True)
    else:
        initial = canonical(initial)
        start_details = dict(initialization='explicit_initial')
    a, b, c, d = initial
    first = np.array([b, 1/a, d, 1/c], dtype=float)

    def objective(q):
        if not np.all(np.isfinite(q)) or min(q[1], q[3]) <= 0:
            return np.inf
        return nll(values, from_location_scale(*q))

    if not np.isfinite(objective(first)):
        raise ValueError('Initial estimate gives an invalid likelihood')
    q, _, success, status, stages, evaluations, history = rosenbrock_reference_search(
        objective, first, max_evals=max_evals, xtol=xtol)
    params = from_location_scale(*q)
    return finish('MOF_reference_Rosenbrock', values, params, success, status,
                  stages, evaluations, started, history,
                  dict(**start_details, initial=initial.tolist(),
                       coordinates='raw epsilon1_theta1_epsilon2_theta2',
                       objective='negative_log_likelihood_equation_23',
                       step_rule='0.1_times_initial_raw_coordinate',
                       xtol=xtol, historical_TCEVROS_source_available=False))


def record(fit):
    return dict(method=fit.method, success=fit.success, usable=fit.usable,
                status=fit.status, boundary=fit.boundary, identifiable=fit.identifiable,
                near_equal_scales=fit.details.get('near_equal_scales', False),
                identifiability_verified=False,
                alpha1=fit.params[0], beta1=fit.params[1], alpha2=fit.params[2], beta2=fit.params[3],
                **dict(zip(['epsilon1', 'theta1', 'epsilon2', 'theta2'], fit.location_scale)),
                log_likelihood=fit.log_likelihood, iterations=fit.iterations,
                evaluations=fit.evaluations, seconds=fit.seconds,
                fixed_point_residual=fit.fixed_point_residual, score_norm=fit.score_norm,
                scale_floor_ratio=fit.details.get('scale_floor_ratio'),
                constraint_active=fit.details.get('constraint_active', False),
                projected_score_norm=fit.details.get('projected_score_norm', np.nan))
