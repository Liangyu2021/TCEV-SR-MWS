# -*- coding: utf-8 -*-
"""Known-truth TCEV repeated simulation for the HESS revision.

The simulation samples only from product-TCEV distributions.  Truth is never
passed to an estimator.  Every attempted fit, including failures, is retained.
The three SR-MWS weights are reported separately; no R>1.5 screen and no
60/30/10 selection score are applied in this experiment.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parent
OUT_DEFAULT = ROOT / "revision_tcev_known_truth_simulation"

# Legacy, case-derived scenarios retained only for reproducibility of the first
# diagnostic run.  Their parameters are not method-independent.
LEGACY_CASE_DERIVED_SCENARIOS = {
    "S1_case1_IML": np.array([0.0630, 39.419, 0.0216, -11.291]),
    "S2_case6_IML": np.array([0.0100, 308.361, 0.0056, -63.048]),
    "S3_case9_MCS": np.array([0.0660, 59.756, 0.0219, -45.407]),
}

# Primary revision design: an a-priori 2 x 2 factorial TCEV experiment.
# Both components are Gumbel components.  The base location/scale
# (epsilon_1=100, theta_1=20) merely keeps all simulated observations positive
# for the literal IML equations.  The experimental factors are independent of
# every fitted method: tail-scale ratio theta_2/theta_1 in {2,4}, and
# standardized location separation (epsilon_1-epsilon_2)/theta_1 in {0,2}.
# alpha=1/theta and beta=epsilon.
METHOD_INDEPENDENT_FACTORIAL_SCENARIOS = {
    "F11_scale2_separation0": np.array([1 / 20, 100, 1 / 40, 100], dtype=float),
    "F12_scale2_separation2": np.array([1 / 20, 100, 1 / 40,  60], dtype=float),
    "F21_scale4_separation0": np.array([1 / 20, 100, 1 / 80, 100], dtype=float),
    "F22_scale4_separation2": np.array([1 / 20, 100, 1 / 80,  60], dtype=float),
}
SCENARIO_SETS = {
    "legacy_case_derived_v1": LEGACY_CASE_DERIVED_SCENARIOS,
    "method_independent_factorial_v1": METHOD_INDEPENDENT_FACTORIAL_SCENARIOS,
}
SCENARIO_SOURCES = {
    "legacy_case_derived_v1": "Manuscript Table 1 values; retained only for diagnostic reproducibility",
    "method_independent_factorial_v1": (
        "A-priori 2 x 2 factorial TCEV design; no parameter was estimated from "
        "IML, MOF, MLE, L-moments, ULS, or SR-MWS results"
    ),
}
SIZES = (30, 50, 100, 200)
PERIODS = np.array([10, 20, 50, 100, 200], dtype=float)
ALL_METHODS = (
    "TCEV-IML",
    "TCEV-MOF",
    "TCEV-MLE",
    "TCEV-ULS",
    "TCEV-L-moments",
    "SR-MWS-unweighted",
    "SR-MWS-linear",
    "SR-MWS-quadratic",
    "SR-MWS-exponential",
)
REVISION_METHODS = (
    "TCEV-IML",
    "TCEV-MOF",
    "TCEV-L-moments",
    "SR-MWS-unweighted",
    "SR-MWS-linear",
    "SR-MWS-quadratic",
    "SR-MWS-exponential",
)
SR_ONLY_METHODS = tuple(method for method in REVISION_METHODS if method.startswith("SR-MWS-"))
WORKER_API = None


def import_estimators():
    """Load the already validated project modules with one common TCEV core."""
    sys.path.insert(0, str(ROOT / "tcev_benchmark_v4"))
    sys.path.insert(0, str(ROOT / "simulation_three_weight_comparison" / "fit_core"))
    sys.path.insert(0, str(ROOT / "tcev_mle_validated"))
    sys.path.insert(0, str(ROOT / "tcev_lmom_validated"))
    from estimators import (fit_iml, fit_mof, fit_iml_literature, fit_iml_reference_stabilized,
                            fit_mof_literature, automatic_initial, rvs, ppf)
    from cdf_ls import fit_cdf_ls, fit_uls, segment_initial
    from mle import fit_mle
    from lmoments import fit_lmom
    return (fit_iml, fit_mof, automatic_initial, rvs, ppf, fit_cdf_ls, fit_uls,
            fit_mle, fit_lmom, segment_initial, fit_iml_literature, fit_iml_reference_stabilized,
            fit_mof_literature)


def swap_components(params: np.ndarray) -> np.ndarray:
    p = np.asarray(params, dtype=float)
    return np.array([p[2], p[3], p[0], p[1]], dtype=float)


def component_match(params: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Match labels for scoring only; estimators themselves see no truth."""
    p = np.asarray(params, dtype=float)
    if p.shape != (4,) or not np.all(np.isfinite(p)) or np.any(p[[0, 2]] <= 0):
        raise ValueError("Invalid fitted TCEV parameters")

    def distance(q):
        alpha_part = np.sum((np.log(q[[0, 2]]) - np.log(truth[[0, 2]])) ** 2)
        theta = 1 / truth[[0, 2]]
        beta_part = np.sum(((q[[1, 3]] - truth[[1, 3]]) / theta) ** 2)
        return float(alpha_part + beta_part)

    return min((p, swap_components(p)), key=distance)


def sr_initial_from_sample(x, api):
    """Return the SR segmented four-parameter start in the original data scale."""
    *_, segment_initial = api
    values = np.sort(np.asarray(x, dtype=float))
    center, scale = float(np.mean(values)), float(np.std(values, ddof=1))
    q, _, _ = segment_initial((values-center)/scale)
    theta1, theta2 = scale*np.exp(q[1]), scale*np.exp(q[3])
    epsilon1, epsilon2 = center+scale*q[0], center+scale*q[2]
    params = np.array([1/theta1, epsilon1, 1/theta2, epsilon2], dtype=float)
    # Canonicalize labels so L-moments receives theta2/theta1 >= 1.
    if theta1 > theta2:
        params = swap_components(params)
    return params


def lmom_shape_from_params(params):
    """Map a canonical TCEV start to L-moments' two shape coordinates."""
    alpha1, epsilon1, alpha2, epsilon2 = np.asarray(params, dtype=float)
    theta1, theta2 = 1/alpha1, 1/alpha2
    return (theta2/theta1, (epsilon2-epsilon1)/theta2)


def fit_one(method, x, replicate_seed, api, sr_max_nfev=900, initialization="standard", sr_initial=None,
            tcev_protocol="reference_weibull", max_function_evaluations=500):
    (fit_iml, fit_mof, automatic_initial, _, _, fit_cdf_ls, fit_uls, fit_mle,
     fit_lmom, _, fit_iml_literature, fit_iml_reference_stabilized,
     fit_mof_literature) = api
    common = initialization == "sr_common"
    if common and sr_initial is None:
        raise ValueError("sr_common initialization requires a valid SR segmented start")
    if max_function_evaluations < 3:
        raise ValueError("max_function_evaluations must be at least 3")
    if method == "TCEV-IML":
        if tcev_protocol == "reference_weibull" and not common:
            return fit_iml_reference_stabilized(x, max_iter=max_function_evaluations,
                                                max_evals=max_function_evaluations)
        return fit_iml(x, initial=sr_initial if common else automatic_initial(x),
                       max_iter=max_function_evaluations, max_evals=max_function_evaluations)
    if method == "TCEV-MOF":
        if tcev_protocol == "reference_weibull" and not common:
            return fit_mof_literature(x, max_evals=max_function_evaluations)
        return fit_mof(x, initial=sr_initial if common else automatic_initial(x),
                       max_evals=max_function_evaluations)
    if method == "TCEV-MLE":
        return fit_mle(x, seed=replicate_seed, starts=12, max_iter=2500)
    if method == "TCEV-ULS":
        return fit_uls(x, seed=replicate_seed, starts=12, max_nfev=900)
    if method == "TCEV-L-moments":
        # Two initial shapes plus one high-order refinement: 3*floor(B/3)
        # caps the L-moment residual evaluations at the common budget B.
        return fit_lmom(x, seed=replicate_seed, starts=2,
                        max_nfev=max(1, max_function_evaluations // 3),
                        initial_shapes=[lmom_shape_from_params(sr_initial)] if common else None)
    if method.startswith("SR-MWS-"):
        mode = method.replace("SR-MWS-", "")
        weighting = "uniform" if mode == "unweighted" else mode
        # SR segmented initialisation; explicitly no slope-ratio exclusion.
        return fit_cdf_ls(x, weighting=weighting, initial_strategy="sr_single",
                          seed=replicate_seed, starts=1,
                          max_nfev=min(sr_max_nfev, max(1, max_function_evaluations // 2)))
    raise ValueError(f"Unknown method: {method}")


def result_row(scenario, n, rep, method, x, truth, true_q, replicate_seed, api, sr_max_nfev=900,
               initialization="standard", sr_initial=None, tcev_protocol="reference_weibull",
               max_function_evaluations=500):
    started = time.perf_counter()
    base = dict(scenario=scenario, n=int(n), replicate=int(rep), method=method,
                seed=int(replicate_seed), sample_min=float(np.min(x)),
                sample_max=float(np.max(x)), sample_mean=float(np.mean(x)))
    try:
        fit = fit_one(method, x.copy(), replicate_seed, api, sr_max_nfev=sr_max_nfev,
                      initialization=initialization, sr_initial=sr_initial,
                      tcev_protocol=tcev_protocol,
                      max_function_evaluations=max_function_evaluations)
        params = np.asarray(fit.params, dtype=float)
        usable = bool(getattr(fit, "usable", getattr(fit, "success", False)))
        row = dict(base, success=bool(getattr(fit, "success", False)), usable=usable,
                   status=str(getattr(fit, "status", "unknown")),
                   runtime_seconds=float(time.perf_counter() - started),
                   boundary=bool(getattr(fit, "boundary", False)),
                   evaluations=float(getattr(fit, "evaluations", np.nan)),
                   iterations=float(getattr(fit, "iterations", np.nan)),
                   scipy_nfev=float(getattr(fit, "starts", [{}])[0].get("scipy_nfev", np.nan))
                   if getattr(fit, "starts", None) else np.nan)
        if usable:
            p = component_match(params, truth)
            row.update(alpha1_hat=p[0], beta1_hat=p[1], alpha2_hat=p[2], beta2_hat=p[3])
            for name, estimate, target in zip(("alpha1", "beta1", "alpha2", "beta2"), p, truth):
                row[f"{name}_error"] = float(estimate - target)
            # Parameters are evaluated after fit; truth has never entered fitting.
            _, _, _, _, ppf, *_ = api
            estimate_q = ppf(1 - 1 / PERIODS, p)
            for period, estimate, target in zip(PERIODS.astype(int), estimate_q, true_q):
                row[f"Q{period}_hat"] = float(estimate)
                row[f"Q{period}_relative_error"] = float((estimate - target) / target)
        return row
    except Exception as exc:  # all failures are data, not silently discarded
        return dict(base, success=False, usable=False, status=f"exception: {type(exc).__name__}: {exc}",
                    runtime_seconds=float(time.perf_counter() - started), boundary=False,
                    evaluations=np.nan, iterations=np.nan, scipy_nfev=np.nan)


def worker_init():
    global WORKER_API
    WORKER_API = import_estimators()


def run_one_sample(task):
    """One pre-generated sample, sent unchanged to every method."""
    scenario, n, rep, x, truth, true_q, fit_seed, methods, sr_max_nfev, initialization, tcev_protocol, max_function_evaluations = task
    api = WORKER_API if WORKER_API is not None else import_estimators()
    try:
        sr_initial = sr_initial_from_sample(x, api) if initialization == "sr_common" else None
    except Exception:
        sr_initial = None
    return [result_row(scenario, n, rep, method, x, truth, true_q, fit_seed, api, sr_max_nfev=sr_max_nfev,
                       tcev_protocol=tcev_protocol,
                       max_function_evaluations=max_function_evaluations)
        if initialization == "standard" else
        result_row(scenario, n, rep, method, x, truth, true_q, fit_seed, api,
                   sr_max_nfev=sr_max_nfev, initialization=initialization, sr_initial=sr_initial,
                       tcev_protocol=tcev_protocol,
                       max_function_evaluations=max_function_evaluations)
        for method in methods]


def summaries(attempts, truths, repetitions):
    params = ("alpha1", "beta1", "alpha2", "beta2")
    rows, return_rows = [], []
    for (scenario, n, method), group in attempts.groupby(["scenario", "n", "method"], sort=True):
        ok = group[group.usable]
        base = dict(scenario=scenario, n=int(n), method=method, attempted=int(len(group)),
                    usable_fits=int(len(ok)), failure_rate=float(1 - len(ok) / len(group)),
                    median_runtime_seconds=float(group.runtime_seconds.median()))
        for name in params:
            error = ok.get(f"{name}_error", pd.Series(dtype=float)).dropna()
            base[f"{name}_bias"] = float(error.mean()) if len(error) else np.nan
            base[f"{name}_rmse"] = float(np.sqrt(np.mean(error ** 2))) if len(error) else np.nan
        rows.append(base)
        for period in PERIODS.astype(int):
            err = ok.get(f"Q{period}_relative_error", pd.Series(dtype=float)).dropna()
            return_rows.append(dict(**base, return_period=int(period),
                                    relative_bias=float(err.mean()) if len(err) else np.nan,
                                    relative_rmse=float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan,
                                    q025=float(err.quantile(.025)) if len(err) else np.nan,
                                    q50=float(err.quantile(.5)) if len(err) else np.nan,
                                    q975=float(err.quantile(.975)) if len(err) else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(return_rows)


def scenario_table(api, truths):
    ppf = api[4]
    rows = []
    for name, p in truths.items():
        q = ppf(1 - 1 / PERIODS, p)
        theta1, theta2 = 1 / p[0], 1 / p[2]
        row = dict(scenario=name, alpha1=p[0], beta1=p[1], alpha2=p[2], beta2=p[3],
                   theta1=theta1, theta2=theta2, tail_scale_ratio=theta2 / theta1,
                   standardized_location_separation=(p[1] - p[3]) / theta1)
        row.update({f"Q{int(t)}_true": float(v) for t, v in zip(PERIODS, q)})
        rows.append(row)
    return pd.DataFrame(rows)


def figures(parameter_summary, return_summary, out, methods, scenarios):
    # Figure 11: Q100 relative RMSE, keeping scenario/N separate.
    q100 = return_summary[return_summary.return_period == 100].copy()
    methods = list(methods)
    fig, axes = plt.subplots(1, len(scenarios), figsize=(6 * len(scenarios), 7), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, scenario in zip(axes, scenarios):
        pivot = q100[q100.scenario == scenario].pivot(index="method", columns="n", values="relative_rmse").reindex(methods)
        image = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_title(f"{scenario}: Q100 relative RMSE")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(v) for v in pivot.columns])
        ax.set_xlabel("Sample size")
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(methods, fontsize=8)
        for i in range(len(methods)):
            for j in range(len(pivot.columns)):
                value = pivot.iloc[i, j]
                ax.text(j, i, "—" if not np.isfinite(value) else f"{value:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if np.isfinite(value) and value > np.nanmedian(pivot.to_numpy()) else "black")
        fig.colorbar(image, ax=ax, fraction=.046, pad=.04)
    fig.suptitle("Known-truth TCEV simulations: Q100 relative RMSE (usable fits only)", y=.98)
    fig.tight_layout()
    fig.savefig(out / "Figure_11_Q100_relative_RMSE_by_scenario_and_n.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # Figure 12: failure rate by method/scenario/N.
    fig, axes = plt.subplots(1, len(scenarios), figsize=(6 * len(scenarios), 7), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, scenario in zip(axes, scenarios):
        pivot = parameter_summary[parameter_summary.scenario == scenario].pivot(index="method", columns="n", values="failure_rate").reindex(methods)
        image = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="magma_r", vmin=0, vmax=1)
        ax.set_title(f"{scenario}: failure rate")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(v) for v in pivot.columns])
        ax.set_xlabel("Sample size")
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(methods, fontsize=8)
        for i in range(len(methods)):
            for j in range(len(pivot.columns)):
                value = pivot.iloc[i, j]
                ax.text(j, i, f"{value:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if value > .5 else "black")
        fig.colorbar(image, ax=ax, fraction=.046, pad=.04)
    fig.suptitle("Known-truth TCEV simulations: numerical failure rate", y=.98)
    fig.tight_layout()
    fig.savefig(out / "Figure_12_failure_rate_by_scenario_and_n.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--output", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--replicate-start", type=int, default=0,
                        help="First replicate label; enables disjoint, mergeable batches")
    parser.add_argument("--scenario-set", choices=tuple(SCENARIO_SETS), default="legacy_case_derived_v1")
    parser.add_argument("--method-set", choices=("all", "revision", "sr_only"), default="all")
    parser.add_argument("--sr-max-nfev", type=int, default=900,
                        help="Per-SR-initial-point least-squares function-evaluation cap")
    parser.add_argument("--initialization", choices=("standard", "sr_common"), default="standard",
                        help="standard method-specific starts, or SR segmented start mapped into all methods")
    parser.add_argument("--tcev-protocol", choices=("reference_weibull", "automated_quantile"),
                        default="reference_weibull",
                        help="IML/MOF starts and numerical workflow: reference Weibull-anchor reconstruction or prior quantile automation")
    parser.add_argument("--max-function-evaluations", type=int, default=500,
                        help="Common per-sample objective/residual-evaluation budget for every method")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    if args.replicate_start < 0:
        parser.error("--replicate-start must be non-negative")
    if args.sr_max_nfev < 1:
        parser.error("--sr-max-nfev must be positive")
    if args.max_function_evaluations < 3:
        parser.error("--max-function-evaluations must be at least 3")
    if args.initialization == "sr_common" and args.tcev_protocol == "reference_weibull":
        parser.error("sr_common is a separate common-start sensitivity analysis; use --tcev-protocol automated_quantile")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.workers < 1:
        parser.error("--workers must be positive")
    api = import_estimators()
    _, _, _, rvs, ppf, *_ = api
    selected_scenarios = SCENARIO_SETS[args.scenario_set]
    methods = ALL_METHODS if args.method_set == "all" else (REVISION_METHODS if args.method_set == "revision" else SR_ONLY_METHODS)
    truths = {name: p.copy() for name, p in selected_scenarios.items()}
    true_q = {name: ppf(1 - 1 / PERIODS, p) for name, p in truths.items()}
    tasks = []
    for si, (scenario, truth) in enumerate(truths.items()):
        for n in SIZES:
            for offset in range(args.repetitions):
                # Independent, deterministic streams allow batches to be merged without
                # changing or reusing any simulated sample.
                rep = args.replicate_start + offset
                sample_rng = np.random.default_rng(np.random.SeedSequence([args.seed, si, n, rep]))
                x = rvs(truth, n, sample_rng)
                fit_seed = int(args.seed + si * 10_000_000 + n * 10_000 + rep)
                tasks.append((scenario, n, rep, x, truth, true_q[scenario], fit_seed, methods,
                              args.sr_max_nfev, args.initialization, args.tcev_protocol,
                              args.max_function_evaluations))
    rows = []
    total = len(truths) * len(SIZES) * args.repetitions
    done = 0
    if args.workers == 1:
        iterator = map(run_one_sample, tasks)
    else:
        pool = mp.Pool(processes=args.workers, initializer=worker_init)
        iterator = pool.imap_unordered(run_one_sample, tasks, chunksize=1)
    try:
        for task_rows in iterator:
            rows.extend(task_rows)
            done += 1
            if done % 10 == 0 or done == total:
                pd.DataFrame(rows).to_csv(out / "replicate_attempts_partial.csv", index=False, encoding="utf-8-sig")
                print(f"completed samples {done}/{total}", flush=True)
    finally:
        if args.workers != 1:
            pool.close()
            pool.join()
    attempts = pd.DataFrame(rows)
    parameter_summary, return_summary = summaries(attempts, truths, args.repetitions)
    attempts.to_csv(out / "replicate_attempts.csv", index=False, encoding="utf-8-sig")
    parameter_summary.to_csv(out / "parameter_recovery_summary.csv", index=False, encoding="utf-8-sig")
    return_summary.to_csv(out / "return_level_summary.csv", index=False, encoding="utf-8-sig")
    scenario_table(api, truths).to_csv(out / "simulation_scenarios_and_true_return_levels.csv", index=False, encoding="utf-8-sig")
    figures(parameter_summary, return_summary, out, methods, tuple(truths))
    manifest = dict(seed=args.seed, repetitions=args.repetitions, replicate_start=args.replicate_start,
                    sample_seed_scheme="SeedSequence([seed, scenario_index, n, replicate])",
                    sample_sizes=list(SIZES),
                    return_periods=PERIODS.astype(int).tolist(), methods=list(methods),
                    scenarios={name: values.tolist() for name, values in truths.items()},
                    parameter_order="alpha1,beta1,alpha2,beta2",
                    scenario_set=args.scenario_set, source=SCENARIO_SOURCES[args.scenario_set],
                    factorial_design=(
                        "theta2/theta1 in {2,4}; (epsilon1-epsilon2)/theta1 in {0,2}; "
                        "epsilon1=100 and theta1=20" if args.scenario_set == "method_independent_factorial_v1" else None
                    ),
                    truth_used_during_fitting=False, sr_slope_ratio_screen=False,
                    sr_603010_score_selection=False,
                    common_max_function_evaluations=args.max_function_evaluations,
                    IML_max_iterations=args.max_function_evaluations,
                    IML_max_evaluations=args.max_function_evaluations,
                    MOF_max_evaluations=args.max_function_evaluations,
                    Lmoments_starts=2,
                    Lmoments_per_run_nfev=args.max_function_evaluations // 3,
                    SR_max_nfev=min(args.sr_max_nfev, args.max_function_evaluations // 2),
                    initialization=args.initialization, tcev_protocol=args.tcev_protocol,
                    python=platform.python_version(),
                    numpy=np.__version__, scipy=scipy.__version__, workers=args.workers)
    (out / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(parameter_summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
