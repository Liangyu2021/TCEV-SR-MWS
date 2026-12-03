# -*- coding: utf-8 -*-
"""Formal known-truth TCEV comparison using a pre-frozen SR-MWS-H configuration.

The four test populations, their samples, and all return levels are independent
of the configuration-training populations.  The script records every attempted
fit; return-level errors are calculated only after fitting and therefore the
generating parameters are never supplied to any estimator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tcev_benchmark_v4"))
from estimators import fit_iml_reference_stabilized, fit_mof_literature, ppf, rvs  # noqa: E402
from hybrid_sr_mws import fit_hybrid_sr_mws  # noqa: E402
from tcev_revision_simulation import METHOD_INDEPENDENT_FACTORIAL_SCENARIOS  # noqa: E402

SIZES = (30, 50, 100, 200)
PERIODS = np.array((10, 20, 50, 100), dtype=int)
METHODS = ("TCEV-IML", "TCEV-MOF", "SR-MWS-H")
COLORS = {"TCEV-IML": "#0072B2", "TCEV-MOF": "#E69F00", "SR-MWS-H": "#CC79A7"}


def read_configuration(path: Path) -> tuple[str, float, str]:
    """Read, validate, and retain the independently selected configuration."""
    text = path.read_text(encoding="utf-8")
    values = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    weighting = values.get("weighting")
    lam = float(values.get("lambda", "nan"))
    if weighting not in {"uniform", "linear", "quadratic", "exponential"}:
        raise ValueError("Frozen configuration does not contain a valid weighting function")
    if not np.isfinite(lam) or not 0 <= lam <= 1:
        raise ValueError("Frozen configuration does not contain a valid lambda")
    return weighting, lam, text


def fit_one(method: str, x: np.ndarray, budget: int, weighting: str, lam: float) -> tuple[np.ndarray, bool, int, float, str]:
    started = time.perf_counter()
    if method == "TCEV-IML":
        fit = fit_iml_reference_stabilized(x, max_iter=budget, max_evals=budget)
        params = np.asarray(fit.params, dtype=float)
        usable = bool(getattr(fit, "usable", getattr(fit, "success", False)))
        evaluations = getattr(fit, "evaluations", np.nan)
        status = str(getattr(fit, "status", "unknown"))
    elif method == "TCEV-MOF":
        fit = fit_mof_literature(x, max_evals=budget)
        params = np.asarray(fit.params, dtype=float)
        usable = bool(getattr(fit, "usable", getattr(fit, "success", False)))
        evaluations = getattr(fit, "evaluations", np.nan)
        status = str(getattr(fit, "status", "unknown"))
    elif method == "SR-MWS-H":
        params, usable, evaluations, _ = fit_hybrid_sr_mws(
            x, lam, weighting=weighting, maxiter=budget, maxfun=budget
        )
        params = np.asarray(params, dtype=float)
        status = "converged" if usable else "not_converged"
    else:
        raise ValueError(method)
    valid = params.shape == (4,) and np.all(np.isfinite(params)) and np.all(params[[0, 2]] > 0)
    evaluations = int(evaluations) if np.isfinite(evaluations) else -1
    return params, bool(usable and valid), evaluations, float(time.perf_counter() - started), status


def one_sample(task: tuple) -> list[dict]:
    scenario, scenario_index, n, rep, seed, budget, weighting, lam = task
    truth = METHOD_INDEPENDENT_FACTORIAL_SCENARIOS[scenario]
    rng = np.random.default_rng(np.random.SeedSequence([seed, scenario_index, n, rep]))
    x = rvs(truth, n, rng)
    truth_q = ppf(1 - 1 / PERIODS, truth)
    rows = []
    for method in METHODS:
        base = dict(scenario=scenario, n=int(n), replicate=int(rep), seed=int(seed),
                    budget=int(budget), method=method)
        try:
            params, usable, evaluations, seconds, status = fit_one(method, x, budget, weighting, lam)
            row = dict(**base, usable=usable, evaluations=evaluations,
                       runtime_seconds=seconds, status=status)
            if usable:
                estimate_q = ppf(1 - 1 / PERIODS, params)
                if np.all(np.isfinite(estimate_q)):
                    row.update(alpha1_hat=float(params[0]), beta1_hat=float(params[1]),
                               alpha2_hat=float(params[2]), beta2_hat=float(params[3]))
                    for period, estimate, target in zip(PERIODS, estimate_q, truth_q):
                        row[f"Q{period}_hat"] = float(estimate)
                        row[f"Q{period}_relative_error"] = float((estimate - target) / target)
                else:
                    row.update(usable=False, status="invalid_return_level")
            rows.append(row)
        except Exception as exc:
            rows.append(dict(**base, usable=False, evaluations=np.nan, runtime_seconds=np.nan,
                             status=f"exception:{type(exc).__name__}"))
    return rows


def rmse(values: pd.Series) -> float:
    values = values.dropna().to_numpy(float)
    return float(np.sqrt(np.mean(values ** 2))) if len(values) else np.nan


def metrics(attempts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (scenario, n, method), group in attempts.groupby(["scenario", "n", "method"], sort=True):
        usable = group[group.usable.astype(bool)]
        row = dict(scenario=scenario, n=int(n), method=method, attempted_fits=len(group),
                   usable_fits=len(usable), failure_rate=1 - len(usable) / len(group),
                   median_evaluations=float(usable.evaluations.replace(-1, np.nan).median()) if len(usable) else np.nan,
                   median_runtime_seconds=float(usable.runtime_seconds.median()) if len(usable) else np.nan)
        for period in PERIODS:
            err = usable.get(f"Q{period}_relative_error", pd.Series(dtype=float))
            row[f"Q{period}_RRMSE"] = rmse(err)
            row[f"Q{period}_RBias"] = float(err.dropna().mean()) if err.notna().any() else np.nan
        rows.append(row)
    by_cell = pd.DataFrame(rows)
    pooled = []
    for method, group in by_cell.groupby("method", sort=True):
        row = dict(method=method, scenario_n_cells=len(group),
                   attempted_fits=int(group.attempted_fits.sum()), usable_fits=int(group.usable_fits.sum()),
                   failure_rate=1 - group.usable_fits.sum() / group.attempted_fits.sum(),
                   maximum_cell_failure_rate=float(group.failure_rate.max()),
                   mean_cell_failure_rate=float(group.failure_rate.mean()),
                   median_evaluations=float(group.median_evaluations.median()),
                   median_runtime_seconds=float(group.median_runtime_seconds.median()))
        for period in PERIODS:
            values = group[f"Q{period}_RRMSE"]
            row[f"Q{period}_RRMSE_equal_cell_mean"] = float(values.mean()) if values.notna().all() else np.nan
        pooled.append(row)
    return by_cell, pd.DataFrame(pooled)


def common_success(attempts: pd.DataFrame) -> pd.DataFrame:
    keys = ["scenario", "n", "replicate"]
    h = attempts[attempts.method == "SR-MWS-H"].copy()
    rows = []
    for comparator in ("TCEV-IML", "TCEV-MOF"):
        other = attempts[attempts.method == comparator].copy()
        merged = h.merge(other, on=keys, suffixes=("_hybrid", "_other"), validate="one_to_one")
        for (scenario, n), cell in merged.groupby(["scenario", "n"], sort=True):
            ok = cell[cell.usable_hybrid.astype(bool) & cell.usable_other.astype(bool)]
            row = dict(scenario=scenario, n=int(n), comparator=comparator,
                       attempted_pairs=len(cell), common_success_fits=len(ok),
                       common_success_rate=len(ok) / len(cell))
            for period in PERIODS:
                row[f"SR_MWS_H_Q{period}_RRMSE"] = rmse(ok[f"Q{period}_relative_error_hybrid"])
                row[f"{comparator}_Q{period}_RRMSE"] = rmse(ok[f"Q{period}_relative_error_other"])
            rows.append(row)
    return pd.DataFrame(rows)


def plot(pooled: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.grid": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.65), constrained_layout=True)
    methods = list(pooled.method)
    x = np.arange(len(methods))
    colors = [COLORS[m] for m in methods]
    axes[0].bar(x, pooled.Q100_RRMSE_equal_cell_mean, color=colors, width=.62)
    axes[0].set(xticks=x, xticklabels=methods, ylabel="Q100 relative RMSE\n(equal-cell mean)")
    axes[1].bar(x, 100 * pooled.failure_rate, color=colors, width=.62)
    axes[1].set(xticks=x, xticklabels=methods, ylabel="Numerical failure rate (%)", ylim=(0, 100))
    for ax in axes:
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.tick_params(direction="out", length=3, width=.7, colors="#222222")
        ax.tick_params(axis="x", labelrotation=0, labelsize=7)
    fig.savefig(out / "Fig_formal_Q100_RRMSE_failure_rate.png", dpi=600, bbox_inches="tight")
    fig.savefig(out / "Fig_formal_Q100_RRMSE_failure_rate.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=200)
    parser.add_argument("--budget", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repetitions < 1 or args.budget < 3 or args.workers < 1:
        parser.error("repetitions, budget, and workers must be positive (budget >= 3)")
    weighting, lam, config_text = read_configuration(args.configuration)
    tasks = [(scenario, index, n, rep, args.seed, args.budget, weighting, lam)
             for index, scenario in enumerate(METHOD_INDEPENDENT_FACTORIAL_SCENARIOS)
             for n in SIZES for rep in range(args.repetitions)]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with mp.Pool(args.workers) as pool:
        for completed, result in enumerate(pool.imap_unordered(one_sample, tasks, chunksize=1), 1):
            rows.extend(result)
            if completed % 20 == 0 or completed == len(tasks):
                pd.DataFrame(rows).to_csv(args.out / "formal_attempts_partial.csv", index=False, encoding="utf-8-sig")
                print(f"completed samples {completed}/{len(tasks)}", flush=True)
    attempts = pd.DataFrame(rows)
    by_cell, pooled = metrics(attempts)
    paired = common_success(attempts)
    attempts.to_csv(args.out / "formal_simulation_attempts.csv", index=False, encoding="utf-8-sig")
    by_cell.to_csv(args.out / "formal_simulation_return_level_metrics_by_cell.csv", index=False, encoding="utf-8-sig")
    pooled.to_csv(args.out / "formal_simulation_pooled_equal_cell_metrics.csv", index=False, encoding="utf-8-sig")
    paired.to_csv(args.out / "formal_simulation_pairwise_common_success_metrics.csv", index=False, encoding="utf-8-sig")
    plot(pooled, args.out)
    manifest = dict(repetitions=args.repetitions, seed=args.seed, budget=args.budget, workers=args.workers,
                    sample_seed_scheme="SeedSequence([seed, scenario_index, n, replicate])",
                    sample_sizes=list(SIZES), return_periods=PERIODS.tolist(), methods=list(METHODS),
                    test_scenarios={k: v.tolist() for k, v in METHOD_INDEPENDENT_FACTORIAL_SCENARIOS.items()},
                    test_design="2 x 2 factorial, tail-scale ratio {2,4}, standardized separation {0,2}",
                    truth_used_during_fitting=False, frozen_weighting=weighting, frozen_lambda=lam,
                    frozen_configuration_path=str(args.configuration),
                    frozen_configuration_sha256=hashlib.sha256(config_text.encode("utf-8")).hexdigest(),
                    scoring="method-specific RRMSE uses usable fits and failure rate is reported separately; pairwise metrics use identical common-success samples")
    (args.out / "formal_simulation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pooled.sort_values("Q100_RRMSE_equal_cell_mean").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
