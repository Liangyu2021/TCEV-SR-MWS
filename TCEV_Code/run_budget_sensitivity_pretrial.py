# -*- coding: utf-8 -*-
"""Independent small-sample computational-budget pretrial for the HESS revision.

The pretrial uses the four method-independent TCEV populations and identical
samples for every method and budget. It is deliberately not a configuration-
selection exercise: its sole purpose is to identify whether 500 evaluations
artificially truncates numerical convergence before the B=200 configuration
training is run.
"""
from __future__ import annotations

import argparse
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

BUDGETS = (500, 1000, 3000)
SIZES = (30, 50, 100, 200)
PERIODS = np.array((10, 20, 50, 100), dtype=float)
METHODS = ("TCEV-IML", "TCEV-MOF", "SR-MWS-H")
METHOD_LABELS = {"TCEV-IML": "TCEV-IML", "TCEV-MOF": "TCEV-MOF", "SR-MWS-H": "SR-MWS-H"}
COLORS = {"TCEV-IML": "#0072B2", "TCEV-MOF": "#E69F00", "SR-MWS-H": "#CC79A7"}


def read_configuration(path: Path) -> tuple[str, float]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    weighting = values.get("weighting")
    lam = float(values.get("lambda", "nan"))
    if weighting not in {"uniform", "linear", "quadratic", "exponential"}:
        raise ValueError("Frozen configuration does not contain a valid weighting function")
    if not np.isfinite(lam) or not 0 <= lam <= 1:
        raise ValueError("Frozen configuration does not contain a valid lambda")
    return weighting, lam


def fit_one(method: str, x: np.ndarray, budget: int, weighting: str, lam: float) -> tuple[np.ndarray, bool, float, int, str]:
    """Fit one estimator while retaining only disclosed method-specific stopping rules."""
    started = time.perf_counter()
    if method == "TCEV-IML":
        fit = fit_iml_reference_stabilized(x, max_iter=budget, max_evals=budget)
        params = np.asarray(fit.params, dtype=float)
        usable = bool(getattr(fit, "usable", getattr(fit, "success", False)))
        evaluations = int(getattr(fit, "evaluations", np.nan)) if np.isfinite(getattr(fit, "evaluations", np.nan)) else -1
        status = str(getattr(fit, "status", "unknown"))
    elif method == "TCEV-MOF":
        fit = fit_mof_literature(x, max_evals=budget)
        params = np.asarray(fit.params, dtype=float)
        usable = bool(getattr(fit, "usable", getattr(fit, "success", False)))
        evaluations = int(getattr(fit, "evaluations", np.nan)) if np.isfinite(getattr(fit, "evaluations", np.nan)) else -1
        status = str(getattr(fit, "status", "unknown"))
    elif method == "SR-MWS-H":
        params, usable, evaluations, _ = fit_hybrid_sr_mws(
            x, lam, weighting=weighting, maxiter=budget, maxfun=budget
        )
        params = np.asarray(params, dtype=float)
        usable = bool(usable)
        evaluations = int(evaluations)
        status = "converged" if usable else "not_converged"
    else:
        raise ValueError(method)
    valid = params.shape == (4,) and np.all(np.isfinite(params)) and np.all(params[[0, 2]] > 0)
    return params, bool(usable and valid), time.perf_counter() - started, evaluations, status


def one_sample(task: tuple) -> list[dict]:
    scenario, scenario_index, n, rep, seed, weighting, lam = task
    truth = METHOD_INDEPENDENT_FACTORIAL_SCENARIOS[scenario]
    rng = np.random.default_rng(np.random.SeedSequence([seed, scenario_index, n, rep]))
    x = rvs(truth, n, rng)
    truth_q100 = float(ppf(0.99, truth))
    rows = []
    for budget in BUDGETS:
        for method in METHODS:
            base = dict(scenario=scenario, n=int(n), replicate=int(rep), seed=int(seed), budget=int(budget), method=method)
            try:
                params, usable, seconds, evaluations, status = fit_one(method, x, budget, weighting, lam)
                row = dict(**base, usable=usable, runtime_seconds=float(seconds), evaluations=evaluations, status=status)
                if usable:
                    estimate = float(ppf(0.99, params))
                    if np.isfinite(estimate):
                        row["Q100_relative_error"] = (estimate - truth_q100) / truth_q100
                    else:
                        row.update(usable=False, status="invalid_Q100")
                rows.append(row)
            except Exception as exc:
                rows.append(dict(**base, usable=False, runtime_seconds=np.nan, evaluations=np.nan,
                                 status=f"exception:{type(exc).__name__}"))
    return rows


def summarize(attempts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (budget, method), group in attempts.groupby(["budget", "method"], sort=True):
        cell_rmses, cell_fr = [], []
        for (_, _), cell in group.groupby(["scenario", "n"], sort=True):
            usable = cell[cell.usable.astype(bool)]
            values = usable.get("Q100_relative_error", pd.Series(dtype=float)).dropna().to_numpy(float)
            cell_rmses.append(float(np.sqrt(np.mean(values ** 2))) if len(values) else np.nan)
            cell_fr.append(1 - len(usable) / len(cell))
        usable = group[group.usable.astype(bool)]
        errors = usable.get("Q100_relative_error", pd.Series(dtype=float)).dropna().to_numpy(float)
        rows.append(dict(
            budget=int(budget), method=method, attempted_fits=int(len(group)), usable_fits=int(len(usable)),
            failure_rate=float(1 - len(usable) / len(group)),
            Q100_RRMSE_pooled=float(np.sqrt(np.mean(errors ** 2))) if len(errors) else np.nan,
            Q100_RRMSE_equal_cell_mean=float(np.mean(cell_rmses)) if np.isfinite(cell_rmses).all() else np.nan,
            cells_with_no_usable_fit=int(np.sum(~np.isfinite(cell_rmses))),
            maximum_cell_failure_rate=float(np.max(cell_fr)),
            median_evaluations=float(usable.evaluations.replace(-1, np.nan).median()) if len(usable) else np.nan,
            median_runtime_seconds=float(usable.runtime_seconds.median()) if len(usable) else np.nan,
        ))
    return pd.DataFrame(rows).sort_values(["method", "budget"])


def plot(summary: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.grid": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.75), constrained_layout=True)
    for method in METHODS:
        d = summary[summary.method == method].sort_values("budget")
        label = METHOD_LABELS[method]
        axes[0].plot(d.budget, d.Q100_RRMSE_equal_cell_mean, marker="o", ms=4, lw=1.5,
                     color=COLORS[method], label=label)
        axes[1].plot(d.budget, 100 * d.failure_rate, marker="o", ms=4, lw=1.5,
                     color=COLORS[method], label=label)
        # If a scenario--sample-size cell has no usable fit, the corresponding
        # equal-cell accuracy estimate is undefined, not zero.
        missing = d[~np.isfinite(d.Q100_RRMSE_equal_cell_mean)]
        for _, row in missing.iterrows():
            axes[0].annotate("n/a", (row.budget, 0.115), xytext=(0, 2),
                             textcoords="offset points", ha="center", va="bottom",
                             fontsize=6.5, color=COLORS[method])
    axes[0].set(xlabel="Evaluation/update budget, K", ylabel="Q100 relative RMSE\n(equal-cell mean)", xticks=BUDGETS)
    axes[0].set_ylim(0.112, 0.212)
    axes[1].set(xlabel="Evaluation/update budget, K", ylabel="Numerical failure rate (%)", xticks=BUDGETS, ylim=(-2, 102))
    for ax in axes:
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.tick_params(direction="out", length=3, width=.7, colors="#222222")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3,
               loc="upper center", bbox_to_anchor=(0.5, 1.06), fontsize=7)
    fig.savefig(out / "Fig_budget_sensitivity_Q100_RRMSE_failure_rate.png", dpi=600, bbox_inches="tight")
    fig.savefig(out / "Fig_budget_sensitivity_Q100_RRMSE_failure_rate.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--configuration", type=Path, required=True,
                        help="Frozen SR-MWS-H configuration from independent training")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repetitions < 1 or args.workers < 1:
        parser.error("repetitions and workers must be positive")
    weighting, lam = read_configuration(args.configuration)
    tasks = [(scenario, i, n, rep, args.seed, weighting, lam)
             for i, scenario in enumerate(METHOD_INDEPENDENT_FACTORIAL_SCENARIOS)
             for n in SIZES for rep in range(args.repetitions)]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with mp.Pool(args.workers) as pool:
        for completed, result in enumerate(pool.imap_unordered(one_sample, tasks, chunksize=1), 1):
            rows.extend(result)
            if completed % 20 == 0 or completed == len(tasks):
                pd.DataFrame(rows).to_csv(args.out / "budget_pretrial_attempts_partial.csv", index=False, encoding="utf-8-sig")
                print(f"completed samples {completed}/{len(tasks)}", flush=True)
    attempts = pd.DataFrame(rows)
    summary = summarize(attempts)
    attempts.to_csv(args.out / "budget_pretrial_attempts.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.out / "budget_pretrial_summary.csv", index=False, encoding="utf-8-sig")
    plot(summary, args.out)
    manifest = dict(repetitions=args.repetitions, seed=args.seed, budgets=list(BUDGETS),
                    sample_sizes=list(SIZES), methods=list(METHODS),
                    hybrid_configuration=f"{weighting} weighting; lambda={lam:.2f}",
                    configuration_path=str(args.configuration), purpose="budget pretrial only")
    (args.out / "budget_pretrial_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
