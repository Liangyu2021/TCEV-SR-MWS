# -*- coding: utf-8 -*-
"""Independent configuration training for SR-MWS-H.

This script never reuses the four formal test populations. It selects one
fixed (weighting, lambda) configuration by an equally weighted training score
over training populations, sample sizes, and Q10--Q100. Every attempted
optimisation, including failures, is retained.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tcev_benchmark_v4"))
from estimators import ppf, rvs  # noqa: E402
from hybrid_sr_mws import fit_hybrid_sr_mws  # noqa: E402


# These six populations are deliberately distinct from the 2 x 2 formal test
# design (test ratios 2/4 and separations 0/2).
TRAINING_SCENARIOS = {
    "TR1_ratio1p5_sep1": np.array([1 / 20, 100, 1 / 30, 80.0]),
    "TR2_ratio1p5_sep3": np.array([1 / 20, 100, 1 / 30, 40.0]),
    "TR3_ratio3_sep1": np.array([1 / 20, 100, 1 / 60, 80.0]),
    "TR4_ratio3_sep3": np.array([1 / 20, 100, 1 / 60, 40.0]),
    "TR5_ratio6_sep1": np.array([1 / 20, 100, 1 / 120, 80.0]),
    "TR6_ratio6_sep3": np.array([1 / 20, 100, 1 / 120, 40.0]),
}
SIZES = (30, 50, 100, 200)
PERIODS = np.array([10, 20, 50, 100], dtype=float)
WEIGHTS = ("uniform", "linear", "quadratic", "exponential")
LAMBDAS = (0.00, 0.25, 0.50, 0.75, 0.95)


def one_task(task: tuple) -> dict:
    scenario, scenario_index, n, replicate, weighting, lam, seed, budget = task
    truth = TRAINING_SCENARIOS[scenario]
    rng = np.random.default_rng(np.random.SeedSequence([seed, scenario_index, n, replicate]))
    x = rvs(truth, n, rng)
    row = dict(scenario=scenario, n=n, replicate=replicate, weighting=weighting,
               lambda_value=lam, usable=False, evaluations=np.nan)
    try:
        params, success, evaluations, objective = fit_hybrid_sr_mws(
            x, lam, weighting=weighting, maxiter=budget, maxfun=budget
        )
        row.update(usable=bool(success), evaluations=evaluations, objective=objective)
        if success:
            truth_q = ppf(1 - 1 / PERIODS, truth)
            fit_q = ppf(1 - 1 / PERIODS, params)
            for period, fitted, target in zip(PERIODS.astype(int), fit_q, truth_q):
                row[f"Q{period}_relative_error"] = float((fitted - target) / target)
    except Exception as exc:
        row["status"] = f"exception:{type(exc).__name__}"
    return row


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (weighting, lam), group in data.groupby(["weighting", "lambda_value"], sort=False):
        usable = group[group.usable.astype(bool)]
        row = dict(weighting=weighting, lambda_value=lam, attempted_fits=len(group),
                   usable_fits=len(usable), failure_rate=1 - len(usable) / len(group),
                   median_evaluations=float(usable.evaluations.median()) if len(usable) else np.nan)
        scores = []
        for period in PERIODS.astype(int):
            values = usable.get(f"Q{period}_relative_error", pd.Series(dtype=float)).dropna().to_numpy(float)
            rmse = float(np.sqrt(np.mean(values ** 2))) if len(values) else np.nan
            row[f"Q{period}_RRMSE"] = rmse
            row[f"Q{period}_RBias"] = float(np.mean(values)) if len(values) else np.nan
            scores.append(rmse)
        row["pooled_score_mean_Q10_Q100_RRMSE"] = float(np.nanmean(scores)) if np.isfinite(scores).any() else np.nan

        # The selection score gives equal weight to each independent training
        # population, sample size, and return period. It avoids allowing the
        # larger or more readily converged cells to dominate a pooled score.
        cell_scores = []
        cell_failure_rates = []
        for (_, _), cell in group.groupby(["scenario", "n"], sort=False):
            usable_cell = cell[cell.usable.astype(bool)]
            cell_failure_rates.append(1 - len(usable_cell) / len(cell))
            period_scores = []
            for period in PERIODS.astype(int):
                values = usable_cell.get(f"Q{period}_relative_error", pd.Series(dtype=float)).dropna().to_numpy(float)
                period_scores.append(float(np.sqrt(np.mean(values ** 2))) if len(values) else np.nan)
            cell_scores.append(float(np.mean(period_scores)) if np.isfinite(period_scores).all() else np.nan)
        row["selection_score_equal_cell_mean_RRMSE"] = float(np.mean(cell_scores)) if np.isfinite(cell_scores).all() else np.nan
        row["mean_cell_failure_rate"] = float(np.mean(cell_failure_rates))
        row["maximum_cell_failure_rate"] = float(np.max(cell_failure_rates))
        # A configuration must be stable in every population--sample-size
        # cell, rather than only after pooling easy and difficult cells.
        row["eligible_for_selection"] = bool(row["maximum_cell_failure_rate"] <= 0.05)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["selection_rank"] = np.nan
    eligible = summary[summary.eligible_for_selection].sort_values(
        ["selection_score_equal_cell_mean_RRMSE", "maximum_cell_failure_rate", "mean_cell_failure_rate"]
    )
    # A very restrictive numerical budget can leave no configuration below the
    # pre-specified 5% failure threshold.  Preserve that fact but still expose
    # a deterministic fallback rather than crashing or silently selecting one.
    if eligible.empty:
        eligible = summary.sort_values(
            ["maximum_cell_failure_rate", "mean_cell_failure_rate", "selection_score_equal_cell_mean_RRMSE"]
        )
    summary.loc[eligible.index, "selection_rank"] = np.arange(1, len(eligible) + 1)
    return summary.sort_values(
        ["eligible_for_selection", "selection_score_equal_cell_mean_RRMSE", "maximum_cell_failure_rate"],
        ascending=[False, True, True],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=200)
    parser.add_argument("--replicate-start", type=int, default=0,
                        help="First replicate index; enables disjoint mergeable chunks")
    parser.add_argument("--budget", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repetitions < 1 or args.budget < 3 or args.workers < 1:
        parser.error("repetitions, budget, and workers must be positive (budget >= 3)")
    tasks = [
        (scenario, si, n, rep, weighting, lam, args.seed, args.budget)
        for si, scenario in enumerate(TRAINING_SCENARIOS)
        for n in SIZES for rep in range(args.replicate_start, args.replicate_start + args.repetitions)
        for weighting in WEIGHTS for lam in LAMBDAS
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with mp.Pool(args.workers) as pool:
        for index, row in enumerate(pool.imap_unordered(one_task, tasks, chunksize=4), 1):
            rows.append(row)
            if index % 500 == 0 or index == len(tasks):
                pd.DataFrame(rows).to_csv(args.out / "training_attempts_partial.csv", index=False, encoding="utf-8-sig")
                print(f"completed fits {index}/{len(tasks)}", flush=True)
    attempts = pd.DataFrame(rows)
    summary = summarize(attempts)
    attempts.to_csv(args.out / "training_attempts.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.out / "configuration_selection_summary.csv", index=False, encoding="utf-8-sig")
    winner = summary[summary.selection_rank == 1].iloc[0]
    (args.out / "frozen_configuration.txt").write_text(
        "SR-MWS-H configuration selected solely from independent training populations\n"
        f"weighting={winner.weighting}\n"
        f"lambda={winner.lambda_value:.2f}\n"
        f"training metric=equal-cell mean Q10/Q20/Q50/Q100 RRMSE\n"
        f"score={winner.selection_score_equal_cell_mean_RRMSE:.8f}\n"
        f"maximum cell failure rate={winner.maximum_cell_failure_rate:.4%}\n"
        f"pooled failure rate={winner.failure_rate:.4%}\n"
        f"budget={args.budget}; repetitions={args.repetitions}\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
