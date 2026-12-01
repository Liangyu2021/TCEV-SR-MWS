# -*- coding: utf-8 -*-
"""Compute empirical-CDF fit diagnostics for the finalized known-truth test."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tcev_benchmark_v4"))
from estimators import cdf, rvs  # noqa: E402
from tcev_revision_simulation import SCENARIO_SETS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    attempts = pd.read_csv(args.attempts)
    truths = SCENARIO_SETS["method_independent_factorial_v1"]
    index = {name: i for i, name in enumerate(truths)}
    rows = []
    for row in attempts[attempts.usable.astype(bool)].itertuples(index=False):
        params = np.array([row.alpha1_hat, row.beta1_hat, row.alpha2_hat, row.beta2_hat], dtype=float)
        if not np.all(np.isfinite(params)):
            continue
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, index[row.scenario], int(row.n), int(row.replicate)]))
        x = np.sort(rvs(truths[row.scenario], int(row.n), rng))
        empirical = np.arange(1, len(x) + 1) / (len(x) + 1)
        residual = cdf(x, params) - empirical
        tail = empirical >= .8
        rows.append(dict(scenario=row.scenario, n=int(row.n), replicate=int(row.replicate), method=row.method,
                         empirical_CDF_RMSE=float(np.sqrt(np.mean(residual**2))),
                         tail_empirical_CDF_RMSE=float(np.sqrt(np.mean(residual[tail]**2)))))
    values = pd.DataFrame(rows)
    summary = values.groupby(["scenario", "n", "method"], as_index=False).agg(
        usable_fits=("empirical_CDF_RMSE", "size"),
        empirical_CDF_RMSE=("empirical_CDF_RMSE", "mean"),
        tail_empirical_CDF_RMSE=("tail_empirical_CDF_RMSE", "mean"),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    values.to_csv(args.out / "formal_empirical_CDF_fit_by_replicate.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.out / "formal_empirical_CDF_fit_summary.csv", index=False, encoding="utf-8-sig")
    pooled = summary.groupby("method", as_index=False).agg(
        mean_empirical_CDF_RMSE=("empirical_CDF_RMSE", "mean"),
        mean_tail_empirical_CDF_RMSE=("tail_empirical_CDF_RMSE", "mean"),
    )
    pooled.to_csv(args.out / "formal_empirical_CDF_fit_pooled_descriptive.csv", index=False, encoding="utf-8-sig")
    print(pooled.sort_values("mean_tail_empirical_CDF_RMSE").to_string(index=False))


if __name__ == "__main__":
    main()
