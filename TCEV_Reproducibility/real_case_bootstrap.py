# -*- coding: utf-8 -*-
"""Refit all ten manuscript cases and quantify sampling uncertainty.

Observed annual maxima have no known population return level.  This analysis
therefore reports fitted return levels and non-parametric bootstrap intervals,
not accuracy against an unknown real-world truth.  Cases 7--8 are sourced
only from linearDemo.csv; Cases 1--6 and 9--10 are sourced only from
EightCasesRawData.csv.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gumbel_r

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tcev_benchmark_v4"))
from estimators import cdf, fit_iml_reference_stabilized, fit_mof_literature, ppf  # noqa: E402
from hybrid_sr_mws import fit_hybrid_sr_mws  # noqa: E402

PRIMARY_SOURCE = ROOT / "data" / "EightCasesRawData.csv"
LINEAR_SOURCE = ROOT / "data" / "linearDemo.csv"
PERIODS = np.array([5, 10, 20, 50, 100, 200.0])
CASE_LABELS = {
    1: "Case 1", 2: "Case 2", 3: "Case 3", 4: "Case 4", 5: "Case 5",
    6: "Case 6", 7: "Case 7 (Espumoso)", 8: "Case 8 (Passo Bela Vista)",
    9: "Case 9", 10: "Case 10",
}


def load_cases() -> dict[int, np.ndarray]:
    primary = pd.read_csv(PRIMARY_SOURCE)
    linear = pd.read_csv(LINEAR_SOURCE, header=None)
    cases = {case: primary[str(case)].dropna().to_numpy(float) for case in range(1, 7)}
    cases[7] = linear.iloc[:, 0].dropna().to_numpy(float)
    cases[8] = linear.iloc[:, 1].dropna().to_numpy(float)
    cases[9] = primary["7"].dropna().to_numpy(float)
    cases[10] = primary["8"].dropna().to_numpy(float)
    return cases


def read_frozen_configuration(path: Path) -> tuple[str, float]:
    settings = dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)
    return settings["weighting"].strip(), float(settings["lambda"])


def fit_tcev(method: str, x: np.ndarray, weighting: str, lam: float, budget: int) -> dict:
    if method == "TCEV-IML":
        fit = fit_iml_reference_stabilized(x, max_iter=budget, max_evals=budget)
        if not fit.usable:
            raise RuntimeError(fit.status)
        params, evaluations, status = fit.params, fit.evaluations, fit.status
    elif method == "TCEV-MOF":
        fit = fit_mof_literature(x, max_evals=budget)
        if not fit.usable:
            raise RuntimeError(fit.status)
        params, evaluations, status = fit.params, fit.evaluations, fit.status
    elif method == "SR-MWS-H":
        params, success, evaluations, objective = fit_hybrid_sr_mws(
            x, lam, weighting=weighting, maxiter=budget, maxfun=budget
        )
        if not success:
            raise RuntimeError("optimizer_not_converged")
        status = f"converged; objective={objective:.8g}"
    else:
        raise ValueError(method)
    levels = ppf(1 - 1 / PERIODS, params)
    return dict(usable=True, status=status, evaluations=evaluations,
                alpha1=params[0], beta1=params[1], alpha2=params[2], beta2=params[3],
                **{f"Q{int(period)}": value for period, value in zip(PERIODS, levels)})


def fit_case(case: int, replicate: int, x: np.ndarray, weighting: str, lam: float, budget: int) -> list[dict]:
    x = np.sort(np.asarray(x, dtype=float))
    rows = []
    methods = ["TCEV-IML", "TCEV-MOF", "SR-MWS-H"]
    if case in (7, 8):
        methods = ["Gumbel-MLE", *methods]
    for method in methods:
        base = dict(case=case, case_label=CASE_LABELS[case], replicate=replicate, method=method,
                    n=len(x), usable=False, evaluations=np.nan)
        try:
            if method == "Gumbel-MLE":
                loc, scale = gumbel_r.fit(x)
                qs = gumbel_r.ppf(1 - 1 / PERIODS, loc=loc, scale=scale)
                rows.append({**base, "usable": True, "status": "converged", "loc": loc, "scale": scale,
                             **{f"Q{int(period)}": value for period, value in zip(PERIODS, qs)}})
            else:
                rows.append({**base, **fit_tcev(method, x, weighting, lam, budget)})
        except Exception as exc:
            rows.append(dict(**base, status=f"exception_or_unusable:{type(exc).__name__}"))
    return rows


def worker(task: tuple) -> list[dict]:
    case, replicate, x, weighting, lam, budget, seed = task
    rng = np.random.default_rng(np.random.SeedSequence([seed, case, replicate]))
    sampled = rng.choice(x, size=len(x), replace=True)
    return fit_case(case, replicate, sampled, weighting, lam, budget)


def summarize(bootstrap: pd.DataFrame, original: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (case, method), group in bootstrap.groupby(["case", "method"], sort=True):
        usable = group[group.usable.astype(bool)]
        ref = original[(original.case == case) & (original.method == method)].iloc[0]
        row = dict(case=case, case_label=CASE_LABELS[case], method=method, n=int(ref.n),
                   attempted_fits=len(group), usable_fits=len(usable), failure_rate=1 - len(usable) / len(group))
        for period in PERIODS.astype(int):
            values = usable.get(f"Q{period}", pd.Series(dtype=float)).dropna().to_numpy(float)
            row[f"Q{period}_original"] = float(ref.get(f"Q{period}", np.nan))
            row[f"Q{period}_bootstrap_median"] = float(np.median(values)) if len(values) else np.nan
            row[f"Q{period}_CI95_lower"] = float(np.quantile(values, .025)) if len(values) else np.nan
            row[f"Q{period}_CI95_upper"] = float(np.quantile(values, .975)) if len(values) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def plot_cdf(cases: dict[int, np.ndarray], original: pd.DataFrame, weighting: str, lam: float, out: Path) -> None:
    colors = {"TCEV-IML": "#1f77b4", "TCEV-MOF": "#ff7f0e", "SR-MWS-H": "#2ca02c", "Gumbel-MLE": "#9467bd"}
    fig, axes = plt.subplots(5, 2, figsize=(12, 20), constrained_layout=True)
    for ax, case in zip(axes.flat, sorted(cases)):
        x = np.sort(cases[case]); probs = np.arange(1, len(x) + 1) / (len(x) + 1)
        ax.scatter(x, probs, c="black", s=12, label="Weibull positions", zorder=4)
        grid = np.linspace(x.min() - .05 * np.ptp(x), x.max() + .15 * np.ptp(x), 500)
        for _, row in original[original.case == case].iterrows():
            if not bool(row.usable):
                continue
            if row.method == "Gumbel-MLE":
                curve = gumbel_r.cdf(grid, loc=row["loc"], scale=row["scale"])
            else:
                curve = cdf(grid, np.array([row.alpha1, row.beta1, row.alpha2, row.beta2], dtype=float))
            label = row.method if row.method != "SR-MWS-H" else f"SR-MWS-H ({weighting}, λ={lam:.2f})"
            ax.plot(grid, curve, lw=1.7, label=label, color=colors[row.method])
        ax.set(title=f"{CASE_LABELS[case]} (n={len(x)})", xlabel="Annual maximum", ylabel="F(x)", ylim=(-.02, 1.02))
        ax.grid(alpha=.25); ax.legend(fontsize=7)
    fig.savefig(out / "Figure_real_cases_empirical_CDF_fits.png", dpi=250, bbox_inches="tight")
    fig.savefig(out / "Figure_real_cases_empirical_CDF_fits.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=1000)
    parser.add_argument("--replicate-start", type=int, default=0,
                        help="First bootstrap replicate; enables disjoint mergeable chunks")
    parser.add_argument("--budget", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    weighting, lam = read_frozen_configuration(args.configuration)
    cases = load_cases(); args.out.mkdir(parents=True, exist_ok=True)
    inventory = pd.DataFrame([dict(case=case, case_label=CASE_LABELS[case], n=len(x), source=str(LINEAR_SOURCE if case in (7, 8) else PRIMARY_SOURCE)) for case, x in cases.items()])
    inventory.to_csv(args.out / "real_case_data_inventory.csv", index=False, encoding="utf-8-sig")
    original_rows = [row for case, x in cases.items() for row in fit_case(case, -1, x, weighting, lam, args.budget)]
    tasks = [(case, rep, x, weighting, lam, args.budget, args.seed) for case, x in cases.items()
             for rep in range(args.replicate_start, args.replicate_start + args.repetitions)]
    rows = []
    with mp.Pool(args.workers) as pool:
        for index, result in enumerate(pool.imap_unordered(worker, tasks, chunksize=2), 1):
            rows.extend(result)
            if index % 100 == 0 or index == len(tasks):
                pd.DataFrame(rows).to_csv(args.out / "bootstrap_attempts_partial.csv", index=False, encoding="utf-8-sig")
                print(f"completed resamples {index}/{len(tasks)}", flush=True)
    bootstrap, original = pd.DataFrame(rows), pd.DataFrame(original_rows)
    summary = summarize(bootstrap, original)
    original.to_csv(args.out / "real_case_original_refits.csv", index=False, encoding="utf-8-sig")
    bootstrap.to_csv(args.out / "bootstrap_attempts.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.out / "bootstrap_return_level_intervals.csv", index=False, encoding="utf-8-sig")
    plot_cdf(cases, original, weighting, lam, args.out)
    print(summary[["case", "method", "n", "usable_fits", "failure_rate", "Q100_original", "Q100_CI95_lower", "Q100_CI95_upper"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
