# -*- coding: utf-8 -*-
"""Combine the frozen SR-MWS-H test with the formal B=200 benchmark run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import tcev_revision_simulation as sim

PERIODS = (10, 20, 50, 100, 200)
HYBRID_NAME = "SR-MWS-H (quadratic, lambda=0.75)"


def return_metrics(data: pd.DataFrame, label: str) -> list[dict]:
    rows = []
    for (scenario, n, method), group in data.groupby(["scenario", "n", "method"], sort=True):
        usable = group[group.usable.astype(bool)]
        row = dict(scope=label, scenario=scenario, n=int(n), method=method,
                   attempted=int(len(group)), usable_fits=int(len(usable)),
                   failure_rate=1 - len(usable) / len(group))
        for period in PERIODS:
            values = usable[f"Q{period}_relative_error"].dropna().to_numpy(float)
            row[f"Q{period}_RBias"] = float(np.mean(values)) if len(values) else np.nan
            row[f"Q{period}_RRMSE"] = float(np.sqrt(np.mean(values**2))) if len(values) else np.nan
        rows.append(row)
    return rows


def pairwise_hybrid_metrics(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base_methods = [method for method in data.method.unique() if method != HYBRID_NAME]
    keys = ["scenario", "n", "replicate"]
    hybrid = data[data.method == HYBRID_NAME][keys + ["usable", *[f"Q{p}_relative_error" for p in PERIODS]]]
    for method in sorted(base_methods):
        other = data[data.method == method][keys + ["usable", *[f"Q{p}_relative_error" for p in PERIODS]]]
        merged = hybrid.merge(other, on=keys, suffixes=("_hybrid", "_other"), validate="one_to_one")
        for (scenario, n), cell in merged.groupby(["scenario", "n"]):
            common = cell[cell.usable_hybrid.astype(bool) & cell.usable_other.astype(bool)]
            row = dict(scenario=scenario, n=int(n), comparator=method,
                       attempted=int(len(cell)), common_usable_replicates=int(len(common)),
                       common_success_rate=len(common)/len(cell))
            for period in PERIODS:
                for side, suffix in (("SR-MWS-H", "hybrid"), (method, "other")):
                    values = common[f"Q{period}_relative_error_{suffix}"].dropna().to_numpy(float)
                    row[f"{side}_Q{period}_RRMSE"] = float(np.sqrt(np.mean(values**2))) if len(values) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--hybrid-chunks", type=Path, required=True,
                        help="One hybrid CSV or a directory of disjoint hybrid CSV chunks")
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-repetitions", type=int, default=200)
    args = parser.parse_args()
    base = pd.read_csv(args.base / "replicate_attempts.csv")
    hybrid_files = ([args.hybrid_chunks] if args.hybrid_chunks.is_file()
                    else sorted(args.hybrid_chunks.glob("*.csv")))
    if not hybrid_files:
        raise SystemExit("No hybrid CSV file was found")
    hybrid = pd.concat([pd.read_csv(file) for file in hybrid_files], ignore_index=True)
    keys = ["scenario", "n", "replicate"]
    if hybrid.duplicated(keys).any():
        raise SystemExit("Duplicate Hybrid sample keys")
    hybrid_counts = hybrid.groupby(["scenario", "n"]).replicate.nunique()
    if not (hybrid_counts == args.expected_repetitions).all():
        raise SystemExit("Hybrid results do not contain the requested number of replicates in every scenario/n cell")
    expected = base[keys].drop_duplicates().sort_values(keys).reset_index(drop=True)
    if not hybrid[keys].sort_values(keys).reset_index(drop=True).equals(expected):
        raise SystemExit("Hybrid samples do not exactly match base samples")
    hybrid["method"] = HYBRID_NAME
    hybrid["success"] = hybrid.usable.astype(bool)
    hybrid["status"] = np.where(hybrid.usable.astype(bool), "converged", "not_converged")
    for period in PERIODS:
        hybrid[f"Q{period}_relative_error"] = hybrid[f"Q{period}_error"]
    needed = set(base.columns) | set(hybrid.columns)
    combined = pd.concat([base.reindex(columns=sorted(needed)), hybrid.reindex(columns=sorted(needed))], ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.out / "formal_simulation_attempts.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(return_metrics(combined, "method_specific_usable_fits"))
    summary.to_csv(args.out / "formal_simulation_return_level_metrics.csv", index=False, encoding="utf-8-sig")
    pairwise = pairwise_hybrid_metrics(combined)
    pairwise.to_csv(args.out / "formal_simulation_pairwise_common_success_metrics.csv", index=False, encoding="utf-8-sig")
    manifest = dict(
        repetitions=args.expected_repetitions, sample_seed_scheme="SeedSequence([20261129, scenario_index, n, replicate])",
        test_scenarios="2 x 2 factorial: scale ratio {2,4}; standardized location separation {0,2}",
        test_sample_sizes=[30, 50, 100, 200], common_function_evaluation_budget=500,
        base_methods=sorted(base.method.unique().tolist()), hybrid_method=HYBRID_NAME,
        frozen_configuration=args.configuration.read_text(encoding="utf-8"),
        accuracy_policy="Method-specific metrics retain every failure in failure_rate; comparative RRMSE is pairwise on the exact common-success samples.",
        source_base=str(args.base), source_hybrid_chunks=[str(file) for file in hybrid_files],
    )
    (args.out / "formal_simulation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    pooled = summary.groupby("method", as_index=False).agg(
        attempted=("attempted", "sum"), usable_fits=("usable_fits", "sum"),
        Q10_RRMSE=("Q10_RRMSE", "mean"), Q20_RRMSE=("Q20_RRMSE", "mean"),
        Q50_RRMSE=("Q50_RRMSE", "mean"), Q100_RRMSE=("Q100_RRMSE", "mean"),
    )
    pooled["failure_rate"] = 1 - pooled.usable_fits / pooled.attempted
    pooled.to_csv(args.out / "formal_simulation_pooled_descriptive.csv", index=False, encoding="utf-8-sig")
    print(pooled.sort_values("Q100_RRMSE").to_string(index=False))


if __name__ == "__main__":
    main()
