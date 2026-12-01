# -*- coding: utf-8 -*-
"""Merge disjoint real-case bootstrap chunks, compute intervals, and plot fits."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

import real_case_bootstrap as analysis


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-repetitions", type=int, required=True)
    parser.add_argument("--budget", type=int, default=3000)
    args = parser.parse_args()
    files = sorted(args.chunks.glob("*/bootstrap_attempts.csv"))
    if not files:
        raise SystemExit("No bootstrap chunks found")
    bootstrap = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
    key = ["case", "replicate", "method"]
    if bootstrap.duplicated(key).any():
        raise SystemExit("Duplicate bootstrap records")
    counts = bootstrap.groupby(["case", "method"]).replicate.nunique()
    if not (counts == args.expected_repetitions).all():
        raise SystemExit("Bootstrap chunks do not provide the requested count for every case/method")
    weighting, lam = analysis.read_frozen_configuration(args.configuration)
    cases = analysis.load_cases()
    original_rows = [row for case, x in cases.items() for row in analysis.fit_case(case, -1, x, weighting, lam, args.budget)]
    original = pd.DataFrame(original_rows)
    summary = analysis.summarize(bootstrap, original)
    args.out.mkdir(parents=True, exist_ok=True)
    bootstrap.to_csv(args.out / "bootstrap_attempts.csv", index=False, encoding="utf-8-sig")
    original.to_csv(args.out / "real_case_original_refits.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.out / "bootstrap_return_level_intervals.csv", index=False, encoding="utf-8-sig")
    inventory = pd.DataFrame([dict(case=case, case_label=analysis.CASE_LABELS[case], n=len(x),
                                 source=str(analysis.LINEAR_SOURCE if case in (7, 8) else analysis.PRIMARY_SOURCE))
                              for case, x in cases.items()])
    inventory.to_csv(args.out / "real_case_data_inventory.csv", index=False, encoding="utf-8-sig")
    analysis.plot_cdf(cases, original, weighting, lam, args.out)
    print(summary[["case", "method", "n", "usable_fits", "failure_rate", "Q100_original", "Q100_CI95_lower", "Q100_CI95_upper"]].to_string(index=False))


if __name__ == "__main__":
    main()
