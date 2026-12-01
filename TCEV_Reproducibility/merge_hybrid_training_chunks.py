# -*- coding: utf-8 -*-
"""Merge disjoint SR-MWS-H training chunks and freeze one configuration."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from run_hybrid_training_grid import summarize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-repetitions", type=int, required=True)
    parser.add_argument("--budget", type=int, default=500)
    args = parser.parse_args()
    files = sorted(args.chunks.glob("*/training_attempts.csv"))
    if not files:
        raise SystemExit("No training_attempts.csv files found")
    data = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
    key = ["scenario", "n", "replicate", "weighting", "lambda_value"]
    if data.duplicated(key).any():
        raise SystemExit("Duplicate training records detected")
    counts = data.groupby(["scenario", "n", "weighting", "lambda_value"]).replicate.nunique()
    if not (counts == args.expected_repetitions).all():
        raise SystemExit("Training chunks do not provide the requested count for every configuration")
    args.out.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out / "training_attempts.csv", index=False, encoding="utf-8-sig")
    summary = summarize(data)
    summary.to_csv(args.out / "configuration_selection_summary.csv", index=False, encoding="utf-8-sig")
    winner = summary[summary.selection_rank == 1].iloc[0]
    (args.out / "frozen_configuration.txt").write_text(
        "SR-MWS-H configuration selected solely from independent training populations\n"
        f"weighting={winner.weighting}\n"
        f"lambda={winner.lambda_value:.2f}\n"
        "training metric=mean Q10/Q20/Q50/Q100 RRMSE\n"
        f"score={winner.selection_score_mean_Q10_Q100_RRMSE:.8f}\n"
        f"failure rate={winner.failure_rate:.4%}\n"
        f"budget={args.budget}; repetitions={args.expected_repetitions}\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
