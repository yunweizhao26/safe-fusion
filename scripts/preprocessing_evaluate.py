#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import fusion_value_bootstrap as bootstrap
from masked_f1_units import load_units_manifest

REFERENCE = "Safe Fusion (transductive)"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--units-manifest", required=True, type=Path)
    parser.add_argument("--selector-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--unit-keys", nargs="+")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            REFERENCE,
            "SVD",
            "Weighted kNN",
            "MAGIC",
            "scVI",
            "DCA",
            "EnImpute",
        ],
    )
    parser.add_argument("--draws", type=int, default=2000, choices=[2000])
    parser.add_argument("--seed", type=int, default=1729, choices=[1729])
    parser.add_argument("--baseline-order", type=Path)
    args = parser.parse_args()
    if REFERENCE not in args.methods or len(args.methods) != len(set(args.methods)):
        parser.error("methods must contain Safe Fusion (transductive), with no duplicates")
    units = {unit.key: unit for unit in load_units_manifest(args.units_manifest)}
    keys = args.unit_keys or list(units)
    datasets = list(dict.fromkeys(units[key].dataset for key in keys))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    captured = {}
    original = bootstrap.statistics_from_sums

    def capture(sums):
        result = original(sums)
        for values in result.values():
            assert values.shape == (args.draws + 1,) and np.isfinite(values).all()
        dataset = datasets[len(captured) // len(args.methods)]
        method = args.methods[len(captured) % len(args.methods)]
        captured[dataset, method] = result
        return result

    bootstrap.method_families = lambda: {
        method: "reference" if method == REFERENCE else "comparison" for method in args.methods
    }
    bootstrap.REFERENCES = (REFERENCE,)
    bootstrap.statistics_from_sums = capture
    sys.argv = [
        "fusion_value_bootstrap.py",
        "--units-manifest",
        str(args.units_manifest),
        "--unit-keys",
        *keys,
        "--selector-root",
        str(args.selector_root),
        "--output-dir",
        str(args.output_dir),
        "--draws",
        str(args.draws),
        "--seed",
        str(args.seed),
    ]
    bootstrap.main()
    assert list(captured) == [(dataset, method) for dataset in datasets for method in args.methods]

    absolute = pd.read_csv(args.output_dir / "absolute.csv")
    paired = pd.read_csv(args.output_dir / "paired_differences.csv")
    for index, row in absolute.iterrows():
        values = captured[row.dataset, row.method][row.statistic]
        absolute.loc[index, ["estimate_percent", "lower_percent", "upper_percent"]] = (
            100 * values[0],
            *[100 * value for value in bootstrap.interval(values[1:])],
        )
        absolute.loc[index, "standard_error_percent"] = 100 * np.std(values[1:], ddof=1)
    for index, row in paired.iterrows():
        values = captured[row.dataset, REFERENCE][row.statistic] - captured[row.dataset, row.comparator][row.statistic]
        paired.loc[index, ["estimate_pp", "lower_pp", "upper_pp"]] = (
            100 * values[0],
            *[100 * value for value in bootstrap.interval(values[1:])],
        )
    absolute.to_csv(args.output_dir / "absolute_full_precision.csv", index=False)
    paired.to_csv(args.output_dir / "paired_differences_full_precision.csv", index=False)
    np.savez(
        args.output_dir / "bootstrap_statistics.npz",
        **{
            f"{dataset}|{method}|{statistic}": values
            for (dataset, method), statistics in captured.items()
            for statistic, values in statistics.items()
        },
    )
    order = absolute.loc[absolute.statistic.isin(["mean_f1_1_to_10", "average_precision"])].copy()
    order = order.sort_values(
        ["dataset", "statistic", "estimate_percent", "method"], ascending=[True, True, False, True]
    )
    order["rank"] = order.groupby(["dataset", "statistic"]).cumcount() + 1
    order = order[["dataset", "statistic", "method", "rank", "estimate_percent"]]
    if args.baseline_order:
        baseline = pd.read_csv(args.baseline_order)
        baseline = baseline.merge(
            order[["dataset", "statistic", "method"]], on=["dataset", "statistic", "method"], validate="one_to_one"
        )
        baseline = baseline.sort_values(["dataset", "statistic", "rank"])
        baseline["baseline_rank"] = baseline.groupby(["dataset", "statistic"]).cumcount() + 1
        order = order.merge(
            baseline[["dataset", "statistic", "method", "baseline_rank"]],
            on=["dataset", "statistic", "method"],
            how="left",
            validate="one_to_one",
        )
        if order.baseline_rank.isna().any():
            raise ValueError("Cannot compare ordering: a method has no baseline result")
        order["rank_changed"] = order["rank"] != order["baseline_rank"]
    order.to_csv(args.output_dir / "method_order.csv", index=False)


if __name__ == "__main__":
    main()
