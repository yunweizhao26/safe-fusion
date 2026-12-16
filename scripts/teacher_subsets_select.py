#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fusion_value_selectors import TRANSDUCTIVE_TEACHERS, subset_variant

DATASETS = ("Pancreas", "Colon", "CRISPRa")
UNITS = tuple(f"pancreas_{i}" for i in range(3)) + tuple(f"colon_{i}" for i in range(3)) + ("norman_crispra",)
COST_UNITS = ("pancreas_0", "colon_0", "norman_crispra")
F1_TOLERANCE_PERCENT = 0.1
ERROR_TOLERANCE = 0.005
ROOT = Path("artifacts/paper_evidence/additional_analyses/teacher_subsets")


def eligibility(inner):
    if "evaluation_role" not in inner or not (inner.evaluation_role == "inner_validation").all():
        raise ValueError("selection accepts inner-validation results only")
    rows = inner[(inner.quantity == "value") & inner.statistic.isin(["mean_f1_1_to_10", "log_error"])]
    if rows.duplicated(["scope", "mask", "statistic"]).any():
        raise ValueError("duplicate inner endpoint rows")
    pivot = rows.pivot(index=["scope", "mask"], columns="statistic", values="estimate")
    records = []
    for scope in (*DATASETS, *UNITS):
        for mask in range(1, 32):
            try:
                candidate, full = pivot.loc[(scope, mask)], pivot.loc[(scope, 31)]
            except KeyError as error:
                raise ValueError(f"missing inner endpoint for {scope}, mask {mask}") from error
            if not np.isfinite(candidate).all() or not np.isfinite(full).all():
                raise ValueError(f"nonfinite inner endpoint for {scope}, mask {mask}")
            f1_difference = float(candidate.mean_f1_1_to_10 - full.mean_f1_1_to_10)
            error_difference = float(candidate.log_error - full.log_error)
            records.append(
                dict(
                    scope=scope,
                    mask=mask,
                    f1_difference_percentage_points=f1_difference,
                    log_error_difference=error_difference,
                    f1_within_tolerance=candidate.mean_f1_1_to_10 >= full.mean_f1_1_to_10 - F1_TOLERANCE_PERCENT,
                    value_within_tolerance=candidate.log_error <= full.log_error + ERROR_TOLERANCE,
                )
            )
    frame = pd.DataFrame(records)
    frame["eligible"] = frame.f1_within_tolerance & frame.value_within_tolerance
    return frame


def measured_costs(resources):
    rows = resources[resources.kind == "runtime_subset"].copy()
    rows = rows[rows.JobIDRaw.astype(str).str.fullmatch(r"\d+(?:_\d+)?")]
    rows["subset_mask"] = pd.to_numeric(rows.subset_mask, errors="raise").astype(int)
    rows["ElapsedRaw"] = pd.to_numeric(rows.ElapsedRaw, errors="coerce")
    complete = rows[(rows.State == "COMPLETED") & (rows.ExitCode == "0:0") & (rows.ElapsedRaw > 0)]
    if complete.duplicated(["unit", "subset_mask"]).any():
        raise ValueError("more than one completed run for a configuration")
    records = []
    for mask in range(1, 32):
        selected = complete[(complete.subset_mask == mask) & complete.unit.isin(COST_UNITS)]
        missing = sorted(set(COST_UNITS) - set(selected.unit))
        records.append(
            dict(
                mask=mask,
                complete=not missing,
                mean_wall_seconds=float(selected.ElapsedRaw.mean()) if not missing else None,
                missing_units=missing,
            )
        )
    return records


def choose(eligibility_frame, costs, scopes):
    selected = eligibility_frame[eligibility_frame.scope.isin(scopes)]
    eligible = sorted(selected.groupby("mask").eligible.all().loc[lambda values: values].index.tolist())
    if 31 not in eligible:
        raise ValueError("full set must be eligible against itself")
    cost_by_mask = {row["mask"]: row for row in costs}
    missing = [mask for mask in eligible if not cost_by_mask[mask]["complete"]]
    required_mask = 31
    for mask in eligible:
        required_mask &= mask
    result = dict(
        selection_scopes=list(scopes),
        eligible_masks=eligible,
        proper_subset_meets_tolerances=any(mask != 31 for mask in eligible),
        required_teachers=[name for i, name in enumerate(TRANSDUCTIVE_TEACHERS) if required_mask & (1 << i)],
        missing_cost_masks=missing,
        chosen_mask=None,
    )
    if missing:
        result["status"] = "missing_costs"
        return result
    chosen = min(eligible, key=lambda mask: (cost_by_mask[mask]["mean_wall_seconds"], mask))
    result.update(
        status="selected",
        chosen_mask=chosen,
        teachers=[source.split(":", 1)[1] for source in subset_variant(chosen).sources],
        mean_wall_seconds=cost_by_mask[chosen]["mean_wall_seconds"],
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inner-csv",
        type=Path,
        nargs="+",
        default=[ROOT / "evaluation" / f"inner_{scope}.csv" for scope in (*DATASETS, *UNITS)],
    )
    parser.add_argument("--resources", type=Path, default=ROOT / "resources.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "selection.json")
    args = parser.parse_args()
    inner = pd.concat([pd.read_csv(path) for path in args.inner_csv], ignore_index=True)
    eligible = eligibility(inner)
    costs = measured_costs(pd.read_csv(args.resources, dtype={"JobIDRaw": str, "ExitCode": str}))
    report = dict(
        tolerances=dict(mean_f1_percentage_points=F1_TOLERANCE_PERCENT, log_error=ERROR_TOLERANCE),
        dataset=choose(eligible, costs, DATASETS),
        nested={unit: choose(eligible, costs, [unit]) for unit in UNITS},
        costs=costs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    eligible.to_csv(args.output.with_name(args.output.stem + "_eligibility.csv"), index=False)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"dataset": report["dataset"], "nested": report["nested"]}, indent=2))


if __name__ == "__main__":
    main()
