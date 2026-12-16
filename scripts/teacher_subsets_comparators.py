#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compute_matched_baseline_f1_curves import tie_broken_order
from fusion_value_bootstrap import Group, group_statistics, statistics_from_sums
from masked_f1_units import EVIDENCE, ROOT, count_scale_values, load_unit, load_units_manifest, unit_manifest_entry
from standard_imputers.write_published_units import with_new_imputations
from inductive_value_select import bootstrap_weights


OUTPUT = EVIDENCE / "additional_analyses/teacher_subsets"
METHODS = ("EnImpute", "MAGIC", "DCA", "scVI", "SAVER", "scImpute", "ALRA", "scGPT", "scRecover", "SVD", "Weighted kNN")
DATASETS = ("Pancreas", "Colon", "CRISPRa")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    original = load_units_manifest(args.output / "units_manifest.json")
    transductive = {
        u.key: u
        for u in load_units_manifest(EVIDENCE / "transductive_analyses/transductive_comparators/units_manifest.json")
    }
    extra = with_new_imputations(
        [unit_manifest_entry(u) for u in original], EVIDENCE / "inductive_analyses/comparators"
    )
    by_key = {entry["key"]: entry for entry in extra}
    loaded = []
    for unit in original:
        if unit.dataset != args.dataset:
            continue
        unit.imputations.update({name: ROOT / path for name, path in by_key[unit.key]["imputations"].items()})
        for name in ("SVD", "Weighted kNN", "ALRA"):
            unit.imputations[name] = transductive[unit.key].imputations[name + " (transductive)"]
        data = load_unit(unit)
        rr, cc = np.where((data.counts == 0) & (data.split == "test")[:, None])
        groups = np.char.add(unit.key + ":", data.unit_labels[rr].astype(str))
        loaded.append((unit, data, rr, cc, groups))
    group_names = np.unique(np.concatenate([part[-1] for part in loaded]))
    weights = bootstrap_weights(len(group_names), 2000, 1729)
    reference_file = (
        EVIDENCE / "transductive_analyses/transductive_comparators/evaluate" / args.dataset / "bootstrap_statistics.npz"
    )
    reference = np.load(reference_file)
    table, failures, captured = [], [], {}
    for method in METHODS:
        missing = [str(u.imputations[method]) for u, *_ in loaded if not (u.imputations[method] / "mean.npy").is_file()]
        if missing:
            failures.append(
                {"dataset": args.dataset, "method": method, "reason": "missing predictions", "paths": missing}
            )
            continue
        sums = None
        for unit, data, rr, cc, groups in loaded:
            values, _ = count_scale_values(unit.imputations[method], data, rr, cc)
            order = tie_broken_order(values, unit.tie_seed)
            rank = np.empty(len(order), dtype=np.int64)
            rank[order] = np.arange(len(order))
            codes = np.searchsorted(group_names, groups)
            group = Group(unit, rr, cc, data.masked[rr, cc], codes, np.unique(codes))
            part = group_statistics(rank, group, weights)
            part.pop("unit_counts")
            sums = part if sums is None else {key: sums[key] + part[key] for key in sums}
        statistics = statistics_from_sums(sums)
        for statistic in ("mean_f1_1_to_10", "average_precision"):
            samples = statistics[statistic]
            baseline = reference[f"Safe Fusion (transductive)|{statistic}"]
            captured[f"{method}|{statistic}"] = samples
            quantities = {"value_percent": 100 * samples, "method_minus_full_pp": 100 * (samples - baseline)}
            if statistic == "mean_f1_1_to_10":
                quantities["relative_difference_percent"] = 100 * (samples / baseline - 1)
            for quantity, values in quantities.items():
                low, high = np.quantile(values[1:], [0.025, 0.975])
                table.append(
                    {
                        "dataset": args.dataset,
                        "method": method,
                        "statistic": statistic,
                        "quantity": quantity,
                        "estimate": values[0],
                        "lower": low,
                        "upper": high,
                        "groups": len(group_names),
                    }
                )
        print(args.dataset, method, flush=True)
    destination = args.output / "comparators" / args.dataset
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(destination / "results.csv", index=False)
    np.savez(destination / "bootstrap_statistics.npz", **captured)
    (destination / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")


if __name__ == "__main__":
    main()
