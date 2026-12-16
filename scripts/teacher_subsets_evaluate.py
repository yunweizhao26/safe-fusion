#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion_value_bootstrap import Group, group_statistics, statistics_from_sums
from fusion_value_selectors import TRANSDUCTIVE_TEACHERS, variants
from masked_f1_units import load_unit, load_units_manifest
from inductive_value_select import bootstrap_weights
from inductive_value_evaluate import masked_statistics, summarize

ROOT = Path("artifacts/paper_evidence/additional_analyses/teacher_subsets")
METRICS = ("mean_f1_1_to_10", "average_precision", "log_error", "error_removed_5pct")


def subset_variants():
    result = {}
    for variant in variants(include_subsets=True):
        if variant.family == "transductive_subsets":
            names = [name.split(":", 1)[1] for name in variant.sources]
            mask = sum(1 << TRANSDUCTIVE_TEACHERS.index(name) for name in names)
            result[mask] = variant
    assert set(result) == set(range(1, 32)), result.keys()
    return result


def positive_frame(unit, data, rows, cols):
    coordinates = pd.read_parquet(unit.coordinates)
    rr = coordinates.cell_index.to_numpy(dtype=np.int64)
    cc = coordinates.gene_index.to_numpy(dtype=np.int64)
    keep = np.isin(rr, np.unique(rows))
    rr, cc = rr[keep], cc[keep]
    keys = rows * data.counts.shape[1] + cols
    wanted = rr * data.counts.shape[1] + cc
    positions = np.searchsorted(keys, wanted)
    assert np.all(positions < len(keys)) and np.array_equal(keys[positions], wanted)
    counts = coordinates.original_value.to_numpy(dtype=np.float64)[keep]
    assert (counts > 0).all() and len(counts) == data.masked[rows, cols].sum()
    return pd.DataFrame({"group": data.unit_labels[rr], "count": counts}), positions


def paired_value_samples(frame, masks, draws, seed):
    original = masked_statistics()

    def removed(f, value):
        selected = f[["count", f"value:{value}", f"selected:{value}"]].rename(
            columns={f"selected:{value}": "selected:0.05"}
        )
        return original["error_removed_5pct"](selected, value)

    statistics = {"log_error": original["log_error"], "error_removed_5pct": removed}
    names = {mask: "conditional" if mask == 31 else str(mask) for mask in masks}
    reports = summarize(frame, statistics, list(names.values()), draws, seed, {})
    grouped = frame.groupby("group", sort=True).indices
    order = sorted(grouped)
    weights = bootstrap_weights(len(order), draws, seed)
    samples = {mask: {} for mask in masks}
    for metric, function in statistics.items():
        for mask, name in names.items():
            numerator, denominator = function(frame, name)
            num = np.array([numerator[grouped[g]].sum() for g in order])
            den = np.array([denominator[grouped[g]].sum() for g in order])
            samples[mask][metric] = (weights @ num) / (weights @ den)
    by_name = {name: mask for mask, name in names.items()}
    for row in reports:
        value, _, reference = row["value"].partition(" minus ")
        observed = samples[by_name[value]][row["statistic"]]
        if reference:
            observed = observed - samples[31][row["statistic"]]
        low, high = np.quantile(observed[1:], [0.025, 0.975])
        assert observed[0] == row["estimate"] and low == row["lower"] and high == row["upper"]
    return samples, len(order)


def evaluate_group(units, selector_root, masks, draws, seed):
    loaded = []
    choices = subset_variants()
    for unit in units:
        data = load_unit(unit)
        directory = selector_root / unit.key / choices[31].slug
        rows = np.load(directory / "test_rows.npy")
        cols = np.load(directory / "test_cols.npy")
        labels = data.masked[rows, cols]
        value_frame, positions = positive_frame(unit, data, rows, cols)
        groups = np.char.add(unit.key + ":", data.unit_labels[rows].astype(str))
        loaded.append((unit, data, rows, cols, labels, value_frame, positions, groups))
    groups = np.unique(np.concatenate([item[-1] for item in loaded]))
    weights = bootstrap_weights(len(groups), draws, seed)
    results = {}
    for mask in masks:
        total = None
        for unit, data, rows, cols, labels, value_frame, positions, group_labels in loaded:
            directory = selector_root / unit.key / choices[mask].slug
            assert np.array_equal(np.load(directory / "test_rows.npy"), rows)
            assert np.array_equal(np.load(directory / "test_cols.npy"), cols)
            scores = np.load(directory / "test_scores.npy").astype(np.float64)
            assert len(scores) == len(rows) and np.isfinite(scores).all()
            order = np.argsort(-scores, kind="stable")
            rank = np.empty(len(order), dtype=np.int64)
            rank[order] = np.arange(len(order))
            codes = np.searchsorted(groups, group_labels)
            group = Group(unit, rows, cols, labels, codes, np.unique(codes))
            sums = group_statistics(rank, group, weights)
            sums.pop("unit_counts")
            values = np.load(directory / "test_fused_values.npy")
            assert len(values) == len(rows) and np.isfinite(values).all() and (values >= 0).all()
            name = "conditional" if mask == 31 else str(mask)
            value_frame[f"value:{name}"] = values[positions].astype(np.float64)
            value_frame[f"selected:{name}"] = rank[positions] < max(1, int(round(0.05 * len(rank))))
            total = sums if total is None else {key: total[key] + value for key, value in sums.items()}
        result = statistics_from_sums(total)
        results[mask] = {key: result[key] for key in METRICS[:2]}
        print(
            json.dumps(
                {
                    "scope": ",".join(u.key for u in units),
                    "mask": mask,
                    **{key: float(value[0]) for key, value in results[mask].items()},
                }
            ),
            flush=True,
        )
    value_results, n_value_groups = paired_value_samples(
        pd.concat([item[5] for item in loaded], ignore_index=True), masks, draws, seed
    )
    for mask in masks:
        results[mask].update(value_results[mask])
    return results, {metric: len(groups) if metric in METRICS[:2] else n_value_groups for metric in METRICS}


def result_rows(results, scope, dataset, n_groups):
    rows = []
    for mask, metrics in results.items():
        for name, values in metrics.items():
            multiplier = 100 if name in METRICS[:2] else 1
            for quantity, samples in [("value", values), ("minus_full", values - results[31][name])]:
                samples = multiplier * samples
                lower, upper = np.quantile(samples[1:], [0.025, 0.975])
                excludes = None
                if quantity == "minus_full" and name == "mean_f1_1_to_10":
                    excludes = bool(lower >= -0.1)
                if quantity == "minus_full" and name == "log_error":
                    excludes = bool(upper <= 0.005)
                rows.append(
                    dict(
                        scope=scope,
                        dataset=dataset,
                        mask=mask,
                        statistic=name,
                        quantity=quantity,
                        estimate=samples[0],
                        lower=lower,
                        upper=upper,
                        n_groups=n_groups[name],
                        excludes_loss_beyond_tolerance=excludes,
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "units_manifest.json")
    parser.add_argument("--selector-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dataset", choices=["Pancreas", "Colon", "CRISPRa"])
    parser.add_argument("--unit")
    parser.add_argument("--masks", type=int, nargs="+", default=list(range(1, 32)))
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    assert args.selector_root and args.output and (args.dataset or args.unit)
    units = [
        u
        for u in load_units_manifest(args.manifest)
        if (u.key == args.unit if args.unit else u.dataset == args.dataset)
    ]
    assert units
    masks = sorted(set(args.masks) | {31})
    results, n_groups = evaluate_group(units, args.selector_root, masks, args.draws, args.seed)
    roles = set()
    for unit in units:
        for mask in masks:
            path = args.selector_root / unit.key / subset_variants()[mask].slug / "report.json"
            report = json.loads(path.read_text())
            roles.add("inner_validation" if report.get("inner_split") else "outer_test")
    if len(roles) != 1:
        raise ValueError("cannot pool inner-validation and outer-test outputs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result_rows(results, args.unit or args.dataset, units[0].dataset, n_groups)).assign(
        evaluation_role=roles.pop()
    ).to_csv(args.output, index=False)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        **{f"{mask}:{metric}": values for mask, metrics in results.items() for metric, values in metrics.items()},
    )


if __name__ == "__main__":
    main()
