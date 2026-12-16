#!/usr/bin/env python3

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import h5py
import numpy as np
import pandas as pd

from evaluate_protein_within_state import statistics as papalexi_statistics
from fusion_value_selectors import subset_variant


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "artifacts/paper_evidence"
OUTPUT = EVIDENCE / "additional_analyses/teacher_subsets"
DEPTH = EVIDENCE / "transductive_analyses/protein_depth"
METRICS = ("pooled_spearman", "pooled_mean_auroc", "partial_depth_spearman")


def protein_evaluator():
    spec = importlib.util.spec_from_file_location(
        "protein_evaluation", ROOT / "scripts/analyses/protein_depth/evaluate.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def selector_scores(case: str, gene: str, frame: pd.DataFrame, mask: int) -> np.ndarray:
    key = "blood_protein" if case.startswith("hao_") else "papalexi_protein"
    directory = OUTPUT / "external/selectors" / key / subset_variant(mask).slug
    if case.startswith("hao_"):
        scores = pd.read_parquet(
            directory / "selected_gene_scores.parquet", filters=[("gene_id", "==", gene), ("split", "==", "test")]
        )
        if scores.cell_id.duplicated().any():
            raise ValueError("Duplicate blood cell/gene selector score")
        return scores.set_index("cell_id").loc[frame.cell_id, "selector_score"].to_numpy()
    manifest = json.loads((OUTPUT / "external/units_manifest.json").read_text())
    unit = next(u for u in manifest if u["key"] == key)
    with h5py.File(unit["corrupted"]) as handle:
        var = handle["var"]
        genes = var[var.attrs["_index"]].asstr()[:].tolist()
    gene_index = genes.index(gene)
    rows, cols = (np.load(directory / f"test_{axis}.npy") for axis in ("rows", "cols"))
    scores = np.load(directory / "test_scores.npy")
    keep = cols == gene_index
    return pd.Series(scores[keep], index=rows[keep]).loc[frame.cell_index].to_numpy()


def calculate(case: str, mask: int) -> None:
    evaluator = protein_evaluator()
    blood_evaluator = evaluator.load_hao()
    meta = json.loads((DEPTH / "inputs/metadata.json").read_text())[case]
    frame = pd.read_parquet(DEPTH / "inputs" / f"{case}.parquet")
    gene = meta["gene"]
    frame["full"] = selector_scores(case, gene, frame, 31)
    frame["compact"] = selector_scores(case, gene, frame, mask)
    methods = ["compact", "full"]
    if not np.isfinite(frame[methods + ["protein", "log_library"]].to_numpy()).all():
        raise ValueError("Nonfinite protein evaluation input")
    scores = frame[methods].to_numpy()
    ranked = evaluator.Ranked(scores, frame.protein.to_numpy(), frame.log_library.to_numpy())
    inverses, bucket, _ = blood_evaluator.metric_setup(scores, frame.protein.to_numpy())
    blood = case.startswith("hao_")
    job = None if blood else evaluator.pap_job(frame, methods)
    groups = (
        [np.flatnonzero(frame.donor.to_numpy() == donor) for donor in sorted(frame.donor.unique())]
        if blood
        else [np.flatnonzero(job.groups == code) for code in np.unique(job.groups)]
    )
    if blood and len(groups) != 2:
        raise ValueError("The blood evaluation must retain its two held-out donors")

    def metric(index, sampled_groups):
        weights = np.bincount(index, minlength=len(frame))
        base = ranked.calculate(weights)[0]
        result = np.empty((2, len(METRICS)))
        result[:, 2] = base[:, 2]
        if blood:
            result[:, :2] = blood_evaluator.metrics(weights, inverses, bucket)
        else:
            values = papalexi_statistics(job, index, sampled_groups)
            for column, method in enumerate(methods):
                result[column, :2] = [values[(name, "", method)] for name in METRICS[:2]]
        return result

    point = metric(np.arange(len(frame)), None if blood else job.groups)
    resamplings = ("donor_clusters", "cells_within_donor") if blood else ("target_clusters",)
    records, saved = [], {}
    for resampling in resamplings:
        rng = np.random.default_rng(1729 if blood else list(job.seed))
        bootstrap = np.empty((2000, 2, len(METRICS)))
        for draw in range(2000):
            if resampling == "cells_within_donor":
                index = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
                sampled_groups = None
            else:
                chosen = rng.choice(len(groups), size=len(groups), replace=True)
                index = np.concatenate([groups[g] for g in chosen])
                sampled_groups = np.concatenate([np.full(len(groups[g]), copy) for copy, g in enumerate(chosen)])
            bootstrap[draw] = metric(index, sampled_groups)
        saved[resampling] = bootstrap
        for column, statistic in enumerate(METRICS):
            for quantity, observed, samples in (
                ("compact", point[0, column], bootstrap[:, 0, column]),
                ("full", point[1, column], bootstrap[:, 1, column]),
                (
                    "compact_minus_full",
                    point[0, column] - point[1, column],
                    bootstrap[:, 0, column] - bootstrap[:, 1, column],
                ),
            ):
                low, high = evaluator.interval(samples)
                records.append(
                    dict(
                        case=case,
                        gene=gene,
                        protein=meta.get("antibody", meta.get("protein")),
                        subset_mask=mask,
                        metric=statistic,
                        quantity=quantity,
                        resampling=resampling,
                        estimate=observed,
                        lower=low,
                        upper=high,
                        defined_draws=int(np.isfinite(samples).sum()),
                        groups=len(groups),
                        cells=len(frame),
                        excludes_loss_beyond_tolerance=None,
                    )
                )
    destination = OUTPUT / "external/protein"
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(destination / f"{case}.csv", index=False)
    np.savez_compressed(destination / f"{case}_bootstrap.npz", point=point, **saved)
    print(
        json.dumps(dict(case=case, subset_mask=mask, cells=len(frame), groups=len(groups), complete=True)), flush=True
    )


def aggregate_blood(mask: int) -> None:
    destination = OUTPUT / "external/protein"
    pairs = pd.read_csv(EVIDENCE / "transductive_analyses/protein_multi/blood_pairs/selection/selected_pairs.csv")
    cases = [f"hao_{i:03}" for i in range(len(pairs))]
    tables = [pd.read_csv(destination / f"{case}.csv") for case in cases]
    if any(not (table.subset_mask == mask).all() for table in tables):
        raise ValueError("Blood result files mix compact configurations")
    pd.concat(tables, ignore_index=True).to_csv(destination / "blood_all_pairs.csv", index=False)
    saved = [np.load(destination / f"{case}_bootstrap.npz") for case in cases]
    point = np.stack([item["point"] for item in saved])
    primary = np.stack([item["donor_clusters"] for item in saved])
    rows = []
    for metric, statistic in enumerate(METRICS):
        difference = point[:, 0, metric] - point[:, 1, metric]
        draws = np.nanmedian(primary[:, :, 0, metric] - primary[:, :, 1, metric], axis=0)
        low, high = protein_evaluator().interval(draws)
        rows.append(
            dict(
                metric=statistic,
                quantity="median_pair_compact_minus_full",
                subset_mask=mask,
                estimate=np.nanmedian(difference),
                lower=low,
                upper=high,
                pairs=len(pairs),
                resampling="donor_clusters",
                donors=2,
                defined_draws=int(np.isfinite(draws).sum()),
            )
        )
    pd.DataFrame(rows).to_csv(destination / "blood_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", help="papalexi_small or hao_000 through hao_040")
    parser.add_argument("--blood-summary", action="store_true")
    args = parser.parse_args()
    selection = json.loads((OUTPUT / "selection.json").read_text())["dataset"]
    if selection["status"] != "selected":
        raise RuntimeError("No compact configuration was selected")
    mask = int(selection["chosen_mask"])
    if args.blood_summary:
        aggregate_blood(mask)
    elif args.case == "papalexi_small" or args.case in {f"hao_{i:03}" for i in range(41)}:
        calculate(args.case, mask)
    else:
        parser.error("Provide --case papalexi_small/hao_NNN or --blood-summary")


if __name__ == "__main__":
    main()
