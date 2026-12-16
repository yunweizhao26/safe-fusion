#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from compute_matched_baseline_f1_curves import tie_broken_order
from evaluate_colon_donor_biology import canonical_marker_metrics
from evaluate_pancreas_crossfit_biology import centroid_predictions
from evaluate_pancreas_crossfit_biology import dense
from evaluate_pancreas_crossfit_biology import macro_f1
from count_downstream_thinning import unit_draws
from count_downstream_thinning import verdict
from safefusion_benchmark.marker_panels import PANELS


def filled_matrix(raw, prediction, rows, cols, scores, fraction, seed, stable):
    if len(scores) != len(rows) or not np.isfinite(scores).all():
        raise ValueError("scores must be finite and match the held-out zeros")
    order = np.argsort(-scores.astype(np.float64), kind="stable") if stable else tie_broken_order(scores, seed)
    selected = order[: max(1, int(round(fraction * len(order))))]
    result = raw.copy()
    result[rows[selected], cols[selected]] = prediction[rows[selected], cols[selected]]
    return result


def evaluate_unit(unit):
    tissue = unit["dataset"].lower()
    if tissue not in ("pancreas", "colon"):
        raise ValueError("downstream manifest must contain tissues only")
    truth_ad = ad.read_h5ad(unit["truth"])
    raw_ad = ad.read_h5ad(unit["corrupted"])
    if not truth_ad.obs_names.equals(raw_ad.obs_names) or not truth_ad.var_names.equals(raw_ad.var_names):
        raise ValueError(f"{unit['key']}: truth and input axes differ")
    truth = dense(truth_ad.layers["counts"]).astype(np.float32)
    raw = dense(raw_ad.layers["corrupted_counts"]).astype(np.float32)
    if not np.isfinite(raw).all() or np.any(raw < 0) or np.any(raw > truth):
        raise ValueError("input must be nonnegative masked counts bounded by truth")
    split = pd.read_parquet(unit["splits"]).set_index("cell_id").loc[truth_ad.obs_names.astype(str), "split"].to_numpy()
    test = split == "test"
    train = ~test
    if not test.any() or not train.any():
        raise ValueError("both training and test cells are required")
    obs = truth_ad.obs
    labels = obs["cell_type"].astype(str).to_numpy()
    donors = obs["donor"].astype(str).to_numpy()
    if set(donors[test]) & set(donors[train]):
        raise ValueError("a donor crosses the training/test split")
    stratum_column = "condition" if tissue == "pancreas" else "disease"
    strata = obs[stratum_column].astype(str).to_numpy()
    features = truth_ad.var["feature_name"].astype(str).to_numpy()
    lookup = {gene: i for i, gene in enumerate(features)}
    panel = PANELS[tissue]["source"]
    fold = int(unit["key"].rsplit("_", 1)[-1]) if tissue == "pancreas" else 0
    mapping_seed = 1729 + fold
    test_rows = np.flatnonzero(test)
    local_rows, cols = np.where(raw[test] == 0)
    rows = test_rows[local_rows]
    records = []

    def record(matrix, method, fraction):
        assigned = centroid_predictions(matrix, labels, train, test, mapping_seed)
        for donor in sorted(set(donors[test])):
            donor_rows = np.flatnonzero(test & (donors == donor))
            local = donors[test] == donor
            metrics = {
                "reference_mapping_f1": macro_f1(labels[donor_rows], assigned[local]),
                "marker_average_precision": canonical_marker_metrics(matrix, truth, labels, donor_rows, lookup, panel)[
                    "canonical_marker_pr_auc"
                ],
            }
            for endpoint, value in metrics.items():
                records.append(
                    {
                        "setting": unit["setting"],
                        "dataset": unit["dataset"],
                        "unit": unit["key"],
                        "donor": donor,
                        "stratum": strata[donor_rows[0]],
                        "method": method,
                        "fill_fraction": fraction,
                        "endpoint": endpoint,
                        "value": value,
                        "n_genes": raw.shape[1],
                        "panel_genes_present": len(set(panel) & set(lookup)),
                        "panel_genes_total": len(panel),
                        "protocol": "masked_restoration_against_unthinned_counts",
                    }
                )

    record(truth, "reference_truth", 0.0)
    record(raw, "corrupted_raw", 0.0)
    for method, specification in unit["methods"].items():
        imputation = Path(specification["imputation"])
        meta = json.loads((imputation / "metadata.json").read_text())
        if meta.get("scale") != "counts":
            raise ValueError(f"{imputation}: convert proposals to counts before evaluation")
        if (
            meta["cell_ids"] != raw_ad.obs_names.astype(str).tolist()
            or meta["gene_ids"] != raw_ad.var_names.astype(str).tolist()
        ):
            raise ValueError(f"{imputation}: imputation axes differ from input")
        prediction = np.load(imputation / "mean.npy", mmap_mode="r", allow_pickle=False)
        if prediction.shape != raw.shape or not np.isfinite(prediction).all() or np.any(prediction < 0):
            raise ValueError(f"{imputation}: invalid count predictions")
        scores = (
            np.load(specification["scores"], mmap_mode="r", allow_pickle=False)
            if specification.get("scores")
            else prediction
        )
        if scores.shape == raw.shape:
            scores = scores[rows, cols]
        if scores.ndim != 1:
            raise ValueError("scores must be 1-D candidates or the full matrix")
        for fraction in (0.01, 1.0):
            matrix = filled_matrix(
                raw, prediction, rows, cols, scores, fraction, unit["tie_seed"], specification.get("stable_ties", False)
            )
            record(matrix, method, fraction)
    return records


def summarize(values):
    estimates, comparisons = [], []
    for (setting, dataset, endpoint), frame in values.groupby(["setting", "dataset", "endpoint"], sort=True):
        baseline = frame[frame.method == "reference_truth"].set_index("donor")
        if baseline.index.has_duplicates:
            raise ValueError("donors must occur in exactly one held-out fold")
        donors = baseline.sort_index().index
        draws = unit_draws(baseline.loc[donors, "stratum"].to_numpy(), 2000, 1729)
        truth = baseline.loc[donors, "value"].to_numpy()
        raw = frame[frame.method == "corrupted_raw"].set_index("donor").loc[donors, "value"].to_numpy()
        vectors = {}
        for (method, fraction), rows in frame.groupby(["method", "fill_fraction"], sort=True):
            vector = rows.set_index("donor").loc[donors, "value"].to_numpy()
            if not np.isfinite(vector).all():
                raise ValueError(f"nonfinite endpoint: {setting}/{dataset}/{method}/{endpoint}")
            vectors[(method, fraction)] = vector
            samples = vector[draws].mean(axis=1)
            reduction = np.abs(raw - truth) - np.abs(vector - truth)
            error_samples = reduction[draws].mean(axis=1)
            low, high = np.quantile(error_samples, [0.025, 0.975])
            estimates.append(
                {
                    "setting": setting,
                    "dataset": dataset,
                    "endpoint": endpoint,
                    "method": method,
                    "fill_fraction": fraction,
                    "n_donors": len(donors),
                    "estimate": vector.mean(),
                    "ci_low": np.quantile(samples, 0.025),
                    "ci_high": np.quantile(samples, 0.975),
                    "unthinned": truth.mean(),
                    "error_reduction": reduction.mean(),
                    "error_reduction_ci_low": low,
                    "error_reduction_ci_high": high,
                    "verdict": verdict(low, high),
                }
            )
        for fraction in (0.01, 1.0):
            safe = vectors.get(("Safe Fusion", fraction))
            if safe is None:
                continue
            for (method, local_fraction), vector in vectors.items():
                if method == "Safe Fusion" or local_fraction != fraction:
                    continue
                delta = safe - vector
                boot = delta[draws].mean(axis=1)
                comparisons.append(
                    {
                        "setting": setting,
                        "dataset": dataset,
                        "endpoint": endpoint,
                        "method": method,
                        "fill_fraction": fraction,
                        "n_donors": len(donors),
                        "safe_fusion_minus_method": delta.mean(),
                        "ci_low": np.quantile(boot, 0.025),
                        "ci_high": np.quantile(boot, 0.975),
                    }
                )
    return pd.DataFrame(estimates), pd.DataFrame(comparisons)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.manifest is None or args.output is None:
        parser.error("--manifest and --output are required")
    records = []
    for unit in json.loads(args.manifest.read_text()):
        records.extend(evaluate_unit(unit))
        print(f"evaluated {unit['setting']} {unit['key']}", flush=True)
    values = pd.DataFrame(records)
    args.output.mkdir(parents=True, exist_ok=True)
    values.to_csv(args.output / "donor_endpoints.csv", index=False)
    estimates, comparisons = summarize(values)
    estimates.to_csv(args.output / "endpoint_intervals.csv", index=False)
    comparisons.to_csv(args.output / "paired_intervals.csv", index=False)


if __name__ == "__main__":
    main()
