#!/usr/bin/env python3
import argparse
import gc
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import anndata as ad
import numpy as np
import pandas as pd
import evaluate_knockdown_zero_analyses as kd

OUT = ROOT / "artifacts/paper_evidence/additional_analyses/label_comparators/screens"
REF = ROOT / "artifacts/paper_evidence/transductive_analyses/transductive_references/knockdown"
VIEW = REF / "evaluation_inputs"
DATASETS = ("adamson_crispri", "norman_crispra")
SF = "safe_fusion_condition"
ADJUSTMENTS = ("none", "depth_strata")
spec = importlib.util.spec_from_file_location(
    "label_screens", ROOT / "scripts/analyses/label_baselines/screens/baselines.py"
)
baselines = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baselines)


def inputs_for(dataset):
    args = argparse.Namespace(
        deploy_root=str(VIEW / "deployment"),
        analysis_root=str(VIEW / "analysis"),
        norman_root=str(VIEW / "norman"),
        norman_benchmark=str(ROOT / "artifacts/paper_evidence/benchmark_builds/fold_specific/norman_crispra"),
    )
    return kd.screen_inputs(dataset, args)


def setup(dataset):
    inputs = inputs_for(dataset)
    screen = kd.load_screen(dataset, inputs.deploy, inputs.splits, inputs.prepared)
    targets = kd.eligible_targets(screen, 0.2)
    assert len(targets) == {"adamson_crispri": 26, "norman_crispra": 41}[dataset]
    library = screen.recorded.sum(axis=1, dtype=np.float64)
    assert np.all(library > 0)
    return inputs, screen, targets, library


def evaluate(dataset, name, score, screen, targets, library):
    rows = []
    for target in targets:
        labels = kd.likely_dropout_labels(screen, target)
        values = score[target.cells, target.g]
        assert np.isfinite(values).all(), (dataset, name, target.gene)
        stratified, pair_share = kd.stratified_auroc(labels, values, np.log(library[target.cells]), 5)
        rows.append(
            dict(
                dataset=dataset,
                gene=target.gene,
                method=name,
                score_type="continuous",
                none=kd.auroc(labels, values),
                depth_strata=stratified,
                strata_pair_share=pair_share,
                n_control_zeros=len(target.control_zero),
                n_perturbed_zeros=len(target.perturbed_zero),
            )
        )
    return pd.DataFrame(rows)


def draws_for(dataset, n):
    return np.random.default_rng([1729, kd.SCOPES.index(dataset)]).integers(0, n, (2000, n))


def summarize(table):
    rows = []
    for dataset in DATASETS:
        part = table[table.dataset == dataset]
        genes = part[part.method == SF].gene.tolist()
        assert genes == sorted(genes)
        draws = draws_for(dataset, len(genes))
        np.save(OUT / f"{dataset}_target_draws.npy", draws)
        reference = part[part.method == SF].set_index("gene").loc[genes]
        for method in part.method.drop_duplicates():
            frame = part[part.method == method].set_index("gene").loc[genes]
            for adjustment in ADJUSTMENTS:
                values = frame[adjustment].to_numpy()
                boot = np.nanmean(values[draws], axis=1)
                difference = reference[adjustment].to_numpy() - values
                paired = np.nanmean(difference[draws], axis=1)
                lo, hi = np.nanpercentile(boot, [2.5, 97.5])
                dlo, dhi = np.nanpercentile(paired, [2.5, 97.5])
                rows.append(
                    dict(
                        dataset=dataset,
                        method=method,
                        adjustment=adjustment,
                        value=np.nanmean(values),
                        ci_low=lo,
                        ci_high=hi,
                        bootstrap_se=np.nanstd(boot, ddof=1),
                        safe_fusion_labels_minus_method=np.nanmean(difference),
                        difference_ci_low=dlo,
                        difference_ci_high=dhi,
                        n_targets=len(genes),
                        finite_targets=int(np.isfinite(values).sum()),
                        finite_draws=int(np.isfinite(boot).sum()),
                    )
                )
    return pd.DataFrame(rows)


def main():
    frames = []
    for dataset in DATASETS:
        inputs, screen, targets, library = setup(dataset)
        hybrid = ad.read_h5ad(inputs.deploy / "hybrid.h5ad")
        assert list(hybrid.obs_names.astype(str)) == screen.cell_ids.tolist()
        assert np.array_equal(hybrid.obs.target.astype(str).to_numpy(), screen.target)
        scores = {SF: kd.selector_score_matrix(inputs.selector_scores[SF], screen.recorded.shape)}
        for name in ("knn_condition", "scvi_condition"):
            scores[name] = kd.count_scale_imputation(
                inputs.deploy / "methods" / kd.TEACHER_VALUES[name], screen, library
            )
        scores["label_detection"], _ = baselines.expected_detection(
            hybrid.layers["corrupted_counts"], screen.split == "development", screen.target, library
        )
        for variant in ("knn", "scvi"):
            scores["selector_" + variant] = kd.selector_score_matrix(
                OUT.parent / "deployment" / dataset / variant / "selected_gene_scores.parquet", screen.recorded.shape
            )
        frames += [evaluate(dataset, name, score, screen, targets, library) for name, score in scores.items()]
        del hybrid, scores, screen
        gc.collect()
    frame = pd.concat(frames, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "all_per_target.csv", index=False)
    summary = summarize(frame)
    summary.to_csv(OUT / "all_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
