from pathlib import Path
import argparse
import gc
import json
import sys

sys.path[:0] = ["scripts", "scripts/standard_imputers", "src"]
import anndata as ad
import numpy as np
import pandas as pd
import evaluate_knockdown_zero_analyses as kd
from selector_attribution import exact_topk

OUT = Path("artifacts/paper_evidence/transductive_analyses/label_baselines/screens")
VIEW = Path("artifacts/paper_evidence/transductive_analyses/transductive_references/knockdown/evaluation_inputs")
DATASETS = ("adamson_crispri", "papalexi_eccite", "norman_crispra")
LABELS = {
    "knn_condition": "Weighted kNN teacher, labels",
    "scvi_condition": "scVI teacher, labels",
    "label_detection": "Per-label expected-count detection",
    "safe_fusion_condition": "Safe Fusion, labels",
}


def teacher_ranking(name, value, screen):

    rows, cols = np.where((screen.recorded == 0) & screen.test[:, None])
    scores = np.maximum(value[rows, cols], 0.0)
    order = np.full(screen.recorded.shape, np.inf, dtype=np.float32)
    for pct in reversed(kd.FRACTIONS):
        chosen = exact_topk(scores, max(1, int(round(pct / 100 * len(scores))))) & (scores > 0)
        order[rows[chosen], cols[chosen]] = pct
    return kd.Method(name, order, value, value, None)


def expected_detection(counts, fitting, labels, library):

    probabilities = np.zeros(counts.shape, dtype=np.float64)
    details = []
    for label in sorted(set(labels)):
        fit = fitting & (labels == label)
        if not fit.any():
            raise ValueError(f"No fitting cells for label {label}")
        totals = np.asarray(counts[fit].sum(axis=0, dtype=np.float64)).ravel().astype(np.float64)
        if not totals.sum() > 0:
            raise ValueError(f"Zero fitting library for label {label}")
        members = labels == label
        probabilities[members] = -np.expm1(-library[members, None] * (totals / totals.sum())[None, :])
        details.append(dict(label=str(label), fitting_cells=int(fit.sum()), fitting_counts=float(totals.sum())))
    assert np.isfinite(probabilities).all()
    return probabilities, details


def main():
    args = argparse.Namespace(
        deploy_root=str(VIEW / "deployment"),
        analysis_root=str(VIEW / "analysis"),
        norman_root=str(VIEW / "norman"),
        norman_benchmark="artifacts/paper_evidence/benchmark_builds/fold_specific/norman_crispra",
    )
    rows = []
    for dataset in DATASETS:
        inputs = kd.screen_inputs(dataset, args)
        screen = kd.load_screen(dataset, inputs.deploy, inputs.splits, inputs.prepared)
        targets = kd.eligible_targets(screen, 0.2)
        assert len(targets) == dict(zip(DATASETS, [26, 6, 41]))[dataset]
        library = screen.recorded.sum(axis=1, dtype=np.float64)
        orders = kd.first_fill_order(screen, inputs.deploy)
        methods = {
            "safe_fusion_condition": kd.Method(
                "safe_fusion_condition", orders["safe_fusion_condition"], None, None, None
            )
        }
        for name in ["knn_condition", "scvi_condition"]:
            value = kd.count_scale_imputation(inputs.deploy / "methods" / kd.TEACHER_VALUES[name], screen, library)
            methods[name] = teacher_ranking(name, value, screen)
        hybrid = ad.read_h5ad(inputs.deploy / "hybrid.h5ad")
        assert hybrid.obs_names.astype(str).tolist() == screen.cell_ids.tolist()
        assert np.array_equal(hybrid.obs["target"].astype(str).to_numpy(), screen.target)
        prepared_axis = ad.read_h5ad(inputs.prepared, backed="r")
        assert hybrid.var_names.astype(str).tolist() == prepared_axis.var_names.astype(str).tolist()
        prepared_axis.file.close()
        for name in ["knn_condition", "scvi_condition"]:
            metadata = json.loads((inputs.deploy / "methods" / kd.TEACHER_VALUES[name] / "metadata.json").read_text())
            assert metadata["gene_ids"] == hybrid.var_names.astype(str).tolist()
        fitting = screen.split == "development"
        assert fitting.any() and not np.any(fitting & screen.test)
        probability, _ = expected_detection(hybrid.layers["corrupted_counts"], fitting, screen.target, library)
        methods["label_detection"] = teacher_ranking("label_detection", probability, screen)
        for item in targets:
            y = kd.likely_dropout_labels(screen, item)
            for name, method in methods.items():
                order = method.order[item.cells, item.g]
                score = np.where(np.isfinite(order), 11 - order, 0.0)
                strata, pairs = kd.stratified_auroc(y, score, np.log(library[item.cells]), 5)
                rows.append(
                    dict(
                        dataset=dataset,
                        gene=item.gene,
                        method=name,
                        none=kd.auroc(y, score),
                        depth_strata=strata,
                        strata_pair_share=pairs,
                        n_control_zeros=len(item.control_zero),
                        n_perturbed_zeros=len(item.perturbed_zero),
                    )
                )
        del screen, hybrid, methods, orders, probability, value
        gc.collect()
    per_target = pd.DataFrame(rows)
    per_target.to_csv(OUT / "baseline_per_target.csv", index=False)
    summary = []
    for dataset in DATASETS:
        data = per_target[per_target.dataset == dataset]
        genes = data.gene.drop_duplicates().tolist()
        draws = np.random.default_rng([1729, kd.SCOPES.index(dataset)]).integers(0, len(genes), size=(2000, len(genes)))
        reference = data[data.method == "safe_fusion_condition"].set_index("gene").loc[genes]
        for name in LABELS:
            part = data[data.method == name].set_index("gene").loc[genes]
            for metric in ["none", "depth_strata"]:
                est, low, high = kd.interval(part[metric].to_numpy(), draws)
                diff, dlow, dhigh = kd.interval((reference[metric] - part[metric]).to_numpy(), draws)
                summary.append(
                    dict(
                        dataset=dataset,
                        method=name,
                        adjustment=metric,
                        n_targets=len(genes),
                        value=est,
                        ci_low=low,
                        ci_high=high,
                        safe_fusion_labels_minus_method=diff,
                        difference_ci_low=dlow,
                        difference_ci_high=dhigh,
                    )
                )
    result = pd.DataFrame(summary)
    result.to_csv(OUT / "baseline_summary.csv", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
