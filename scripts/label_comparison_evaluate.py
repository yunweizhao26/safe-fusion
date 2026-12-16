import argparse
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path.cwd()
OUT = ROOT / "artifacts/paper_evidence/additional_analyses/label_comparators"
LABELS = ROOT / "artifacts/paper_evidence/transductive_analyses/label_baselines"
sys.path.insert(0, str(ROOT / "scripts"))
from masked_f1_units import load_unit, unit_counts, UNIT_FRACTIONS
from paired_masked_f1_bootstrap import unit_arrays, pooled_f1


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


masked = module("label_masked", ROOT / "scripts/analyses/label_baselines/masked/evaluate.py")
sex = module("label_sex", ROOT / "scripts/analyses/label_baselines/sex/evaluate.py")
METHODS = ["safe_fusion_labels", "selector_knn_labels", "selector_scvi_labels"]


def scores_at(path, rows, cols, n_genes):
    frame = pd.read_parquet(path, filters=[("split", "==", "test")])
    idx = frame.cell_index.to_numpy(dtype=np.int64) * n_genes + frame.gene_index.to_numpy()
    order = np.argsort(idx)
    target = rows * n_genes + cols
    assert np.array_equal(idx[order], target), str(path)
    return frame.selector_score.to_numpy()[order]


def masked_metrics(dataset):
    dest = OUT / "masked_metrics" / dataset
    dest.mkdir(parents=True, exist_ok=False)
    all_counts, positives, groups = [], [], []
    scores = {m: [] for m in METHODS}
    for unit in masked.units_for(dataset):
        data = load_unit(unit)
        cells = np.flatnonzero(data.split == "test")
        rr, cols = np.where(data.counts[cells] == 0)
        rows = cells[rr]
        labels = data.masked[rows, cols]
        biological = data.unit_labels[rows]
        groups.append(np.array([unit.key + ":" + str(n) for n in biological]))
        positives.append(labels)
        for method, variant in zip(METHODS, ["full", "knn", "scvi"]):
            base = LABELS / "masked/refit" / unit.key if variant == "full" else OUT / "masked" / unit.key / variant
            scores[method].append(scores_at(base / "selected_gene_scores.parquet", rows, cols, data.counts.shape[1]))
            order = np.argsort(-scores[method][-1], kind="stable")
            rank = np.empty_like(order)
            rank[order] = np.arange(order.size)
            for fraction in UNIT_FRACTIONS:
                selected = rank < max(1, round(fraction * order.size))
                counts = unit_counts(selected, labels, biological)
                counts["unit"] = unit.key + ":" + counts.unit.astype(str)
                all_counts.append(counts.assign(dataset=dataset, fold=unit.key, method=method, fraction=fraction))
    frame = pd.concat(all_counts, ignore_index=True)
    frame.to_csv(dest / "unit_counts.csv", index=False)
    names, codes = np.unique(np.concatenate(groups), return_inverse=True)
    y = np.concatenate(positives)
    draws = np.random.default_rng(1729).integers(0, len(names), (2000, len(names)))
    weights = np.vstack([np.ones(len(names), dtype=np.int32), [np.bincount(d, minlength=len(names)) for d in draws]])
    samples = {}
    result = []
    for method in METHODS:
        arrays = unit_arrays(frame[frame.method == method], list(names))

        def f1(index):
            return float(
                pooled_f1(
                    arrays["n_selected"][index], arrays["n_true_positive"][index], arrays["n_masked_positives"][index]
                ).mean()
            )

        f = np.r_[f1(slice(None)), [f1(d) for d in draws]]
        score = np.concatenate(scores[method])
        ap = masked.compiled_ap(score, y, codes, weights)
        np.testing.assert_allclose(ap[0], average_precision_score(y, score), atol=1e-12, rtol=0)
        samples[method] = {"mean_masked_f1": f, "average_precision": ap}
        for metric, values in samples[method].items():
            low, high = np.quantile(values[1:], [0.025, 0.975])
            row = dict(
                dataset=dataset,
                method=method,
                metric=metric,
                estimate=values[0],
                ci_low=low,
                ci_high=high,
                n_units=len(names),
                n_candidates=len(y),
                n_masked_positives=int(y.sum()),
            )
            delta = samples[METHODS[0]][metric] - values
            row.update(
                difference=delta[0],
                difference_ci_low=np.quantile(delta[1:], 0.025),
                difference_ci_high=np.quantile(delta[1:], 0.975),
            )
            result.append(row)
    pd.DataFrame(result).to_csv(dest / "results.csv", index=False)
    np.savez(
        dest / "bootstrap.npz",
        draws=draws,
        units=names,
        **{f"{m}_{k}": v for m, metrics in samples.items() for k, v in metrics.items()},
    )
    print(pd.DataFrame(result).to_string(index=False), flush=True)


def tissue_metrics(tissue):
    dest = OUT / "sex" / tissue
    dest.mkdir(parents=True, exist_ok=False)
    source = LABELS / "sex" / tissue
    table = pd.read_parquet(source / "transductive_expected_count_scores.parquet")
    donors = pd.read_csv(source / "donor_sex.csv", dtype={"donor": str})
    for unit, ix in table.groupby("unit").groups.items():
        for variant in ["knn", "scvi"]:
            path = OUT / "deployment" / unit / variant
            scores = pd.read_parquet(path / "selected_gene_scores.parquet")
            scores = scores[scores.split == "test"].set_index(["cell_index", "gene_index"]).selector_score
            table.loc[ix, f"score:selector_{variant}_labels"] = scores.loc[
                list(zip(table.loc[ix, "cell_index"], table.loc[ix, "gene_index"]))
            ].to_numpy()
    donors.to_csv(dest / "donor_sex.csv", index=False)
    methods = [
        "safe_fusion_donor",
        "graph_smooth_donor",
        "scvi_donor",
        "transductive_expected_count",
        "selector_knn_labels",
        "selector_scvi_labels",
    ]
    result, draws = sex.ranking_summary(table, methods, donors, "expression_sex")
    result.insert(0, "dataset", tissue)
    result.to_csv(dest / "results.csv", index=False)
    np.save(dest / "draws.npy", draws)
    table.to_parquet(dest / "scores.parquet", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["masked", "sex"])
    p.add_argument("dataset")
    a = p.parse_args()
    (masked_metrics if a.stage == "masked" else tissue_metrics)(a.dataset)
