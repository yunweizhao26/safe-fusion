import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
BASE = ROOT / "artifacts/paper_evidence/transductive_analyses"
OUT = BASE / "main_tables"
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from disease_control_common import stratified_draws
from count_downstream_thinning import unit_draws

DRAWS, SEED = 2000, 1729
FRACTIONS = np.arange(1, 11) / 100
ROWS, BOOT = [], {}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bootstrap_auc = load_module("label_sex", ROOT / "scripts/analyses/label_baselines/sex/evaluate.py").bootstrap_auc


def add(table, method, column, point, samples, n_units):
    samples = np.asarray(samples, dtype=float)
    assert samples.shape == (DRAWS,) and np.isfinite(samples).all()
    low, high = np.quantile(samples, [0.025, 0.975])
    ROWS.append(
        dict(
            table=table,
            method=method,
            column=column,
            mean=float(point),
            bootstrap_se=float(np.std(samples, ddof=1)),
            ci_low=float(low),
            ci_high=float(high),
            excludes_zero=bool(low > 0 or high < 0),
            n_units=int(n_units),
        )
    )
    BOOT[f"{table}|{method}|{column}"] = samples


def mean_f1(frame, method):
    part = frame[(frame.method == method) & frame.fraction.isin(FRACTIONS)]
    units = sorted(part.unit.unique())
    selected, hits, positives = [
        part.pivot(index="unit", columns="fraction", values=column).loc[units, FRACTIONS].to_numpy()
        for column in ["n_selected", "n_true_positive", "n_masked_positives"]
    ]
    draws = np.random.default_rng(SEED).integers(0, len(units), size=(DRAWS, len(units)))
    point = np.mean(200 * hits.sum(0) / (selected.sum(0) + positives.sum(0)))
    samples = np.mean(200 * hits[draws].sum(1) / (selected[draws].sum(1) + positives[draws].sum(1)), axis=1)
    return point, samples, len(units)


def masked_f1():
    added = pd.read_parquet(OUT / "unit_counts.parquet")
    sources = {
        "Safe Fusion": "Safe Fusion (transductive)",
        "ALRA": "ALRA (transductive)",
        "SVD": "SVD (transductive)",
        "Weighted kNN": "Weighted kNN (transductive)",
    }
    for dataset, key in [("Pancreas", "Pancreas"), ("Colon", "Colon"), ("CRISPRa", "norman_crispra")]:
        transductive = pd.read_parquet(BASE / "transductive_comparators/evaluate" / dataset / "unit_counts.parquet")
        main = pd.read_parquet(BASE / "transductive_main/masked" / dataset / "unit_counts.parquet")
        for method, name in sources.items():
            add("Masked F1", method, dataset, *mean_f1(transductive, name))
        for method in ["EnImpute", "DCA", "scImpute", "scRecover"]:
            add("Masked F1", method, dataset, *mean_f1(added[added.dataset == dataset], method))
        for method in ["MAGIC", "scVI", "SAVER", "scGPT"]:
            add("Masked F1", method, dataset, *mean_f1(main, method))
        base = BASE / "label_baselines/masked" / key
        report = json.loads((base / "report.json").read_text())
        saved = np.load(base / "bootstrap_draws.npz")
        for method, name in [
            ("Safe Fusion, labels", "safe_fusion_labels"),
            ("Weighted kNN, labels", "weighted_knn_labels"),
        ]:
            add(
                "Masked F1",
                method,
                dataset,
                100 * report["mean_masked_f1"][name][0],
                100 * saved["f1_" + name],
                report["n_units"],
            )
        if dataset == "CRISPRa":
            name = next(
                k
                for k in report["mean_masked_f1"]
                if k not in ["safe_fusion_labels", "weighted_knn_labels", "scvi_labels"]
            )
            point, samples = report["mean_masked_f1"][name][0], saved["f1_" + name]
        else:
            base = BASE / "label_baselines/masked/supplementary" / dataset
            point = json.loads((base / "report.json").read_text())["mean_masked_f1"][0]
            samples = np.load(base / "bootstrap_draws.npz")["f1"]
        add("Masked F1", "Per-label expected count", dataset, 100 * point, 100 * samples, report["n_units"])


def known_zeros():
    source = BASE / "curves_and_replicates/zero_controls"
    methods = [
        "Safe Fusion, labels",
        "Safe Fusion",
        "scVI",
        "MAGIC",
        "EnImpute",
        "SVD",
        "Weighted kNN",
        "ALRA",
        "SAVER",
        "DCA",
        "scImpute",
        "Weighted kNN, labels",
        "Per-label expected count",
    ]
    for dataset, column in [("adamson_crispri", "CRISPRi"), ("norman_crispra", "CRISPRa")]:
        frame = pd.read_csv(source / f"{dataset}_per_target.csv")
        frame = frame[(frame.adjustment == "none") & (frame.score_type == "continuous")]
        genes = frame.gene.drop_duplicates().tolist()
        draws = np.load(source / f"{dataset}_draws.npy")
        for method in methods:
            values = frame[frame.method == method].set_index("gene").loc[genes].auroc.to_numpy()
            add("Known zeros", method, column, values.mean(), values[draws].mean(1), len(genes))
    names = {
        "Safe Fusion, labels": "safe_fusion_donor",
        "Safe Fusion": "safe_fusion",
        "Weighted kNN, labels": "graph_smooth_donor",
        "Per-label expected count": "transductive_expected_count",
    }
    for tissue, column in [("pancreas", "Pancreas sex"), ("colon", "Colon sex")]:
        frame = pd.read_parquet(source / f"{tissue}_zero_scores.parquet")
        donors = pd.read_csv(BASE / "label_baselines/sex" / tissue / "donor_sex.csv", dtype={"donor": str}).sort_values(
            "donor"
        )
        draws = stratified_draws(donors.sex.to_numpy(), DRAWS, SEED)
        weights = np.vstack([np.ones(len(donors)), [np.bincount(d, minlength=len(donors)) for d in draws]])
        codes = pd.Categorical(frame.donor.astype(str), categories=donors.donor.tolist()).codes
        assert (codes >= 0).all()
        labels = (frame.kind == "recorded zero, expressing sex").to_numpy().astype(int)
        for method in methods:
            scores = frame["score:" + names.get(method, method)].to_numpy()
            values = np.concatenate(
                [
                    bootstrap_auc(labels, scores, codes, weights[i : i + 100], np.zeros(len(frame), int))
                    for i in range(0, len(weights), 100)
                ]
            )
            add("Known zeros", method, column, values[0], values[1:], len(donors))


def thinning_error():
    values = pd.concat(
        [
            pd.read_csv(BASE / "transductive_downstream/summary/thinning_unit_values.csv"),
            pd.read_csv(BASE / "thinning_and_scale/thinning/unit_values.csv").query("matrix == 'alra_1pct'"),
        ],
        ignore_index=True,
    )
    endpoints = [
        ("colon", "Marker AUPRC", "Colon marker AUPRC"),
        ("colon", "Reference mapping F1", "Colon mapping F1"),
        ("pancreas", "Marker AUPRC", "Pancreas marker AUPRC"),
        ("pancreas", "Reference mapping F1", "Pancreas mapping F1"),
        ("zebrafish", "Dynamics", "Zebrafish dynamics"),
        ("zebrafish", "Stage error", "Zebrafish stage error"),
        ("norman_crispra", "Edge AUPRC", "Norman edge AUPRC"),
    ]
    for dataset, endpoint, column in endpoints:
        frame = values[(values.dataset == dataset) & (values.endpoint == endpoint)].copy()
        frame["unit"] = frame.unit.astype(str)
        table = frame.pivot(index="unit", columns="matrix", values="value")
        metadata = frame.drop_duplicates("unit").set_index("unit").loc[table.index]
        reference, raw = metadata.unthinned.to_numpy(), table.corrupted_raw.to_numpy()
        draws = unit_draws(metadata.stratum.to_numpy(), DRAWS, SEED)
        for method, name in [
            ("Safe Fusion, weighted", "detection"),
            ("SVD", "svd"),
            ("MAGIC", "magic"),
            ("scVI", "scvi"),
            ("ALRA", "alra"),
        ]:
            reduction = np.abs(raw - reference) - np.abs(table[name + "_1pct"].to_numpy() - reference)
            add(
                "Thinning error reduction",
                method,
                column,
                100 * np.nanmean(reduction),
                100 * np.nanmean(reduction[draws], axis=1),
                np.isfinite(reduction).sum(),
            )


masked_f1()
known_zeros()
thinning_error()
OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(ROWS).to_csv(OUT / "estimates.csv", index=False)
np.savez_compressed(OUT / "bootstrap_draws.npz", **BOOT)
print(len(ROWS), "estimates")
