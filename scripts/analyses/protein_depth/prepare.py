import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import anndata as ad
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata

ROOT = Path.cwd()
B = ROOT / "artifacts/paper_evidence/transductive_analyses"
O = B / "protein_depth"
sys.path.insert(0, str(ROOT / "scripts"))
import selector_attribution as a
import calibrated_selective_fill as p


def config(kind):
    if kind == "hao":
        base = B / "protein_multi/blood_pairs"
        return dict(
            base=base,
            corrupted=base / "prepared/deploy/hybrid.h5ad",
            truth=base / "prepared/truth.h5ad",
            coordinates=base / "prepared/deploy/coordinates.parquet",
            splits=base / "prepared/deploy/splits.parquet",
            teachers=base / "teachers",
            selector=base / "selector",
            last="scvi",
            wrapper=ROOT / "scripts/analyses/protein_multi/selector.py",
        )
    if kind == "papalexi_small":
        base = B / "transductive_references/protein_papalexi"
        return dict(
            base=base,
            corrupted=base / "corrupted.h5ad",
            truth=ROOT / "external_data/prepared/papalexi_eccite_crossmodal.h5ad",
            coordinates=base / "coordinates.parquet",
            splits=base / "splits.parquet",
            teachers=base,
            selector=base / "mlp_selector",
            last="scvi_counts",
            wrapper=None,
        )
    base = B / "protein_full/full"
    return dict(
        base=base,
        corrupted=base / "corrupted.h5ad",
        truth=base / "prepared.h5ad",
        coordinates=base / "coordinates.parquet",
        splits=base / "splits.parquet",
        teachers=base / "teachers",
        selector=B / "protein_full_evaluation/full/selector",
        last="scvi_counts",
        wrapper=ROOT / "scripts/analyses/protein_full/selector.py",
    )


class Captured(Exception):
    pass


def reconstruct(kind, cfg):
    dest = O / "inputs" / f"model_{kind}.joblib"
    if dest.exists():
        return joblib.load(dest)
    candidates = [
        f
        for f in cfg["selector"].rglob("*")
        if f.is_file() and f.suffix in (".joblib", ".pkl", ".pickle", ".pt", ".pth")
    ]
    assert not candidates, f"Saved selector exists; must reuse it: {candidates}"
    if cfg["wrapper"]:
        spec = importlib.util.spec_from_file_location("original_sampling", cfg["wrapper"])
        wrapper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wrapper)
        a.stratified_fit_indices = wrapper.fit_indices
    saved = {}

    def capture(model, scaler, features, indices, batch_rows):
        saved.update(model=model, scaler=scaler, indices=indices)
        joblib.dump(saved, dest)
        raise Captured()

    a.predict_scores_in_batches = capture
    argv = [
        "prepare.py",
        "--corrupted",
        str(cfg["corrupted"]),
        "--truth",
        str(cfg["truth"]),
        "--coordinates",
        str(cfg["coordinates"]),
        "--splits",
        str(cfg["splits"]),
        "--fusion-imputation",
        str(cfg["base"] / "safe_fusion"),
        "--output-dir",
        str(O / "runtime" / f"preparation_{kind}"),
        "--fit-split",
        "development",
        "--architecture",
        "mlp",
        "--budget-mode",
        "apply_topk",
        "--seed",
        "1729",
    ]
    for name in ["gene_median", "svd_impute", "graph_smooth", "magic", cfg["last"]]:
        argv.extend(["--teacher-imputation", str(cfg["teachers"] / name)])
    sys.argv = argv
    try:
        p.main()
    except Captured:
        pass
    else:
        raise AssertionError("Model capture failed")
    report = json.loads((cfg["selector"] / "calibration_report.json").read_text())["models"]["mlp"]
    assert saved["model"].n_iter_ == report["model_iterations"], (saved["model"].n_iter_, report["model_iterations"])
    return saved


def logits(model, x):
    for coef, intercept in zip(model.coefs_[:-1], model.intercepts_[:-1]):
        x = np.maximum(x @ coef + intercept, 0)
    return (x @ model.coefs_[-1] + model.intercepts_[-1]).ravel()


def theta_for(cfg, gene):
    path = cfg["base"] / "scvi"

    code = "import torch,json,sys,numpy as np; s=torch.load(sys.argv[1],map_location='cpu',weights_only=False); print(json.dumps({'theta':float(np.exp(s['model_state_dict']['px_r'].numpy().astype(float))[list(s['var_names']).index(sys.argv[2])]),'settings':s['attr_dict']['init_params_']['non_kwargs']}))"
    value = json.loads(
        subprocess.check_output(
            [str(ROOT / ".conda-scvi/bin/python"), "-c", code, str(path / "model/model.pt"), gene], text=True
        )
    )
    assert value["settings"]["dispersion"] == "gene" and value["settings"]["gene_likelihood"] == "nb"
    return value["theta"]


def prepare(kind):
    cfg = config(kind)
    fitted = reconstruct(kind, cfg)
    model, scaler = fitted["model"], fitted["scaler"]
    data = ad.read_h5ad(cfg["corrupted"])
    layer = data.layers["corrupted_counts"]
    counts = p.dense(layer).astype(np.float32)
    split = pd.read_parquet(cfg["splits"]).set_index("cell_id").loc[data.obs_names.astype(str), "split"].to_numpy()
    train = split == "development"
    library = counts.sum(axis=1)
    assert np.all(library > 0)
    ref = float(np.median(library[train]))
    gene_mean = np.log1p(np.mean(counts[train], axis=0))
    gene_dropout = np.mean(counts[train] <= 0, axis=0)
    teacher_names = ["gene_median", "svd_impute", "graph_smooth", "magic", cfg["last"]]
    teachers = [np.load(cfg["teachers"] / name / "mean.npy", mmap_mode="r") for name in teacher_names]
    saved = pd.read_parquet(cfg["selector"] / "selected_gene_scores.parquet")

    for gene, block in saved.groupby("gene_id", sort=False):
        rows = data.obs_names.get_indexer(block.cell_id)
        col = data.var_names.get_loc(gene)
        assert np.all(rows >= 0)
        values = np.stack([t[rows, col] for t in teachers])
        features = a.selector_features(
            values, np.full(len(rows), gene_mean[col]), np.full(len(rows), gene_dropout[col]), np.log1p(library[rows])
        )
        pred = model.predict_proba(scaler.transform(features))[:, 1]
        np.testing.assert_allclose(pred, block.selector_score.to_numpy(), atol=1e-6, rtol=0)
    if kind == "hao":
        pairs = pd.read_csv(cfg["base"] / "selection/selected_pairs.csv")
        sources = [
            (
                f"hao_{i:03}",
                str(pair.gene),
                str(pair.protein),
                int(pair.n_train_detected),
                cfg["base"] / f"evaluation/inputs/pair_{i:03}.parquet",
            )
            for i, pair in pairs.iterrows()
        ]
    else:
        src = B / (
            "protein_full/small_panel/evaluation/pdl1_cells.parquet"
            if kind == "papalexi_small"
            else "protein_full_evaluation/full/evaluation/pdl1_cells.parquet"
        )
        truth = ad.read_h5ad(cfg["truth"])
        col = data.var_names.get_loc("CD274")
        truth_counts = truth.layers["counts"] if "counts" in truth.layers else truth.X
        detected = int((p.dense(truth_counts)[train, col] > 0).sum())
        sources = [(kind, "CD274", "PDL1", detected, src)]
    metadata = {}
    for ident, gene, antibody, detected, src in sources:
        frame = pd.read_parquet(src)
        aliases = {
            "Safe Fusion": "safe_fusion",
            "SVD": "svd",
            "Weighted kNN": "weighted_knn",
            "MAGIC": "magic",
            "scVI": "scvi",
            "scVI P(X>0)": "p_nonzero",
            "Library size": "library_size",
            "SF mu": "fused_value",
            "SF mu/library": "mu_per_library",
            "SF d*mu": "d_times_mu",
            "adt_clr": "protein",
        }
        frame = frame.rename(columns=aliases)
        rows = data.obs_names.get_indexer(frame.cell_id)
        col = data.var_names.get_loc(gene)
        assert np.all(rows >= 0) and np.all(counts[rows, col] == 0) and np.all(split[rows] == "test")
        frame["log_library"] = np.log1p(library[rows]).astype(float)
        frame["library_count"] = library[rows].astype(float)

        np.testing.assert_allclose(frame.library_size, frame.log_library, atol=1e-6, rtol=0)
        if kind == "hao":
            for level in (1, 2):
                frame[f"cell_type_l{level}"] = data.obs.iloc[rows][f"celltype.l{level}"].astype(str).to_numpy()
        else:
            frame["target_baseline"] = frame.target_baseline_clr
            frame["magic"] = np.load(cfg["base"] / "magic_standard/mean.npy", mmap_mode="r")[rows, col]
            theta = theta_for(cfg, gene)
            normalized = np.load(cfg["base"] / "scvi/mean.npy", mmap_mode="r")[rows, col].astype(float)
            frame["p_nonzero"] = theta * np.log1p(normalized * library[rows] / 1e4 / theta)
        if kind != "papalexi_full":
            mu = np.asarray(np.load(cfg["base"] / "safe_fusion/mean.npy", mmap_mode="r")[rows, col], dtype=float)
            frame["fused_value"] = mu
            frame["mu_per_library"] = mu / library[rows].astype(float)
            frame["d_times_mu"] = mu * frame.safe_fusion.to_numpy().astype(float)
        values = np.stack([t[rows, col] for t in teachers])
        features = a.selector_features(
            values, np.full(len(rows), gene_mean[col]), np.full(len(rows), gene_dropout[col]), np.log1p(library[rows])
        )
        x = scaler.transform(features)
        original = model.predict_proba(x)[:, 1]
        raw_logit = logits(model, x)
        np.testing.assert_allclose(expit(raw_logit), original, atol=1e-7, rtol=0)
        np.testing.assert_allclose(original, frame.safe_fusion, atol=1e-6, rtol=0)
        fixed = a.selector_features(
            values * (ref / library[rows])[None, :],
            np.full(len(rows), gene_mean[col]),
            np.full(len(rows), gene_dropout[col]),
            np.full(len(rows), np.log1p(ref)),
        )
        np.testing.assert_array_equal(features[:, 5:7], fixed[:, 5:7])
        frame["standard_depth"] = model.predict_proba(scaler.transform(fixed))[:, 1]
        design = np.column_stack([np.ones(len(rows)), frame.log_library.to_numpy()])
        residual = raw_logit.astype(float) - design @ np.linalg.lstsq(design, raw_logit.astype(float), rcond=None)[0]
        frame["residual_logit"] = rankdata(residual)
        frame["original_logit"] = raw_logit
        methods = [
            n
            for n in [
                "safe_fusion",
                "fused_value",
                "mu_per_library",
                "d_times_mu",
                "p_nonzero",
                "svd",
                "weighted_knn",
                "magic",
                "scvi",
                "library_size",
                "svd_all_cells",
                "weighted_knn_all_cells",
                "ifng_score",
                "target_baseline",
                "cell_zero_score",
                "standard_depth",
                "residual_logit",
            ]
            if n in frame
        ]
        assert np.isfinite(frame[methods]).all().all()
        frame.to_parquet(O / "inputs" / f"{ident}.parquet", index=False)
        metadata[ident] = dict(
            id=ident,
            gene=gene,
            antibody=antibody,
            n_train_detected=detected,
            methods=methods,
            source=str(src.relative_to(ROOT)),
            reference_library=ref,
            bootstrap="cells_within_donor" if kind == "hao" else "target_clusters",
        )
    (O / "inputs" / f"metadata_{kind}.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["hao", "papalexi_small", "papalexi_full", "merge"])
    args = parser.parse_args()
    if args.kind == "merge":
        meta = {}
        for kind in ["hao", "papalexi_small", "papalexi_full"]:
            meta.update(json.loads((O / "inputs" / f"metadata_{kind}.json").read_text()))
        assert len(meta) == 43
        (O / "inputs/metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    else:
        prepare(args.kind)
