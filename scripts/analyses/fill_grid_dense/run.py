import copy
import json
from pathlib import Path
import subprocess
import sys

sys.path[:0] = ["scripts", "src"]
import anndata as ad
import numpy as np
import pandas as pd
import count_downstream_thinning as thin
from selector_attribution import exact_topk
from safefusion_benchmark.imputations import write_imputation

OUT = Path.cwd() / "artifacts/paper_evidence/transductive_analyses/fill_grid_dense"
BASE = Path("artifacts/paper_evidence/transductive_analyses/transductive_downstream")
EXTRA = Path("artifacts/paper_evidence/transductive_analyses/thinning_and_scale/thinning")
D = [d for d in json.loads((BASE / "manifest.json").read_text()) if d["design"] == "thinning"]
METHODS = ["detection", "transductive", "svd", "magic", "scvi", "alra", "selector_scvi", "selector_magic"]
PCTS = [0.25, 0.35, 0.5, 0.7, 1, 1.4, 2, 2.5, 3, 4, 5, 7, 10]
SPECS = {
    "colon": [("Marker AUPRC", "canonical_marker_pr_auc"), ("Reference mapping F1", "cell_identity_macro_f1")],
    "pancreas": [("Marker AUPRC", "canonical_marker_pr_auc"), ("Reference mapping F1", "cell_identity_macro_f1")],
    "zebrafish": [("Dynamics", "dynamic_gene_spearman"), ("Stage error", "stage_rank_mae")],
    "norman_crispra": [("Edge AUPRC", "edge_pr_auc_q10")],
}
LABELS = [
    "Safe Fusion, detection-weighted",
    "Safe Fusion, fused",
    "SVD",
    "MAGIC",
    "scVI",
    "ALRA",
    "Selector on scVI",
    "Selector on MAGIC",
]
TITLES = [
    "Colon marker AUPRC",
    "Colon mapping F1",
    "Pancreas marker AUPRC",
    "Pancreas mapping F1",
    "Zebrafish dynamics",
    "Zebrafish stage error",
    "Norman edge AUPRC",
]


def name(method, pct):
    return f"{method}_{pct:g}pct"


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def summarize(values, pcts):
    thin.METHODS = dict(zip(METHODS, METHODS))
    thin.PCTS = pcts

    thin.method_names = lambda: [name(m, p) for m in METHODS for p in pcts]
    thin.split_name = lambda n: (n.rsplit("_", 1)[0], float(n.rsplit("_", 1)[1].removesuffix("pct")))
    return thin.summarize_units(values, 2000, 1729)


def unit(stage, index):
    pcts = [1, 10] if stage == "main" else [0.25, 0.35, 0.5, 0.7, 1.4, 2, 2.5, 3, 4, 5, 7]
    d = D[index]
    p = Path(d["dir"])
    key = d["key"]
    dest = OUT / stage / key
    dest.mkdir(parents=True, exist_ok=False)
    a = ad.read_h5ad(p / "recorded.h5ad")
    recorded = thin.dense(a.layers["corrupted_counts"]).astype(np.float32)
    split = pd.read_parquet(p / "splits.parquet").set_index("cell_id").loc[a.obs_names, "split"].to_numpy()
    test = split == "test"
    hybrid = ad.read_h5ad(p / "hybrid.h5ad")
    assert np.array_equal(recorded[test], thin.dense(hybrid.layers["corrupted_counts"])[test])
    del hybrid
    rows, cols = np.where((recorded == 0) & test[:, None])
    saved = np.load(p / "transductive/selector/detection.npz")
    assert np.array_equal(saved["rows"], rows) and np.array_equal(saved["cols"], cols)
    for method in METHODS:
        oldroot = EXTRA / key if method in METHODS[5:] else p
        template = oldroot / name(method, 1) / "metadata.json"
        meta = json.loads(template.read_text())
        if method in ["detection", "transductive"]:
            source = p / "transductive/safe_fusion"
            score = saved["scores"]
        elif method == "svd":
            source = p / "inductive/svd_impute"
        elif method == "alra":
            source = EXTRA / key / "alra"
        else:
            source = p / "transductive" / f"{method.removeprefix('selector_')}_inductive"
        source_meta = json.loads((source / "metadata.json").read_text())
        assert source_meta["cell_ids"] == a.obs_names.astype(str).tolist()
        assert source_meta["gene_ids"] == a.var_names.astype(str).tolist()
        assert source_meta["scale"] == "counts"
        value = np.load(source / "mean.npy", mmap_mode="r")[rows, cols]
        if method not in ["detection", "transductive"]:
            value = np.maximum(value, 0)
            score = value
        if method.startswith("selector_"):
            scores_path = EXTRA / key / method / "test_scores.npz"
            scores = np.load(scores_path)
            assert np.array_equal(scores["rows"], rows) and np.array_equal(scores["cols"], cols)
            score = scores["score"]
        assert np.isfinite(score).all() and np.isfinite(value).all()
        if method == "detection":
            value = value * saved["detection"]
        for pct in pcts:
            selected = exact_topk(score, max(1, round(pct / 100 * len(rows))))
            result = recorded.copy()
            result[rows[selected], cols[selected]] = value[selected]
            assert np.array_equal(result[~test], recorded[~test])
            assert np.array_equal(result[recorded > 0], recorded[recorded > 0])
            assert selected.sum() == max(1, round(pct / 100 * len(rows)))
            m = copy.deepcopy(meta)
            m["method"] = name(method, pct)
            m["parameters"]["fill_fraction"] = pct / 100
            m["parameters"]["fill_grid"] = dict(source_imputation=str(source), saved_scores=True, refitted=False)
            decision = m["parameters"].get("decision_layer")
            if decision:
                decision.update(fill_budget=pct / 100, threshold=float(np.min(score[selected])))
                decision.pop("calibration_threshold", None)
            write_imputation(dest / name(method, pct), result, m)
        print(key, method, "fills complete", flush=True)
    methods = sum((["--method", f"{name(m, pct)}={dest / name(m, pct)}"] for m in METHODS for pct in pcts), [])
    args = [
        "--truth",
        p / "truth.h5ad",
        "--corrupted",
        p / "recorded.h5ad",
        "--splits",
        p / "splits.parquet",
        *methods,
        "--output-dir",
        dest / "evaluation",
        "--bootstrap",
        2000,
        "--seed",
        1729,
        "--allow-transductive",
    ]
    if key.startswith("pancreas"):
        script = BASE / "code/pancreas_fold.py"
        args += ["--coordinates", p / "empty_coordinates.parquet", "--fold", key[-1]]
    elif key.startswith("colon"):
        script = Path("scripts/evaluate_colon_donor_biology.py")
        args += ["--coordinates", p / "empty_coordinates.parquet", "--marker-panel", "source"]
    elif key == "zebrafish":
        script = Path("scripts/evaluate_trajectory_preservation.py")
    else:
        script = Path("scripts/evaluate_interventional_grn.py")
        args += [
            "--dataset",
            "norman_crispra",
            "--intervention",
            "gain_of_function",
            "--publication-doi",
            "10.1126/science.aax4438",
        ]
    cmd = [".venv/bin/python", str(script), *map(str, args)]
    subprocess.run(cmd, check=True)
    (dest / "DONE").write_text("completed\n")
