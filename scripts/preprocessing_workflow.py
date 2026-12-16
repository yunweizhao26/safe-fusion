#!/usr/bin/env python3
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/paper_evidence/additional_analyses/preprocessing"
PY = ROOT / ".venv/bin/python"
sys.path.insert(0, str(ROOT / "src"))
TEACHERS = {
    "Gene median": "gene_median",
    "SVD": "svd_impute",
    "Weighted kNN": "graph_smooth",
    "MAGIC": "magic",
    "scVI": "scvi",
}
METHODS = [
    "Safe Fusion (transductive)",
    "SVD",
    "Weighted kNN",
    "ALRA",
    "SAVER",
    "MAGIC",
    "scVI",
    "scGPT",
    "DCA",
    "EnImpute",
    "scImpute",
    "scRecover",
]
COMPARATORS = {
    "ALRA": "alra",
    "SAVER": "saver",
    "scGPT": "scgpt",
    "DCA": "dca",
    "EnImpute": "enimpute",
    "scImpute": "scimpute",
    "scRecover": "screcover",
}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def run(script, *args, python=PY):
    command = [str(python), str(ROOT / script), *map(str, args)]
    print(json.dumps({"command": command}), flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def tasks():
    return json.loads((OUT / "tasks.json").read_text())


def path(t):
    return OUT / t["setting"] / t["unit"]["key"]


def unit(t):
    return json.loads((path(t) / "unit.json").read_text())


def initialize():
    base = json.loads((OUT / "units_manifest.json").read_text())
    configs = [
        dict(setting="hvg600", hvg=600, datasets=["Pancreas", "Colon"]),
        dict(setting="hvg2400", hvg=2400, datasets=["Pancreas", "Colon"]),
        dict(setting="hvg2000", hvg=2000, datasets=["CRISPRa"]),
        dict(setting="pc20", components=20),
        dict(setting="pc100", components=100),
        dict(setting="log1p_median", normalization="log1p_median"),
        dict(setting="sqrt_cpm", normalization="sqrt_cpm"),
        dict(setting="batch_scvi", batch_scvi=True, datasets=["Pancreas", "Colon"]),
        dict(setting="batch_harmony", harmony=True, datasets=["Pancreas", "Colon"]),
        dict(setting="batch_both", batch_scvi=True, harmony=True, datasets=["Pancreas", "Colon"]),
    ]
    jobs = []
    for config in configs:
        for entry in base:
            if entry["dataset"] not in config.get("datasets", ["Pancreas", "Colon", "CRISPRa"]):
                continue
            task = {**config, "unit": entry, "index": len(jobs)}
            jobs.append(task)
    write(OUT / "tasks.json", jobs)
    for t in jobs:
        u = copy.deepcopy(t["unit"])
        d = path(t)
        if "hvg" in t:
            u.update(
                truth=str(d / "prepared.h5ad"),
                corrupted=str(d / "corrupted.h5ad"),
                coordinates=str(d / "coordinates.parquet"),
            )
            u["imputations"] = {name: str(d / "comparators" / slug) for name, slug in COMPARATORS.items()}
        for name, slug in TEACHERS.items():
            if slug in ["svd_impute", "graph_smooth", "gene_median"]:
                if (
                    "hvg" in t
                    or "components" in t
                    or "normalization" in t
                    or (slug == "graph_smooth" and t.get("harmony"))
                ):
                    u["imputations"][name] = str(d / "teachers" / slug)
            elif slug == "magic" and ("hvg" in t or "components" in t or "normalization" in t):
                u["imputations"][name] = str(d / "raw_magic")
            elif slug == "scvi" and ("hvg" in t or t.get("batch_scvi")):
                u["imputations"][name] = str(d / "raw_scvi")
        write(d / "unit.json", u)
    print(
        json.dumps(
            {
                "tasks": len(jobs),
                "hvg": sum("hvg" in t for t in jobs),
                "gpu": sum("hvg" in t or t.get("batch_scvi", False) for t in jobs),
            }
        )
    )


def prepare(t):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from safefusion_benchmark.corruption import corrupt_counts
    from make_mask_replicate import SPEC

    source = t["unit"]
    u = unit(t)
    d = path(t)
    truth = ad.read_h5ad(source["truth"])
    if source["dataset"] == "CRISPRa":
        fit = (
            pd.read_parquet(source["splits"]).set_index("cell_id").loc[truth.obs_names, "split"].to_numpy()
            == "development"
        )
        training = sparse.csr_matrix(truth.layers["counts"])[fit].astype(np.float64)
        mean = np.asarray(training.mean(axis=0)).ravel()
        variance = np.maximum(np.asarray(training.power(2).mean(axis=0)).ravel() - mean**2, 0)
        score = (variance - mean) / (mean + 1e-8)
        genes = np.sort(np.argsort(-score, kind="stable")[: t["hvg"]])
        assert len(genes) == t["hvg"]
        selected = truth[:, genes].copy()
        selected.write_h5ad(u["truth"])
    else:
        report = json.loads((Path(source["truth"]).parent / "prepared.report.json").read_text())
        script = (
            "scripts/prepare_pancreas_atlas.py" if source["dataset"] == "Pancreas" else "scripts/prepare_colon_atlas.py"
        )
        run(
            script,
            "--input",
            report["source"],
            "--output",
            u["truth"],
            "--report",
            d / "prepared.report.json",
            "--variable-genes",
            t["hvg"],
            "--gene-selection-splits",
            source["splits"],
            "--seed",
            1729,
        )
        selected = ad.read_h5ad(u["truth"])
    assert np.array_equal(selected.obs_names, truth.obs_names)
    counts = sparse.csr_matrix(selected.layers["counts"]).toarray().astype(np.int32)
    shared = selected.var_names.isin(truth.var_names)
    np.testing.assert_array_equal(
        counts[:, shared], sparse.csr_matrix(truth[:, selected.var_names[shared]].layers["counts"]).toarray()
    )
    coordinates = pd.read_parquet(source["coordinates"])
    coordinates = coordinates.loc[coordinates.gene_id.isin(selected.var_names)].copy()
    lookup = {g: i for i, g in enumerate(selected.var_names)}
    coordinates["gene_index"] = coordinates.gene_id.map(lookup).astype(np.int64)
    corrupted = counts.copy()
    corrupted[coordinates.cell_index.to_numpy(), coordinates.gene_index.to_numpy()] = 0
    added = np.flatnonzero(~shared)
    if len(added):
        split = pd.read_parquet(source["splits"]).set_index("cell_id").loc[selected.obs_names, "split"].to_numpy()
        newcounts, newcoords = corrupt_counts(
            counts[:, added],
            selected.obs_names.to_numpy(),
            selected.var_names[added].to_numpy(),
            selected.obs[source["unit_column"]].astype(str).to_numpy(),
            split,
            SPEC,
            1729,
        )
        corrupted[:, added] = newcounts
        newcoords["gene_index"] = added[newcoords.gene_index.to_numpy()]
        coordinates = (
            pd.concat([coordinates, newcoords], ignore_index=True)
            .sort_values(["cell_index", "gene_index"])
            .reset_index(drop=True)
        )
    original = ad.read_h5ad(source["corrupted"])
    np.testing.assert_array_equal(
        corrupted[:, shared],
        sparse.csr_matrix(original[:, selected.var_names[shared]].layers["corrupted_counts"]).toarray(),
    )
    x = ad.AnnData(X=sparse.csr_matrix(corrupted), obs=selected.obs.copy(), var=selected.var.copy())
    x.layers["corrupted_counts"] = x.X.copy()
    x.write_h5ad(u["corrupted"])
    coordinates.to_parquet(u["coordinates"], index=False)
    write(
        d / "preparation.json",
        dict(
            requested_hvg=t["hvg"],
            actual_genes=selected.n_vars,
            cells=selected.n_obs,
            shared_genes=int(shared.sum()),
            added_genes=len(added),
            masked_entries=len(coordinates),
            nonzero_entries=int((counts > 0).sum()),
            shared_masks_exact=True,
            cell_order_exact=True,
            selection_split="development",
        ),
    )


def cache(t, slug):
    root = (
        "inductive_analyses/colon_crossfit/fusion_value"
        if t["unit"]["dataset"] == "Colon"
        else "benchmark_builds/fusion_value"
    )
    return ROOT / "artifacts/paper_evidence" / root / "transductive" / t["unit"]["key"] / slug


def link(source, dest):
    if not source.exists():
        raise FileNotFoundError(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def cpu(t):
    u = unit(t)
    d = path(t)
    changed = "hvg" in t or "components" in t or "normalization" in t
    for slug in ["gene_median", "svd_impute", "graph_smooth", "magic", "scvi"]:
        destination = d / "teachers" / slug
        if (destination / "mean.npy").exists():
            continue
        if slug == "scvi":
            if "hvg" not in t and not t.get("batch_scvi"):
                link(cache(t, slug), destination)
            continue
        if slug == "gene_median" and "hvg" in t:
            run(
                "scripts/fit_safe_fusion.py",
                "--method",
                slug,
                "--transductive",
                "--input",
                u["corrupted"],
                "--coordinates",
                u["coordinates"],
                "--splits",
                u["splits"],
                "--output",
                destination,
                "--seed",
                1729,
            )
        elif slug in ["svd_impute", "graph_smooth"] and (changed or (slug == "graph_smooth" and t.get("harmony"))):
            extra = ["--batch-column", "donor"] if slug == "graph_smooth" and t.get("harmony") else []
            run(
                "scripts/preprocessing_teachers.py",
                "--method",
                slug,
                "--input",
                u["corrupted"],
                "--coordinates",
                u["coordinates"],
                "--output",
                destination,
                "--seed",
                1729,
                "--components",
                t.get("components", 50),
                "--normalization",
                t.get("normalization", "log1p_cpm"),
                *extra,
            )
        elif slug == "magic" and changed:
            raw = d / "raw_magic"
            run(
                "scripts/run_magic_baseline.py",
                "--corrupted",
                u["corrupted"],
                "--coordinates",
                u["coordinates"],
                "--splits",
                u["splits"],
                "--output",
                raw,
                "--seed",
                1729,
                "--n-jobs",
                8,
                "--normalization",
                t.get("normalization", "log1p_cpm"),
                python=ROOT / ".conda-magic/bin/python",
            )
            run(
                "scripts/count_scale_imputation.py",
                "--imputation",
                raw,
                "--corrupted",
                u["corrupted"],
                "--output",
                destination,
            )
        else:
            link(cache(t, slug), destination)


def gpu(t):
    u = unit(t)
    d = path(t)
    raw = d / "raw_scvi"
    extra = ["--batch-column", "donor"] if t.get("batch_scvi") else []
    run(
        "scripts/run_scvi_baseline.py",
        "--corrupted",
        u["corrupted"],
        "--coordinates",
        u["coordinates"],
        "--splits",
        u["splits"],
        "--output",
        raw,
        "--seed",
        1729,
        *extra,
        python=ROOT / ".conda-scvi/bin/python",
    )
    run(
        "scripts/count_scale_imputation.py",
        "--imputation",
        raw,
        "--corrupted",
        u["corrupted"],
        "--output",
        d / "teachers/scvi",
    )


def stack(t):
    u = unit(t)
    d = path(t)
    teacher_args = []
    for slug in TEACHERS.values():
        teacher_args += ["--teacher-imputation", d / "teachers" / slug]
    run(
        "scripts/fit_safe_fusion.py",
        "--method",
        "safe_fusion",
        "--transductive",
        "--input",
        u["corrupted"],
        "--coordinates",
        u["coordinates"],
        "--splits",
        u["splits"],
        "--output",
        d / "safe_fusion",
        "--seed",
        1729,
        *teacher_args,
    )
    run(
        "scripts/fusion_value_selectors.py",
        "--units-manifest",
        OUT / t["setting"] / "manifest.json",
        "--unit",
        u["key"],
        "--unit-keys",
        u["key"],
        "--families",
        "transductive",
        "--transductive-root",
        OUT / t["setting"] / "teacher_overlay",
        "--output-root",
        OUT / t["setting"] / "selectors",
        "--seed",
        1729,
    )


def manifests():
    grouped = {}
    for t in tasks():
        grouped.setdefault(t["setting"], []).append(unit(t))
        (path(t) / "teachers").mkdir(parents=True, exist_ok=True)
        link(path(t) / "teachers", OUT / t["setting"] / "teacher_overlay" / t["unit"]["key"])
    for setting, entries in grouped.items():
        write(OUT / setting / "manifest.json", entries)


def evaluate(setting, dataset):
    group = [t for t in tasks() if t["setting"] == setting and t["unit"]["dataset"] == dataset]
    units = [unit(t) for t in group]
    methods = [METHODS[0]]
    missing = []
    for method in METHODS[1:]:
        absent = [u["key"] for u in units if not (Path(u["imputations"][method]) / "mean.npy").exists()]
        if absent:
            missing.append(dict(method=method, missing_units=absent))
        else:
            methods.append(method)
    output = OUT / setting / "evaluation" / dataset
    write(output / "missing_methods.json", missing)
    run(
        "scripts/preprocessing_evaluate.py",
        "--units-manifest",
        OUT / setting / "manifest.json",
        "--selector-root",
        OUT / setting / "selectors",
        "--output-dir",
        output,
        "--unit-keys",
        *[u["key"] for u in units],
        "--methods",
        *methods,
        "--baseline-order",
        OUT / "reported_setting/method_order.csv",
    )
    if dataset != "CRISPRa":
        downstream = []
        for t, u in zip(group, units):
            configs = {
                "Safe Fusion": dict(
                    imputation=str(path(t) / "safe_fusion"),
                    scores=str(OUT / setting / "selectors" / u["key"] / "safe_fusion_transductive/test_scores.npy"),
                    stable_ties=True,
                )
            }
            for name in methods[1:]:
                imputation = Path(u["imputations"][name])
                meta = json.loads((imputation / "metadata.json").read_text())
                if meta["scale"] == "scgpt_masked_value_score":
                    continue
                if meta["scale"] != "counts":
                    converted = path(t) / "downstream_counts" / name.replace(" ", "_")
                    run(
                        "scripts/count_scale_imputation.py",
                        "--imputation",
                        imputation,
                        "--corrupted",
                        u["corrupted"],
                        "--output",
                        converted,
                    )
                    imputation = converted
                configs[name] = dict(imputation=str(imputation))
            downstream.append(
                dict(
                    setting=setting,
                    dataset=dataset,
                    key=u["key"],
                    truth=u["truth"],
                    corrupted=u["corrupted"],
                    splits=u["splits"],
                    tie_seed=u["tie_seed"],
                    methods=configs,
                )
            )
        manifest = output / "downstream_manifest.json"
        write(manifest, downstream)
        run("scripts/preprocessing_downstream.py", "--manifest", manifest, "--output", output / "downstream")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage")
    p.add_argument("--index", type=int)
    p.add_argument("--setting")
    p.add_argument("--dataset")
    p.add_argument("--method")
    a = p.parse_args()
    if a.stage == "initialize":
        initialize()
        return
    if a.stage == "manifests":
        manifests()
        return
    if a.stage == "evaluate":
        evaluate(a.setting, a.dataset)
        return
    index = a.index if a.index is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    selected = tasks()
    if a.stage in ["prepare", "comparator"]:
        selected = [t for t in selected if "hvg" in t]
    if a.stage == "gpu":
        selected = [t for t in selected if "hvg" in t or t.get("batch_scvi")]
    t = selected[index]
    if a.stage == "comparator":
        run(
            "scripts/preprocessing_comparators.py",
            "--unit-json",
            path(t) / "unit.json",
            "--method",
            a.method,
            "--output",
            path(t) / "comparators" / a.method,
        )
    else:
        globals()[a.stage](t)


if __name__ == "__main__":
    main()
