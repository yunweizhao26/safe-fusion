import json
from pathlib import Path

R = Path.cwd()
E = Path("artifacts/paper_evidence")
O = E / "transductive_analyses/dropout_posterior"
V = E / "inductive_analyses/inductive_ablations/value/imputations"
(O / "logs").mkdir(parents=True, exist_ok=True)
units = [
    u
    for f in [
        E / "benchmark_builds/fold_specific/units_manifest.json",
        E / "inductive_analyses/colon_crossfit/units_manifest.json",
    ]
    for u in json.loads(f.read_text())
    if u["key"] != "colon"
]
entries = []
imputation_names = ["Gene median", "SVD", "Weighted kNN", "MAGIC (inductive)", "scVI (inductive)"]
names = ["gene_median", "svd_impute", "graph_smooth", "magic", "scvi"]
for u in units:
    key = u["key"]
    cc = key.startswith("colon_")
    fr = E / ("inductive_analyses/colon_crossfit/fusion_value" if cc else "benchmark_builds/fusion_value")
    for chain in ["inductive", "transductive"]:
        root = Path(u["imputations"]["Gene median"]).parent if chain == "inductive" else fr / "transductive" / key
        entries.append(
            dict(
                id=f"masked/{key}/{chain}",
                analysis="masked",
                dataset=u["dataset"],
                key=key,
                chain=chain,
                input=u["corrupted"],
                coordinates=u["coordinates"],
                splits=u["splits"],
                truth=u["truth"],
                fit_split=u["fit_split"],
                unit_column=u["unit_column"],
                tie_seed=u["tie_seed"],
                seed=1729,
                teachers=[u["imputations"][n] for n in imputation_names]
                if chain == "inductive"
                else [str(root / n) for n in names],
                fusion=str(root / "safe_fusion"),
                selector=u["selector_dir"] if chain == "inductive" else "",
                baseline=str(
                    fr
                    / "selectors"
                    / key
                    / ("safe_fusion" if chain == "inductive" else "safe_fusion_transductive")
                    / "test_scores.npy"
                ),
                cache=str(V / key) if chain == "inductive" else "",
                unit=u,
                probability=str(fr / "nonzero_probability/scvi" / key / "mean.npy"),
                standard_scvi=u["imputations"]["scVI"],
            )
        )
    for level in ["050", "025"] if cc else ["050"]:
        key = (
            "norman_thinning_050"
            if u["dataset"] == "CRISPRa"
            else f"{u['dataset'].lower()}_thinning_{level}_{u['key'][-1]}"
        )
        parent = E / (
            "inductive_analyses/colon_crossfit/thinning"
            if cc
            else "transductive_analyses/transductive_main/pancreas_fold_thinning"
            if u["dataset"] == "Pancreas"
            else "benchmark_builds/thinning_transfer"
        )
        ir = parent / "mask_trained" / key
        for chain in ["inductive", "transductive"]:
            root = (
                ir
                if chain == "inductive"
                else E / "transductive_analyses/transductive_main/thinning" / key / "mask-trained"
            )
            teacher_names = (
                ["gene_median", "svd_impute", "graph_smooth", "magic_inductive", "scvi_inductive"]
                if chain == "inductive"
                else names
            )
            entries.append(
                dict(
                    id=f"thinning/{key}/{chain}",
                    analysis="thinning",
                    dataset=u["dataset"] + " " + level,
                    key=key,
                    chain=chain,
                    input=str(ir / "input/hybrid.h5ad"),
                    coordinates=str(ir / "input/coordinates.parquet"),
                    splits=u["splits"],
                    truth=u["truth"],
                    fit_split=u["fit_split"],
                    unit_column=u["unit_column"],
                    tie_seed=1729,
                    seed=1729,
                    teachers=[str(root / n) for n in teacher_names],
                    fusion=str(root / "safe_fusion"),
                    selector=str(root / "selector"),
                    baseline="",
                    cache=str(V / key) if chain == "inductive" and u["dataset"] != "Pancreas" else "",
                    thinning_parent=str(parent),
                    standard_scvi=str(ir / "scvi"),
                )
            )
ids = {s["id"] for s in entries}


def add(
    analysis,
    key,
    chain,
    root,
    input,
    coordinates,
    splits,
    truth,
    fit="development",
    teachers=None,
    fusion=None,
    selector=None,
    cache="",
    **extra,
):
    root = Path(root)
    names = (
        ["gene_median", "svd_impute", "graph_smooth", "magic_inductive", "scvi_inductive"]
        if chain == "inductive"
        else ["gene_median", "svd_impute", "graph_smooth", "magic", "scvi"]
    )
    s = dict(
        id=f"{analysis}/{key}/{chain}",
        analysis=analysis,
        dataset=key,
        key=key,
        chain=chain,
        input=str(input),
        coordinates=str(coordinates),
        splits=str(splits),
        truth=str(truth),
        fit_split=fit,
        unit_column="donor",
        tie_seed=1729,
        seed=1729,
        teachers=teachers or [str(root / n) for n in names],
        fusion=str(fusion or root / "safe_fusion"),
        selector=str(selector or root / "selector"),
        baseline="",
        cache=str(cache),
        **extra,
    )
    if s["id"] not in ids:
        entries.append(s)
        ids.add(s["id"])


refs = E / "transductive_analyses/transductive_references"
kd = E / "benchmark_builds/knockdown"
for key in ["adamson_crispri", "papalexi_eccite", "norman_crispra"]:
    norm = key == "norman_crispra"
    old = kd / "norman_screen/deployment" if norm else E / "downstream_deployment" / key
    new = refs / "knockdown/norman_screen/deployment" if norm else refs / "knockdown/deployment" / key
    truth = (
        E / "benchmark_builds/fold_specific/norman_crispra/prepared.h5ad"
        if norm
        else Path("external_data/prepared") / (key + ".h5ad")
    )
    for chain, base in [("inductive", old), ("transductive", new)]:
        add(
            "known",
            key,
            chain,
            base / "methods",
            old / "hybrid.h5ad",
            old / "coordinates.parquet",
            old / "splits.parquet",
            truth,
            selector=base / "selector",
            deploy=str(old),
        )
for u in units:
    if u["dataset"] not in ["Pancreas", "Colon"]:
        continue
    key = u["key"]
    base = refs / "sex_zeros/deployment_benchmark" / key
    for chain, root in [("inductive", refs / "sex_zeros/inductive_benchmark" / key), ("transductive", base)]:
        add(
            "sex",
            key,
            chain,
            root,
            base / "hybrid.h5ad",
            base / "coordinates.parquet",
            base / "splits.parquet",
            u["truth"],
            u["fit_split"],
        )
old = E / "papalexi_crossmodal/benchmark"
new = refs / "protein_papalexi"
for chain, root in [("inductive", old), ("transductive", new)]:
    names = (
        ["gene_median", "svd_impute", "graph_smooth", "magic_inductive", "scvi_counts"]
        if chain == "inductive"
        else ["gene_median", "svd_impute", "graph_smooth", "magic", "scvi_counts"]
    )
    add(
        "protein",
        "papalexi",
        chain,
        root,
        old / "corrupted.h5ad",
        old / "coordinates.parquet",
        old / "splits.parquet",
        "external_data/prepared/papalexi_eccite_crossmodal.h5ad",
        teachers=[str(root / n) for n in names],
        selector=root / "mlp_selector",
    )
for s in entries:
    if s["id"] == "thinning/norman_thinning_050/inductive":
        s["exact_calibration"] = True
    if s["analysis"] == "known":
        base = kd / "norman_screen/standard_imputers" if s["key"] == "norman_crispra" else kd / "standard_imputers"
        s["standard_scvi"] = str(base / "scvi") if s["key"] == "norman_crispra" else str(base / "scvi" / s["key"])
        if s["chain"] == "transductive":
            s["teachers"] = [
                x.replace("/magic", "/magic_inductive").replace("/scvi", "/scvi_inductive") for x in s["teachers"]
            ]
    elif s["analysis"] == "sex":
        s["standard_scvi"] = str(refs / "sex_zeros/deployment_benchmark" / s["key"] / "scvi_standard")
    elif s["analysis"] == "protein":
        s["standard_scvi"] = str(E / "papalexi_crossmodal/benchmark/scvi")
        if s["chain"] == "inductive":
            s["teachers"][-1] = str(E / "papalexi_crossmodal/benchmark/scvi_inductive")
(O / "manifest.json").write_text(json.dumps(entries, indent=2) + "\n")
print(len(entries), "total chains")
