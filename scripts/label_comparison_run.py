import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "artifacts/paper_evidence/additional_analyses/label_comparators"
LABELS = ROOT / "artifacts/paper_evidence/transductive_analyses/label_baselines"
REF = ROOT / "artifacts/paper_evidence/transductive_analyses/transductive_references"
KEYS = ["adamson_crispri", "norman_crispra", "pancreas_0", "pancreas_1", "pancreas_2", "colon_0", "colon_1", "colon_2"]


def replace_arg(command, key, value):
    command[command.index(key) + 1] = str(value)


def command_for(kind, key):
    if kind == "masked":
        command = json.loads((LABELS / "masked/refit" / key / "command.json").read_text())
        return command
    tissue = key.startswith(("pancreas_", "colon_"))
    base = REF / (
        "sex_zeros/deployment_benchmark/" + key
        if tissue
        else "knockdown/norman_screen/deployment"
        if key == "norman_crispra"
        else "knockdown/deployment/" + key
    )
    method = base if tissue else base / "methods"
    original = base / ("selector_donor" if tissue else "selector_condition")
    genes = json.loads((original / "selected_gene_scores_metadata.json").read_text())["requested_genes"]
    if tissue:
        manifest = json.loads((base / "manifest.json").read_text())
        truth = ROOT / manifest["truth"]
        teachers = ["gene_median", "svd_impute", "graph_smooth_donor", "magic", "scvi_donor"]
        fusion = method / "safe_fusion_donor"
    else:
        truth = ROOT / (
            "artifacts/paper_evidence/benchmark_builds/fold_specific/norman_crispra/prepared.h5ad"
            if key == "norman_crispra"
            else f"external_data/prepared/{key}.h5ad"
        )
        teachers = [
            "gene_median",
            "svd_impute",
            "graph_smooth_condition",
            "magic_inductive",
            "scvi_inductive_condition",
        ]
        fusion = method / "safe_fusion_condition"
    command = [
        str(ROOT / ".venv/bin/python"),
        str(ROOT / "scripts/calibrated_selective_fill.py"),
        "--corrupted",
        str(base / "hybrid.h5ad"),
        "--truth",
        str(truth),
        "--coordinates",
        str(base / "coordinates.parquet"),
        "--splits",
        str(base / "splits.parquet"),
        "--fusion-imputation",
        str(fusion),
    ]
    for name in teachers:
        command += ["--teacher-imputation", str(method / name)]
    command += [
        "--output-dir",
        str(original),
        "--fit-split",
        "validation" if key.startswith("colon_") else "development",
        "--condition-column",
        "donor" if tissue else "target",
        "--architecture",
        "mlp",
        "--budget-mode",
        "apply_topk",
        "--budgets",
        *(["0.01", "0.05", "0.10"] if tissue else [str(i / 100) for i in range(1, 11)]),
        "--curve-points",
        "2",
        "--seed",
        "1729",
        "--score-gene",
        *genes,
    ]
    if tissue:
        command += ["--condition-feature-source", "all_cells"]
    if key.startswith("colon_"):
        command += [
            "--fit-cells",
            str(pd.read_parquet(base / "splits.parquet")["split"].isin(["development", "validation"]).sum()),
        ]
    return command


def run(kind, key, variant):
    command = command_for(kind, key)
    dest = OUT / kind / key / variant
    dest.mkdir(parents=True, exist_ok=False)
    replace_arg(command, "--output-dir", dest)
    command[1] = str(ROOT / "scripts/label_comparison_selector.py")
    teachers = [command[i + 1] for i, item in enumerate(command) if item == "--teacher-imputation"]
    chosen = next(t for t in teachers if ("graph_smooth" if variant == "knn" else "scvi") in Path(t).name)
    command = [
        v
        for i, v in enumerate(command)
        if v != "--teacher-imputation" and (i == 0 or command[i - 1] != "--teacher-imputation")
    ]
    command += ["--teacher-imputation", chosen, "--single-label-teacher"]
    replace_arg(command, "--fusion-imputation", chosen)
    (dest / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    with (dest / "selector.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    print("complete", kind, key, variant, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int)
    a = p.parse_args()
    run(["masked", "deployment"][a.index // 16], KEYS[(a.index // 2) % 8], ["knn", "scvi"][a.index % 2])
