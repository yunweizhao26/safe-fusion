import json
import subprocess
import sys

import anndata as ad
import pandas as pd

from evaluate import ROOT, OUT, REF, units_for
from masked_f1_units import UNIT_FRACTIONS


def main(key):
    dataset = "Pancreas" if key.startswith("pancreas_") else "Colon" if key.startswith("colon_") else key
    unit = next(u for u in units_for(dataset) if u.key == key)
    output = OUT / "refit" / key
    output.mkdir(parents=True, exist_ok=False)
    if dataset in ("Pancreas", "Colon"):
        source = REF / "sex_zeros/masked_donor" / key
        plain = (
            ROOT
            / (
                "artifacts/paper_evidence/benchmark_builds/fusion_value/transductive"
                if dataset == "Pancreas"
                else "artifacts/paper_evidence/inductive_analyses/colon_crossfit/fusion_value/transductive"
            )
            / key
        )
        fusion = source / "safe_fusion_donor"
        teachers = [
            plain / "gene_median",
            plain / "svd_impute",
            source / "graph_smooth_donor",
            plain / "magic",
            source / "scvi_donor",
        ]
        condition = ["--condition-column", "donor", "--condition-feature-source", "all_cells"]
        extra = []
        if dataset == "Colon":
            splits = pd.read_parquet(unit.splits)
            extra = ["--fit-cells", str(int(splits["split"].isin(["development", "validation"]).sum()))]
    else:
        source = REF / "knockdown/masked" / key
        fusion = source / "safe_fusion_condition"
        teachers = [
            source / name
            for name in (
                "gene_median",
                "svd_impute",
                "graph_smooth_condition",
                "magic_inductive",
                "scvi_inductive_condition",
            )
        ]
        condition = ["--condition-column", "target"]
        extra = []
    adata = ad.read_h5ad(unit.corrupted, backed="r")
    gene_ids = adata.var_names.astype(str).tolist()
    adata.file.close()
    command = [
        str(ROOT / ".venv/bin/python"),
        str(ROOT / "scripts/calibrated_selective_fill.py"),
        "--corrupted",
        str(unit.corrupted),
        "--truth",
        str(unit.truth),
        "--coordinates",
        str(unit.coordinates),
        "--splits",
        str(unit.splits),
        "--fusion-imputation",
        str(fusion),
    ]
    for teacher in teachers:
        command += ["--teacher-imputation", str(teacher)]
    command += [
        "--output-dir",
        str(output),
        "--fit-split",
        unit.fit_split,
        "--architecture",
        "mlp",
        "--budget-mode",
        "apply_topk",
        "--budgets",
        *[str(x) for x in UNIT_FRACTIONS],
        "--curve-min-budget",
        "0.001",
        "--curve-max-budget",
        "1.0",
        "--curve-points",
        "1000",
        "--seed",
        "1729",
        *condition,
        *extra,
        "--score-gene",
        *gene_ids,
    ]
    (output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    with (output / "selector.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    print("scores saved", key, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
