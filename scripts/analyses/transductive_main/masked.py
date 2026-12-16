from common import *
import os
import pandas as pd
import fusion_value_bootstrap as b
import fusion_value_selectors as f

dataset = ["Pancreas", "Colon", "CRISPRa"][int(os.environ.get("SLURM_ARRAY_TASK_ID", sys.argv[1]))]
uu = [u for u in units() if u.dataset == dataset]
root = fusion_root(uu[0])
overlay = OUT / "masked/selector_overlay"
for u in uu:
    for directory in (root / "selectors" / u.key).iterdir():
        link(directory, overlay / u.key / directory.name)
    subset = "colon" if dataset == "Colon" else "pancreas_norman"
    for directory in (OUT / "ablation_selectors" / subset / u.key).iterdir():
        link(directory, overlay / u.key / directory.name)

all_variants = f.variants()
selected = [v for v in all_variants if v.family in f.DEFAULT_FAMILIES]
b.variants = lambda: selected
dest = OUT / "masked" / dataset
sys.argv = [
    "fusion_value_bootstrap.py",
    "--units-manifest",
    str(CC / "units_manifest.json" if dataset == "Colon" else LF / "units_manifest.json"),
    "--unit-keys",
    *[u.key for u in uu],
    "--selector-root",
    str(overlay),
    "--probability-root",
    str(root / "nonzero_probability"),
    "--output-dir",
    str(dest),
    "--draws",
    "2000",
    "--seed",
    "1729",
]
b.main()
published = (
    E / "inductive_analyses/comparators/evaluation" / ("masked_colon_crossfit" if dataset == "Colon" else "masked")
)
for name in ["absolute.csv", "paired_differences.csv"]:
    table = pd.read_csv(published / name)
    table["dataset"] = table.dataset.replace({"Colon cross-fit": "Colon"})
    table[table.dataset == dataset].to_csv(dest / ("new_comparators_" + name), index=False)

selected = [
    v
    for v in all_variants
    if v.family in ("transductive", "transductive_leave_one_out", "transductive_architecture")
    or v.name == "Safe Fusion"
]
b.method_families = lambda: {v.name: v.family for v in selected}
sys.argv[sys.argv.index("--output-dir") + 1] = str(OUT / "ablation_evaluation" / dataset)
b.main()
