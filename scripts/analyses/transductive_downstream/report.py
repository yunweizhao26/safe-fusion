from pipeline import *
import pandas as pd

out = R / "summary"
out.mkdir(exist_ok=True)
disease = []
for d in D:
    if d["design"] != "deployment" or d["key"].split("_")[0] not in ["pancreas", "colon"]:
        continue
    key = d["key"]
    tissue = key.split("_")[0]
    base = R / "disease" / key
    for typ, name in [
        ("disease_effects", "observed_summary.csv"),
        ("disease_effects", "permutation_null.csv"),
        ("annotation", "overall.csv"),
    ]:
        path = base / "deployment" / typ / tissue / name
        if not path.exists():
            continue
        disease.append(pd.read_csv(path).assign(unit=key, analysis=typ, artifact=name))
    module = base / "module_scores" / tissue / "disease_effect.csv"
    if module.exists():
        disease.append(pd.read_csv(module).assign(unit=key, analysis="module_scores", artifact="disease_effect.csv"))
if disease:
    pd.concat(disease, ignore_index=True).to_csv(out / "disease_all.csv", index=False)
