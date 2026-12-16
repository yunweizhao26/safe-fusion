import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
BASE = ROOT / "artifacts/paper_evidence/transductive_analyses"
OUT = BASE / "main_tables"
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from masked_f1_units import Unit, load_units_manifest, load_unit, count_scale_values
from compute_matched_baseline_f1_curves import tie_broken_order

METHODS = ["EnImpute", "DCA", "scImpute", "scRecover"]

entries = []
for spec in json.loads((BASE / "curves_and_replicates/model_replicates/units.json").read_text()):
    if spec["seed"] != 1729:
        continue
    entry = {key: value for key, value in spec.items() if key in Unit.__dataclass_fields__}
    dca = Path(spec["extras"]["DCA"])
    entry["imputations"] = {method: str(dca.parent.parent / method.lower() / dca.name) for method in METHODS[1:]}
    entry["imputations"]["EnImpute"] = spec["extras"]["EnImpute"]
    entries.append(entry)
OUT.mkdir(parents=True, exist_ok=True)
manifest = OUT / "units.json"
manifest.write_text(json.dumps(entries, indent=2) + "\n")

rows = []
for unit in load_units_manifest(manifest):
    data = load_unit(unit)
    cells, genes = np.where((data.counts == 0) & (data.split == "test")[:, None])
    masked = data.masked[cells, genes]
    names, codes = np.unique(np.char.add(unit.key + ":", data.unit_labels[cells].astype(str)), return_inverse=True)
    positives = np.bincount(codes[masked], minlength=len(names))
    for method in METHODS:
        scores, _ = count_scale_values(unit.imputations[method], data, cells, genes)
        order = tie_broken_order(scores.astype(np.float64), unit.tie_seed)
        for fraction in np.arange(1, 11) / 100:
            chosen = order[: max(1, round(fraction * len(order)))]
            selected = np.bincount(codes[chosen], minlength=len(names))
            hits = np.bincount(codes[chosen[masked[chosen]]], minlength=len(names))
            rows.extend(
                dict(
                    dataset=unit.dataset,
                    method=method,
                    group=unit.key,
                    unit=name,
                    fraction=fraction,
                    n_selected=s,
                    n_true_positive=h,
                    n_masked_positives=p,
                )
                for name, s, h, p in zip(names, selected, hits, positives)
            )
        print(unit.key, method, flush=True)
pd.DataFrame(rows).to_parquet(OUT / "unit_counts.parquet", index=False)
