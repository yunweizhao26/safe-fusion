import json
from pathlib import Path
import numpy as np
import pandas as pd

O = Path("artifacts/paper_evidence/transductive_analyses/sle_donor_labels")
OLD = Path("artifacts/paper_evidence/sle_treg_case")
SRC = O.with_name("sle_transductive")
CASES = {
    "Inductive": OLD,
    "Unlabeled fused": SRC / "conditional",
    "Unlabeled detection": SRC / "conditional_detection",
    "Donor fused": O / "conditional",
    "Donor detection": O / "conditional_detection",
}
COMP = O / "comparisons"
COMP.mkdir(exist_ok=True)
keys = {
    "fill_fill_concentration": ["method", "budget", "fill_pct", "gene"],
    "fill_fill_share_by_lineage": ["method", "budget", "fill_pct", "gene", "lineage"],
    "fill_treg_positive": ["method", "budget", "fill_pct", "gene"],
    "disease_effects": ["method", "budget", "fill_pct", "cells"],
    "disease_fill_rates": ["method", "budget", "fill_pct", "genes", "cells"],
    "disease_library_zero_fraction": ["cells", "quantity"],
    "disease_null_de": ["method", "budget", "fill_pct", "cells", "test", "labels"],
    "module_effects": ["method", "budget", "fill_pct", "module", "cells"],
    "donor_check_donor_agreement": ["method", "budget", "fill_pct", "gene"],
    "focus_fill_counts": ["set", "application", "gene", "cells", "method", "budget", "fill_pct"],
    "focus_fill_counts_by_condition": [
        "set",
        "application",
        "gene",
        "cells",
        "condition",
        "method",
        "budget",
        "fill_pct",
    ],
    "focus_fill_counts_by_fold": [
        "set",
        "application",
        "fold",
        "gene",
        "cells",
        "condition",
        "method",
        "budget",
        "fill_pct",
    ],
    "focus_gene_metrics": ["method", "gene", "budget", "fill_pct", "cells"],
    "masked_f1_curves": ["dataset", "method", "requested_fill_fraction"],
    "paired_bootstrap": ["dataset", "comparator", "family", "statistic"],
    "per_gene": ["family", "gene", "method"],
    "clustering_by_fold": ["fold", "method", "budget", "fill_pct"],
    "clustering_mean_over_folds": ["method", "budget", "fill_pct"],
    "treg_calls_by_donor": ["fold", "method", "budget", "fill_pct", "donor", "condition"],
    "treg_calls_summary": ["method", "budget", "fill_pct"],
    "treg_subclusters_by_fold": ["fold", "method", "budget", "fill_pct", "gene"],
    "treg_subclusters_summary": ["method", "budget", "fill_pct", "gene"],
    "fcrl3_positive_control": ["scope"],
    "fcrl3_protein_agreement": ["scope", "method"],
}
for old in sorted((OLD / "results").glob("*/*.csv")):
    rel = old.relative_to(OLD / "results")
    index = keys[old.stem]
    result = None
    for label, case in CASES.items():
        frame = pd.read_csv(case / "results" / rel, keep_default_na=False, na_values=[""])
        assert not frame.duplicated(index).any(), rel
        frame = frame.set_index(index)
        if result is not None:
            assert result.index.equals(frame.index), (rel, label)
        frame = frame.add_prefix(label + "::")
        result = frame if result is None else result.join(frame)
    path = COMP / rel
    path.parent.mkdir(exist_ok=True)
    result.reset_index().to_csv(path, index=False)

pooled = []
for set_name in ("sex", "main"):
    for label, case in CASES.items():
        content = json.loads((case / f"results/recorded_zeros_{set_name}/summary.json").read_text())
        for family, block in content["pooled"].items():
            for method, values in block.items():
                if method == "genes":
                    continue
                pooled.append({"set": set_name, "family": family, "method": method, "variant": label, **values})
pd.DataFrame(pooled).to_csv(COMP / "pooled_zeros.csv", index=False)

f1_rows = []
for label, case in CASES.items():
    frame = pd.read_parquet(case / "results/masked/masked_f1_unit_counts.parquet")
    frame["unit"] = frame["group"].astype(str) + ":" + frame["unit"].astype(str)
    frame = frame[frame.method == "Safe Fusion"]
    donors = sorted(frame.unit.unique())
    arrays = [
        frame.pivot(index="unit", columns="fraction", values=k).reindex(donors).to_numpy(float)
        for k in ("n_selected", "n_true_positive", "n_masked_positives")
    ]
    n, tp, pos = arrays
    rng = np.random.default_rng(1729)
    draws = rng.integers(0, len(donors), (2000, len(donors)))
    point = 2 * tp.sum(0) / (n.sum(0) + pos.sum(0))
    boot = 2 * tp[draws].sum(1) / (n[draws].sum(1) + pos[draws].sum(1))
    for name, v, bs in [
        ("mean F1, 1–10%", point.mean(), boot.mean(1)),
        *[(f"F1, {k}%", point[k - 1], boot[:, k - 1]) for k in (1, 5, 10)],
    ]:
        f1_rows.append(
            {
                "variant": label,
                "metric": name,
                "estimate": v,
                "lower": np.quantile(bs, 0.025),
                "upper": np.quantile(bs, 0.975),
            }
        )
pd.DataFrame(f1_rows).to_csv(COMP / "masked_f1_intervals.csv", index=False)
ap = []
for label, case in CASES.items():
    for fold in range(3):
        j = json.loads((case / f"main/fold_{fold}/masked/selector/calibration_report.json").read_text())
        ap.append(
            {
                "variant": label,
                "fold": fold,
                "average_precision": j["test"]["pr_auc"],
                "n_candidates": j["test"]["n_zeros"],
                "n_masked_positives": j["test"]["n_masked_positives"],
            }
        )
pd.DataFrame(ap).to_csv(COMP / "masked_ap.csv", index=False)
