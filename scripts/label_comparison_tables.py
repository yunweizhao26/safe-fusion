from pathlib import Path

import pandas as pd

OUT = Path("artifacts/paper_evidence/additional_analyses/label_comparators")

masked = pd.concat(
    [
        pd.read_csv(OUT / "masked_metrics" / d / "results.csv")
        for d in ["adamson_crispri", "norman_crispra", "Pancreas", "Colon"]
    ],
    ignore_index=True,
)
masked.to_csv(OUT / "masked_comparison.csv", index=False)
tissues = pd.concat([pd.read_csv(OUT / "sex" / t / "results.csv") for t in ["pancreas", "colon"]], ignore_index=True)
tissues.to_csv(OUT / "tissue_auroc.csv", index=False)
