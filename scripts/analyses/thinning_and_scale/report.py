import csv
from pathlib import Path

ROOT = Path.cwd() / "artifacts/paper_evidence/transductive_analyses/thinning_and_scale"
b = ROOT / "thinning"
with (b / "new_rows.csv").open() as f:
    rows = list(csv.DictReader(f))
with (b / "downstream_new_rows_percent.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["dataset", "endpoint", "method", "fill_pct", "error_reduction_x100", "ci_low_x100", "ci_high_x100"]
    )
    writer.writerows(
        [
            [r[k] for k in ["dataset", "endpoint", "method", "fill_pct"]]
            + [format(100 * float(r[k]), ".17g") for k in ["error_reduction", "ci_low", "ci_high"]]
            for r in rows
        ]
    )
