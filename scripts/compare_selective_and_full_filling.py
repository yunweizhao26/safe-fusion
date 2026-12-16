from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / "artifacts/paper_evidence"
GRID = BASE / "transductive_analyses/fill_grid_dense"
PUBLISHED = BASE / "transductive_analyses/published_downstream"
OUT = BASE / "additional_analyses/fill_comparison"


def main():
    OUT.mkdir(exist_ok=True)
    ref = pd.read_csv(PUBLISHED / "fill_grid_published_long.csv").query("method=='detection'")
    inputs = [
        GRID / "unit_values.csv",
        *sorted(PUBLISHED.glob("unit_values_detection_*.csv")),
    ]
    values = pd.concat([pd.read_csv(f, dtype={"unit": str}) for f in inputs])
    values = values[values.matrix.str.startswith(("corrupted_raw", "detection_"))].copy()
    values["pct"] = values.matrix.replace("corrupted_raw", "detection_0pct").str[10:-3].astype(float)
    values["error"] = abs(values.value - values.unthinned)
    draws = np.load(GRID / "bootstrap_draws.npz")
    rows = []
    for i, ((dataset, endpoint), part) in enumerate(values.groupby(["dataset", "endpoint"], sort=False)):
        units = draws[f"endpoint_{i}_units"]
        ix = draws[f"endpoint_{i}_indices"]
        assert set(units) == set(part.unit) and ix.shape == (2000, len(units))
        key = ["unit", "pct"]
        assert part.groupby(key).error.nunique().max() == 1
        errors = part.drop_duplicates(key).pivot(index="unit", columns="pct", values="error").loc[units]
        assert errors.shape[1] == 20 and not errors.isna().any().any()
        reference = ref[(ref.dataset == dataset) & (ref.endpoint == endpoint)].set_index("fill_pct")
        for pct in errors.columns[1:]:
            gap = 100 * (1 - errors[pct].mean() / errors[0].mean())
            np.testing.assert_allclose(gap, reference.loc[pct, "gap_closed_pct"], atol=1e-8)
            delta = (errors[100] - errors[pct]).to_numpy()
            low, high = np.percentile(delta[ix].mean(1), [2.5, 97.5])
            rows.append([dataset, endpoint, pct, gap, delta.mean(), low, high])
    result = pd.DataFrame(
        rows,
        columns=[
            "dataset",
            "endpoint",
            "fill_pct",
            "gap_closed_pct",
            "error_full_minus_selective",
            "lower",
            "upper",
        ],
    )
    assert len(result) == 133
    result.to_csv(OUT / "paired.csv", index=False)


if __name__ == "__main__":
    main()
