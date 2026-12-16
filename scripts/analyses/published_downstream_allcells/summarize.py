import io
import os

import numpy as np
import pandas as pd
import evaluate as local

OUT = local.OUT
RESULTS = OUT.parent
dense_grid = local.dense_grid
OLD = local.OLD
NEW = local.NEW
METHODS = OLD + NEW
PCTS = local.PCTS
METHODS = ["svd_all_cells", "alra_all_cells"]
LABELS = {"svd_all_cells": "SVD (all cells)", "alra_all_cells": "ALRA (all cells)"}
KEYS = ["dataset", "endpoint", "method", "fill_pct"]


def collect(method, dataset, pcts):
    keys = [f"{dataset}_{i}" for i in range(3)] if dataset in ("colon", "pancreas") else [dataset]
    unitcol = "donor" if dataset in ("colon", "pancreas") else "unit"
    filename = "donor_metrics.parquet" if unitcol == "donor" else "unit_metrics.parquet"
    frame = pd.concat([pd.read_parquet(OUT / "evaluation" / method / key / filename) for key in keys])
    old = pd.read_csv(dense_grid.BASE / "summary/thinning_unit_values.csv", dtype={"unit": str})
    frames = []
    for endpoint, metric in dense_grid.SPECS[dataset]:
        f = frame[frame.metric == metric].copy()
        f[unitcol] = f[unitcol].astype(str)
        pivot = f.pivot(index=unitcol, columns="method", values="value")
        ref = (
            old[(old.dataset == dataset) & (old.endpoint == endpoint) & (old.matrix == "corrupted_raw")]
            .set_index("unit")
            .reindex(pivot.index)
        )
        assert ref.unthinned.notna().all()
        for name in ["corrupted_raw"] + [dense_grid.name(method, p) for p in pcts]:
            frames.append(
                pd.DataFrame(
                    dict(
                        dataset=dataset,
                        endpoint=endpoint,
                        unit=pivot.index,
                        stratum=ref.stratum.to_numpy(),
                        matrix=name,
                        value=pivot[name].to_numpy(),
                        unthinned=ref.unthinned.to_numpy(),
                        thinned_truth_pipeline=ref.thinned_truth_pipeline.to_numpy(),
                    )
                )
            )
    values = pd.concat(frames, ignore_index=True)

    coarse = values.matrix.isin(["corrupted_raw", dense_grid.name(method, 1), dense_grid.name(method, 10)])
    main_values = pd.read_csv(io.StringIO(values.loc[coarse].to_csv(index=False)), dtype={"unit": str})
    return pd.concat([main_values, values.loc[~coarse]], ignore_index=True)


def summarize(values, method, pcts):
    dense_grid.METHODS = [method]
    result = dense_grid.summarize(values, pcts)
    for column in ["error_reduction", "ci_low", "ci_high"]:
        result[column + "_x100"] = 100 * result[column]
    result["fill_fraction"] = result.fill_pct / 100
    result["method_label"] = LABELS[method]
    gaps = []
    for (dataset, endpoint), frame in values.groupby(["dataset", "endpoint"], sort=False):
        pivot = frame.pivot(index="unit", columns="matrix", values="value")
        ref = frame.drop_duplicates("unit").set_index("unit").reindex(pivot.index)
        reference = ref.unthinned.to_numpy()
        index = dense_grid.thin.unit_draws(ref.stratum.to_numpy(), 2000, 1729)
        raw_error = np.abs(pivot.corrupted_raw.to_numpy() - reference)
        denominator = np.nanmean(raw_error[index], axis=1)
        assert np.isfinite(denominator).all() and (denominator > 0).all()
        for pct in pcts:
            reduction = raw_error - np.abs(pivot[dense_grid.name(method, pct)].to_numpy() - reference)
            numerator = np.nanmean(reduction[index], axis=1)
            low, high = np.nanquantile(numerator / denominator * 100, [0.025, 0.975])
            gaps.append(
                dict(
                    dataset=dataset,
                    endpoint=endpoint,
                    method=method,
                    fill_pct=pct,
                    gap_closed_pct=np.nanmean(reduction) / np.nanmean(raw_error) * 100,
                    gap_ci_low_pct=low,
                    gap_ci_high_pct=high,
                )
            )
    return result.merge(pd.DataFrame(gaps), on=KEYS, validate="one_to_one", sort=False)


def main():
    assert os.environ.get("SLURM_JOB_ID")
    frames = []
    unit_frames = []
    for method in METHODS:
        for dataset in dense_grid.SPECS:
            values = collect(method, dataset, PCTS)
            values.to_csv(OUT / f"unit_values_{method}_{dataset}.csv", index=False)
            unit_frames.append(values.assign(evaluation_method=method))
            frames.append(summarize(values, method, PCTS))
    columns = pd.read_csv(RESULTS / "published_downstream/fill_grid_published_long.csv", nrows=0).columns.tolist()
    frame = pd.concat(frames, ignore_index=True)[columns]
    assert len(frame) == 266 and not frame.duplicated(KEYS).any()
    assert np.isfinite(frame.select_dtypes("number")).all().all()
    assert all(len(g) == 19 and sorted(g.fill_pct) == PCTS for _, g in frame.groupby(KEYS[:3]))
    frame.to_csv(OUT / "fill_grid_allcells_long.csv", index=False)
    pd.concat(unit_frames, ignore_index=True).to_parquet(OUT / "new_unit_values.parquet", index=False)


if __name__ == "__main__":
    main()
