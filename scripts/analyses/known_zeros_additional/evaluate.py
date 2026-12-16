import anndata as ad
import numpy as np
import pandas as pd

from common import ARGS, O, MAIN, SCREENS, base, kd, sex, zero_scores
import disease_control_sex_zeros as zeros
from disease_control_common import dense, stratified_draws

METHODS = ["scRecover", "scGPT"]
OUT = O / "evaluation"
OUT.mkdir(parents=True, exist_ok=True)
rows, boot = [], {}


def add(dataset, method, adjustment, point, samples, n_units, n_positive, n_negative):
    low, high = np.quantile(samples, [0.025, 0.975])
    rows.append(
        dict(
            dataset=dataset,
            method=method,
            adjustment=adjustment,
            estimate=float(point),
            se=float(np.std(samples, ddof=1)),
            lower=float(low),
            upper=float(high),
            n_units=n_units,
            n_positive=int(n_positive),
            n_negative=int(n_negative),
        )
    )
    boot[f"{dataset}|{method}|{adjustment}"] = samples


def screen_scores(dataset):
    inputs = kd.screen_inputs(dataset, ARGS)
    screen = kd.load_screen(dataset, inputs.deploy, inputs.splits, inputs.prepared)
    data = ad.read_h5ad(inputs.deploy / "hybrid.h5ad")
    library = screen.recorded.sum(1, dtype=np.float64)
    targets = kd.eligible_targets(screen, 0.2)
    records = []
    for method in METHODS:
        for target in targets:
            labels = kd.likely_dropout_labels(screen, target)
            scores = zero_scores(dataset, method, data, target.cells, np.full(len(target.cells), target.g), library)
            records.append(
                dict(
                    dataset=dataset,
                    method=method,
                    gene=target.gene,
                    none=kd.auroc(labels, scores),
                    depth_strata=kd.stratified_auroc(labels, scores, np.log(library[target.cells]), 5)[0],
                    n_positive=int(labels.sum()),
                    n_negative=int((1 - labels).sum()),
                )
            )
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / f"{dataset}_per_target.csv", index=False)
    draws = np.random.default_rng([1729, kd.SCOPES.index(dataset)]).integers(0, len(targets), size=(2000, len(targets)))
    for method, part in frame.groupby("method", sort=False):
        for adjustment in ["none", "depth_strata"]:
            values = part[adjustment].to_numpy()
            add(
                dataset,
                method,
                adjustment,
                values.mean(),
                values[draws].mean(1),
                len(targets),
                part.n_positive.sum(),
                part.n_negative.sum(),
            )


def tissue_scores(tissue):
    donor_sex = (
        pd.read_csv(MAIN / "label_baselines/sex" / tissue / "donor_sex.csv", dtype={"donor": str})
        .set_index("donor")
        .sex.sort_index()
    )
    zeros.SEX_GENES = {"RPS4Y1": "male"}
    tables = []
    for unit in [f"{tissue}_{i}" for i in range(3)]:
        source = base(unit)
        data = ad.read_h5ad(source / "hybrid.h5ad")
        recorded = ad.read_h5ad(source / "recorded.h5ad")
        assert list(data.obs_names) == list(recorded.obs_names) and list(data.var_names) == list(recorded.var_names)
        split = pd.read_parquet(source / "splits.parquet").set_index("cell_id").loc[data.obs_names, "split"].to_numpy()
        test = np.flatnonzero(split == "test")
        cells = pd.DataFrame({"donor": recorded.obs.donor.astype(str).to_numpy()[test]})
        cells["sex"] = cells.donor.map(donor_sex)
        assert cells.sex.notna().all()
        gene = list(recorded.var.feature_name.astype(str)).index("RPS4Y1")
        table = zeros.zero_table(cells, dense(recorded.layers["corrupted_counts"])[test], {"RPS4Y1": gene}, None)
        table = table.assign(unit=unit, cell_index=test[table.row.to_numpy()], gene_index=table.col)
        library = dense(data.layers["corrupted_counts"]).sum(1, dtype=np.float64)
        for method in METHODS:
            table[f"score:{method}"] = zero_scores(
                unit, method, data, table.cell_index.to_numpy(), table.gene_index.to_numpy(), library
            )
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    table.to_parquet(OUT / f"{tissue}_zero_scores.parquet", index=False)
    labels = (table.kind == "recorded zero, expressing sex").to_numpy().astype(int)
    draws = stratified_draws(donor_sex.to_numpy(), 2000, 1729)
    weights = np.vstack([np.ones(len(donor_sex)), [np.bincount(d, minlength=len(donor_sex)) for d in draws]])
    codes = pd.Categorical(table.donor, categories=donor_sex.index.tolist()).codes
    assert (codes >= 0).all()
    for method in METHODS:
        values = sex.bootstrap_auc(
            labels, table[f"score:{method}"].to_numpy(), codes, weights, np.zeros(len(table), int)
        )
        add(tissue, method, "none", values[0], values[1:], len(donor_sex), labels.sum(), (1 - labels).sum())


for dataset in SCREENS:
    screen_scores(dataset)
for tissue in ["pancreas", "colon"]:
    tissue_scores(tissue)
result = pd.DataFrame(rows)
result.to_csv(OUT / "estimates.csv", index=False)
np.savez(OUT / "bootstrap_draws.npz", **boot)
print(result.to_string(index=False))
