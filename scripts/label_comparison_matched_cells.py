import gc
import importlib.util
import json

import numpy as np
import pandas as pd
import label_comparison_screens as a

spec = importlib.util.spec_from_file_location("label_masked", "scripts/analyses/label_baselines/masked/evaluate.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


ROWS = []


def describe(metric, dataset, method, cells, reference, values):
    difference = reference - values
    low, high = np.quantile(difference[1:], [0.025, 0.975])
    ROWS.append(
        dict(
            dataset=dataset,
            metric=metric,
            method=method,
            fitted_on="all cells" if cells == "matched" else "development cells",
            safe_fusion=reference[0],
            value=values[0],
            difference=difference[0],
            ci_low=low,
            ci_high=high,
        )
    )


def mask(ds):
    (unit,) = b.units_for(ds)
    data = b.load_unit(unit)
    cells = np.flatnonzero(data.split == "test")
    idx, cols = np.where(data.counts[cells] == 0)
    rows = cells[idx]
    y = data.masked[rows, cols]
    groups = data.unit_labels[rows]
    frame = pd.read_csv(b.OUT / ds / "masked_f1_unit_counts.csv")
    names = sorted(frame.unit.unique())
    saved = np.load(b.OUT / ds / "bootstrap_draws.npz")
    draws = saved["draws"]
    assert draws.shape == (2000, len(names))

    def f1(f):
        ar = b.unit_arrays(f, names)

        def stat(ix):
            return b.pooled_f1(
                ar["n_selected"][ix],
                ar["n_true_positive"][ix],
                ar["n_masked_positives"][ix],
            ).mean()

        return np.r_[stat(slice(None)), [stat(d) for d in draws]]

    sf = f1(frame[frame.method == b.SF])
    for m, src in unit.imputations.items():
        for mode, path in [
            ("original", src),
            ("matched", a.REF / "masked" / ds / src.name),
        ]:
            p = json.loads((path / "metadata.json").read_text())["parameters"]
            assert p["test_used_for_fit"] == (mode == "matched"), (
                path,
                p.keys(),
            )
            v, _ = b.count_scale_values(path, data, rows, cols)
            rank = np.empty(len(v), dtype=np.int64)
            rank[b.tie_broken_order(v, unit.tie_seed)] = np.arange(len(v))
            zz = []
            for t in b.UNIT_FRACTIONS:
                z = b.unit_counts(rank < round(t * len(v)), y, groups)
                z["unit"] = unit.key + ":" + z.unit.astype(str)
                zz.append(z.assign(fraction=t))
            res = f1(pd.concat(zz))
            describe("F1pp", ds, m, mode, 100 * sf, 100 * res)


def auc(ds):
    inputs, screen, targets, lib = a.setup(ds)
    draws = a.draws_for(ds, len(targets))

    def score(m, v):
        x = a.evaluate(ds, m, v, screen, targets, lib).set_index("gene").none
        return np.r_[x.mean(), x.to_numpy()[draws].mean(axis=1)]

    sf = score(
        a.SF,
        a.kd.selector_score_matrix(inputs.selector_scores[a.SF], screen.recorded.shape),
    )
    for m in ["knn_condition", "scvi_condition"]:
        src = inputs.deploy / "methods" / a.kd.TEACHER_VALUES[m]
        for mode, path in [
            ("original", src),
            (
                "matched",
                (a.REF / "norman_screen" / "deployment" if ds.startswith("norman") else a.REF / "deployment" / ds)
                / "methods"
                / src.name,
            ),
        ]:
            meta = json.loads((path / "metadata.json").read_text())
            assert meta["parameters"]["test_used_for_fit"] == (mode == "matched")
            assert meta["gene_ids"] == json.loads((src / "metadata.json").read_text())["gene_ids"]
            val = score(
                m if mode == "original" else m + "_all",
                a.kd.count_scale_imputation(path, screen, lib),
            )
            describe("AUROC", ds, m, mode, sf, val)


if __name__ == "__main__":
    for ds in a.DATASETS:
        auc(ds)
        gc.collect()
        mask(ds)
        gc.collect()
    table = pd.DataFrame(ROWS)
    table.to_csv(a.OUT / "matched_cells.csv", index=False)
    print(table.to_string(index=False))
