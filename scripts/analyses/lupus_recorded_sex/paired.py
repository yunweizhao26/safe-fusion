from pathlib import Path
import sys, json
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd() / "scripts"))
from sle_common import CASE, bootstrap_draws, interval, weighted_auroc

out = Path("artifacts/paper_evidence/additional_analyses/lupus_recorded_sex").resolve()
base = CASE.parent / "transductive_analyses"
meta = (
    pd.DataFrame(json.load(open(CASE / "sex/prepare_report.json"))["sex_by_expression"])
    .sort_values("donor")
    .reset_index(drop=True)
)
meta["added"] = meta.metadata_sex != meta.expression_sex
assert len(meta) == 16 and meta.added.sum() == 2
data = pd.DataFrame([r for f in range(3) for r in json.load(open(out / f"fold_{f}.json"))])
for folder in ["sle_transductive", "sle_donor_labels"]:
    for f in range(3):
        for t in ["graph_smooth", "scvi"]:
            q = json.load(
                open(base / folder / "conditional/sex" / f"fold_{f}" / "deploy/teachers" / t / "metadata.json")
            )["parameters"]
            assert q.get("condition_column") == ("donor" if folder == "sle_donor_labels" else None)
            assert q["fit_cells"] == 21635 and q["transductive"]
records = []
parts = []
rates = []
for gene, group in [("RPS4Y1", "male"), ("XIST", "female")]:
    positive = (meta.metadata_sex == group).to_numpy()
    added = meta.added.to_numpy()
    hh = {
        k: np.stack(g.set_index("donor").loc[meta.index].bins)
        for k, g in data[data.gene == gene].groupby("method", sort=False)
    }
    h = hh["SF donor"]
    zeros = h.sum(axis=1)
    assert all(np.array_equal(x.sum(axis=1), zeros) for x in hh.values())
    n = data[(data.gene == gene) & (data.method == "SF donor")].set_index("donor").loc[meta.index].n.values
    assert n.sum() == 21635
    for a in [False, True]:
        for v in [True, False]:
            sel = (positive == v) & (added == a)
            rates.append(
                dict(
                    gene=gene,
                    group=group if v else ("female" if group == "male" else "male"),
                    added=a,
                    cells=n[sel].sum(),
                    zeros=zeros[sel].sum(),
                    detection=1 - zeros[sel].sum() / n[sel].sum(),
                    filled_by_10=h[sel, 1:].sum() / zeros[sel].sum(),
                )
            )
    for size, keep in [(14, ~added), (16, np.ones(len(added), bool))]:
        pos = positive[keep]
        neg = ~pos
        p = pos * zeros[keep]
        n0 = neg * zeros[keep]
        w = np.vstack([np.ones(size), bootstrap_draws(meta.index[keep], meta.metadata_sex.to_numpy()[keep])])
        auc = {}
        for m, hist in hh.items():
            h = hist[keep]
            u = h @ (np.cumsum(h, axis=1) - 0.5 * h).T * pos[:, None] * neg[None, :]
            auc[m] = weighted_auroc(u, p, n0, w, w)
            if size == 16 and m == "SF donor":
                anynew = added[:, None] | added[None, :]
                for name, sel in [
                    ("original pairs", ~anynew),
                    ("at least one new donor", anynew),
                    ("added positive only", added[:, None] & ~added[None, :]),
                    ("added negative only", ~added[:, None] & added[None, :]),
                    ("both new", added[:, None] & added[None, :]),
                ]:
                    totals = np.outer(p, n0)
                    parts.append(
                        dict(
                            gene=gene,
                            pairs=name,
                            number=totals[sel].sum(),
                            weight=totals[sel].sum() / totals.sum(),
                            auc=u[sel].sum() / totals[sel].sum(),
                        )
                    )
        for m, a in auc.items():
            d = auc["SF donor"] - a
            records.append(
                dict(
                    gene=gene,
                    donors=size,
                    method=m,
                    auc=a[0],
                    lo=interval(a[1:])[0],
                    hi=interval(a[1:])[1],
                    delta_SF_donor=d[0],
                    delta_lo=interval(d[1:])[0],
                    delta_hi=interval(d[1:])[1],
                )
            )
for name, rows in [("paired", records), ("pairs", parts), ("rates", rates)]:
    tab = pd.DataFrame(rows)
    tab.to_csv(out / f"{name}.csv", index=False)
    print(tab.round(4).to_string(index=False))
