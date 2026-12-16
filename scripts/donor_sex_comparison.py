from pathlib import Path

from disease_control_common import stratified_draws
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/paper_evidence"
OUT = BASE / "additional_analyses/donor_control"
SOURCES = {"colon": "63ff2c52", "pancreas": "f89a618b"}
CHECK = ["DDX3Y", "KDM5D", "EIF1AY", "UTY", "ZFY"]


def category(node):
    if isinstance(node, h5py.Group) and (node["codes"][:] < 0).any():
        raise ValueError(f"Missing categories: {node.name}")
    return node["categories"].asstr()[:][node["codes"][:]] if isinstance(node, h5py.Group) else node.asstr()[:]


def annotations(tissue, original):
    (path,) = (ROOT / "external_data/cellxgene").glob(SOURCES[tissue] + "*.h5ad")
    with h5py.File(path) as f:
        obs = pd.DataFrame({c: category(f["obs"][c]) for c in ("donor_id", "sex", "sex_ontology_term_id")})
        meta = obs.drop_duplicates().set_index("donor_id", verify_integrity=True).loc[original.index]
        assert set(meta.sex) == {"male", "female"}
        stem = {"pancreas": "pancreas_islets", "colon": "colon_epithelial"}[tissue]
        prepared = ROOT / "external_data/prepared"
        obs.index = category(f["obs"][f["obs"].attrs["_index"]])
        with h5py.File(prepared / f"{stem}.h5ad") as subset:
            cells = category(subset["obs"][subset["obs"].attrs["_index"]])
            donors = category(subset["obs/donor"])
        assert obs.index.is_unique and pd.Index(cells).is_unique
        np.testing.assert_array_equal(obs.loc[cells, "donor_id"], donors)
        assert set(donors) == set(meta.index)
        clinical = (
            pd.read_csv(ROOT / "external_data/raw/donor_tables/annotations.csv", dtype=str)
            .set_index("donor", verify_integrity=True)
            .loc[meta.index]
        )
        assert clinical.reported_sex.isin(["female", "male"]).all()
        reference = clinical.join(
            meta.rename(
                columns={
                    "sex": "cellxgene_sex",
                    "sex_ontology_term_id": "cellxgene_sex_ontology_term_id",
                }
            )
        )
        reference.index.name = "donor"
        reference.to_csv(prepared / f"{stem}.donor_metadata.csv")
        names = pd.Index(category(f["raw/var/feature_name"]))
        assert set(CHECK) <= set(names)
        x = f["raw/X"]
        assert x.attrs["encoding-type"] == "csr_matrix"
        ptr = x["indptr"][:]
        counts = []
        for i in range(0, len(obs), 4000):
            p = ptr[i : i + 4001]
            s = slice(p[0], p[-1])
            a = csr_matrix(
                (x["data"][s], x["indices"][s], p - p[0]),
                shape=(len(p) - 1, len(names)),
            )
            counts.append(a[:, names.get_indexer(CHECK)].toarray())
    panel = pd.DataFrame(np.vstack(counts), columns=CHECK).groupby(obs.donor_id.to_numpy()).sum()
    assert set(meta.index) <= set(panel.index)
    qc = meta.join(original.sex.rename("previous_group")).join(panel)
    qc.to_csv(OUT / f"{tissue}_qc.csv")
    print(tissue, qc.groupby(["sex", "previous_group"])[CHECK].sum())
    return clinical.reported_sex, meta.sex


def auc_draws(frame, scores, positive, weights):
    a = np.zeros((len(positive), len(positive)))
    n = np.zeros_like(a)
    groups = [np.sort(scores[frame.donor == d]) for d in positive.index]
    for i in np.flatnonzero(positive):
        for j in np.flatnonzero(~positive):
            x, y = groups[i], groups[j]
            a[i, j] = (y.searchsorted(x, "left") + y.searchsorted(x, "right")).sum() / 2
            n[i, j] = len(x) * len(y)
    num, den = [((weights @ m) * weights).sum(1) for m in (a, n)]
    v = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    np.testing.assert_allclose(v[0], roc_auc_score(frame.donor.map(positive), scores))
    return v


def evaluate(tissue):
    source = BASE / "additional_analyses/label_comparators/sex" / tissue
    donor_sex = pd.read_csv(source / "donor_sex.csv", dtype={"donor": str}).set_index("donor").sort_index()
    clinical, cellxgene = annotations(tissue, donor_sex)
    table = pd.read_parquet(source / "scores.parquet")
    extra = pd.read_parquet(
        BASE / "transductive_analyses/known_zeros_additional/evaluation" / f"{tissue}_zero_scores.parquet"
    )
    keys = ["unit", "cell_index", "gene_index", "gene", "donor"]
    table = table.merge(
        extra[keys + ["score:scRecover", "score:scGPT"]],
        on=keys,
        how="left",
        validate="1:1",
    )
    assert set(table.donor) == set(clinical.index)
    for name, groups in [("study", clinical), ("cellxgene", cellxgene)]:
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        score(tissue, table, groups, dest)


def score(tissue, table, sex, dest):
    draws = stratified_draws(sex.to_numpy(), 2000, 1729)
    w = np.vstack(
        [
            np.ones(len(sex)),
            [np.bincount(d, minlength=len(sex)) for d in draws],
        ]
    )
    rows, paired = [], []
    for gene, group in [("RPS4Y1", "male"), ("XIST", "female")]:
        t = table[table.gene == gene]
        samples = {}
        for c in t.filter(regex="^score:"):
            if gene == "XIST" and c in ("score:scGPT", "score:scRecover"):
                continue
            assert np.isfinite(t[c]).all(), c
            v = auc_draws(t, t[c], sex == group, w)
            samples[c[6:]] = v
            lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
            rows.append(
                [
                    gene,
                    c[6:],
                    v[0],
                    np.nanstd(v[1:], ddof=1),
                    lo,
                    hi,
                    np.isfinite(v[1:]).sum(),
                ]
            )
        for name, values in samples.items():
            delta = samples["safe_fusion_donor"] - values
            lo, hi = np.nanpercentile(delta[1:], [2.5, 97.5])
            paired.append([gene, name, delta[0], lo, hi])
    pd.DataFrame(paired, columns=["gene", "method", "sf_minus_method", "lo", "hi"]).to_csv(
        dest / f"{tissue}_paired.csv", index=False
    )
    pd.DataFrame(rows, columns=["gene", "method", "auc", "se", "lo", "hi", "draws"]).to_csv(
        dest / f"{tissue}.csv", index=False
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for tissue in SOURCES:
        evaluate(tissue)
