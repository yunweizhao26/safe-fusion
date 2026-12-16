from pathlib import Path
import sys, json, h5py
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path.cwd() / "scripts"))
from sle_prepare import read_column

out = Path("artifacts/paper_evidence/additional_analyses/lupus_recorded_sex").resolve()
r = json.load(open("artifacts/paper_evidence/sle_treg_case/sex/prepare_report.json"))
df = pd.DataFrame(r["sex_by_expression"]).set_index("donor")
added = list(df.index[df.metadata_sex != df.expression_sex])
assert len(added) == 2
genes = [
    "XIST",
    "RPS4Y1",
    "DDX3Y",
    "UTY",
    "KDM5D",
    "EIF1AY",
    "ZFY",
    "USP9Y",
    "TMSB4Y",
    "NLGN4Y",
    "PRKY",
    "TXLNGY",
    "RPS4Y2",
    "TBL1Y",
    "AMELY",
]
with h5py.File("external_data/cellxgene/c55dc602-d168-4d15-acc1-5de4f2f5d551.h5ad") as f:
    g = f["obs"]
    x = pd.DataFrame(
        {
            key: read_column(g[key])
            for key in [
                "donor_id",
                "ind_cov",
                "sex",
                "sex_ontology_term_id",
                "sample_uuid",
                "Processing_Cohort",
                "library_uuid",
                "disease",
                "author_cell_type",
            ]
        }
    )
    x.index = read_column(g[g.attrs["_index"]])
    x = x.rename(columns={"donor_id": "donor"})
    with h5py.File("external_data/prepared/sle_sex.h5ad") as a:
        selected = read_column(a["obs"][a["obs"].attrs["_index"]])
        assert x.loc[selected, "donor"].tolist() == read_column(a["obs/donor"]).tolist()
    x["held"] = ~x.index.isin(selected)
    print("source", x.loc[x.donor.isin(added)].groupby("donor").nunique().to_numpy(), flush=True)
    print(
        "shared libraries",
        len(set(x.loc[x.donor == added[0], "library_uuid"]) & set(x.loc[x.donor == added[1], "library_uuid"])),
        flush=True,
    )
    print(
        "donors with variable donor-level annotations:",
        (x.groupby("donor")[["ind_cov", "sex", "sex_ontology_term_id", "disease"]].nunique() > 1).sum().to_dict(),
        flush=True,
    )
    print("repeat donors", (x.groupby("donor").sample_uuid.nunique() > 1).sum(), flush=True)
    print("donor id agrees with ind_cov", (x.donor == x.ind_cov).mean(), flush=True)
    print(
        "ind_cov maps to multiple donor IDs",
        (x.groupby("ind_cov").donor.nunique() > 1).sum(),
        "shared samples",
        len(set(x.loc[x.donor == added[0], "sample_uuid"]) & set(x.loc[x.donor == added[1], "sample_uuid"])),
        flush=True,
    )
    gene_names = pd.Index(read_column(f["raw/var/feature_name"]))
    genes = [g for g in genes if g in gene_names]
    print("panel", genes, flush=True)
    assert all((gene_names == g).sum() == 1 for g in genes)
    ix = np.array([np.flatnonzero(gene_names == g)[0] for g in genes])
    raw = f["raw/X"]
    ptr = raw["indptr"][:]
    cols = []
    for start in range(0, len(x), 4000):
        end = min(len(x), start + 4000)
        sub = x.iloc[start:end]
        if not (sub.Processing_Cohort == "2.0").any() and not sub.donor.isin(added).any():
            continue
        bounds = slice(ptr[start], ptr[end])
        mat = sparse.csr_matrix(
            (raw["data"][bounds], raw["indices"][bounds], ptr[start : end + 1] - ptr[start]),
            shape=(len(sub), len(gene_names)),
        )
        counts = pd.DataFrame(mat[:, ix].toarray(), columns=genes, index=sub.index)
        counts["library"] = mat.sum(axis=1).A1
        data = sub.join(counts)
        cols.append(data.loc[(data.Processing_Cohort == "2.0") | data.donor.isin(added)])
x = pd.concat(cols)
x["n"] = 1
x["Y6"] = x[genes[2:8]].sum(axis=1)
x["extra"] = x[genes[8:]].sum(axis=1)
x["RPS4Y1_detected"] = (x.RPS4Y1 > 0).astype(int)
x["XIST_detected"] = (x.XIST > 0).astype(int)


def summarize(data, by):
    q = data.groupby(by)[genes + ["Y6", "extra", "library", "n", "RPS4Y1_detected", "XIST_detected"]].sum()
    q["R_rate"] = q.RPS4Y1_detected / q.n
    q["X_rate"] = q.XIST_detected / q.n
    for g in ["Y6", "extra", "XIST", "RPS4Y1"]:
        q[g + "_cp10k"] = 1e4 * q[g] / q.library
    return q


q = summarize(x, ["donor", "sex"]).reset_index()
q["Y7_cp10k"] = q.Y6_cp10k + q.RPS4Y1_cp10k
q["discordant"] = (q.Y7_cp10k > q.XIST_cp10k) != (q.sex == "male")
print("cohort 2 counts and discordance", q.groupby("sex").discordant.agg(["size", "sum"]).to_dict())
print("cohort 2 Y6 cp10k median", q.groupby("sex").Y6_cp10k.median().to_dict())
print("cohort 2 without endpoints", q.groupby("sex").Y6_cp10k.agg(["min", "max"]).to_dict())
print("additional marker totals", q.groupby("sex")[genes[8:]].sum().to_dict())
cc = x[x.donor.isin(added)]
q = summarize(cc, ["sex", "held"])
print(q.round(4).to_string())
q.to_csv(out / "additional_cells.csv")
for by in ["author_cell_type", "library_uuid"]:
    z = summarize(cc, ["sex", by]).reset_index()
    z = z.loc[z.n >= 50]
    print(
        by,
        "groups with >=50 cells",
        z.groupby("sex").n.agg(["sum", "size"]).to_dict(),
        z.groupby("sex").Y6_cp10k.agg(["min", "max"]).to_dict(),
    )
