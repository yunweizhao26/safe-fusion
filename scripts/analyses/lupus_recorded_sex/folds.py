import os, sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd() / "scripts"))
import sle_common as c
from sle_fills import tie_broken_order

out = Path("artifacts/paper_evidence/additional_analyses/lupus_recorded_sex").resolve()
base = c.CASE.parent / "transductive_analyses"
sf = {
    "SF inductive": c.CASE,
    "SF": base / "sle_transductive/conditional",
    "SF donor": base / "sle_donor_labels/conditional",
}
fold = int(os.environ["SLURM_ARRAY_TASK_ID"])
rel = Path("sex") / f"fold_{fold}" / "deploy"
u = c.load_unit("sex", fold, "deploy")
rows, cols = c.candidates(u)
don = u.obs.donor.astype(str).to_numpy()
ds, count = np.unique(don[u.test], return_counts=True)
genes = ["RPS4Y1", "XIST"]
idx = {g: np.where(cols == u.genes.index(g))[0] for g in genes}
np.testing.assert_array_equal(u.recorded[u.test], u.counts[u.test])
h = []


def hist(name, score):
    for gene, ix in idx.items():
        for donor, n in zip(ds, count):
            v = score[ix[don[rows[ix]] == donor]]
            h.append(dict(donor=donor, n=int(n), gene=gene, method=name, bins=np.bincount(v, minlength=11).tolist()))


def score_of(first, val):
    return np.where((first <= 10) & (val > 0), 11 - first.astype(int), 0)


def saved(root, m):
    with np.load(root / rel / "fills" / (m.replace(" ", "_") + ".npz")) as z:
        assert np.array_equal(rows, z["rows"]) and np.array_equal(cols, z["cols"])
        return score_of(z["first_global"], z["value"])


for name, path in sf.items():
    hist(name, saved(path, "Safe Fusion"))
for method in ["SVD", "MAGIC", "scVI", "Weighted kNN"]:
    hist(method, saved(c.CASE, method))


def ranked(name, val):
    if not np.isfinite(val).all():
        raise ValueError(name)
    first = c.first_fill(tie_broken_order(val, c.SEED + 100 * fold), None)
    hist(name, score_of(first, val))
    print(name, "done", flush=True)


for name, path in list(sf.items())[1:]:
    for teacher in ["graph_smooth", "scvi"]:
        t = path / rel / "teachers" / teacher
        meta = json.loads((t / "metadata.json").read_text())
        assert meta["scale"] == "counts" and meta["gene_ids"] == u.genes and meta["cell_ids"] == list(u.obs.index)
        val = np.maximum(np.load(t / "mean.npy", mmap_mode="r")[rows, cols], 0).astype(np.float32)
        ranked(teacher + (" donor" if name == "SF donor" else " all"), val)
lib = u.counts.sum(axis=1, dtype=np.float64)
q = np.empty_like(u.counts, dtype=np.float64)
for donor in ds:
    ids = don == donor
    totals = u.counts[ids].sum(axis=0, dtype=np.float64)
    q[ids] = totals / totals.sum()
ranked("Expected donor", -np.expm1(-lib[rows] * q[rows, cols]).astype(np.float32))
names = sorted(set(don))
for rec in h:
    rec["donor"] = names.index(rec["donor"])
(out / f"fold_{fold}.json").write_text(json.dumps(h))
