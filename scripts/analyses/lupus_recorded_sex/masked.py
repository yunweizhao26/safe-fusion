import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd() / "scripts"))
import sle_common as c
from sle_fills import tie_broken_order

out = Path("artifacts/paper_evidence/additional_analyses/lupus_recorded_sex").resolve()
base = c.CASE.parent / "transductive_analyses" / "sle_donor_labels/conditional"
fold = int(os.environ["SLURM_ARRAY_TASK_ID"])
rel = Path("main") / f"fold_{fold}" / "masked"
u = c.load_unit("main", fold, "masked", base)
rows, cols = c.candidates(u)
don = u.obs.donor.astype(str).to_numpy()
ds, dc = np.unique(don, return_inverse=True)
dd = dc[rows]
y = u.masked[rows, cols].astype(int)
assert np.array_equal(y, u.recorded[rows, cols] > 0)
table = []


def test(name, first):
    for k in range(1, 11):
        sel = first <= k
        st = np.bincount(dd[sel], minlength=len(ds))
        tp = np.bincount(dd[sel & (y == 1)], minlength=len(ds))
        pos = np.bincount(dd[y == 1], minlength=len(ds))
        for i in np.unique(dd):
            table.append(
                dict(
                    unit=ds[i],
                    method=name,
                    fraction=k / 100,
                    n_selected=st[i],
                    n_true_positive=tp[i],
                    n_masked_positives=pos[i],
                )
            )


def ranked(name, val):
    assert np.isfinite(val).all()
    test(name, c.first_fill(tie_broken_order(val, c.SEED + 100 * fold), None))
    print(name, "done", flush=True)


with np.load(base / rel / "fills/Safe_Fusion.npz") as z:
    assert np.array_equal(rows, z["rows"]) and np.array_equal(cols, z["cols"])
    test("Safe Fusion", z["first_global"])
for teacher in ["graph_smooth", "scvi"]:
    t = base / rel / "teachers" / teacher
    meta = json.loads((t / "metadata.json").read_text())
    assert meta["scale"] == "counts" and meta["gene_ids"] == u.genes and meta["cell_ids"] == list(u.obs.index)
    assert meta["parameters"]["condition_column"] == "donor" and meta["parameters"]["fit_cells"] == len(don)
    val = np.maximum(np.load(t / "mean.npy", mmap_mode="r")[rows, cols], 0).astype(np.float32)
    ranked(teacher + " donor", val)
lib = u.counts.sum(axis=1, dtype=np.float64)
q = np.array([u.counts[don == donor].sum(axis=0, dtype=np.float64) for donor in ds])
q /= q.sum(axis=1, keepdims=True)
ranked("Expected donor", -np.expm1(-lib[rows] * q[dd, cols]).astype(np.float32))
pd.DataFrame(table).to_parquet(out / f"masked_{fold}.parquet")
