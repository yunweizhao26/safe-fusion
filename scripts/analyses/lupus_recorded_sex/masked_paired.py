from pathlib import Path
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path.cwd() / "scripts"))
from paired_masked_f1_bootstrap import unit_arrays

out = Path("artifacts/paper_evidence/additional_analyses/lupus_recorded_sex").resolve()
frame = pd.concat([pd.read_parquet(out / f"masked_{i}.parquet") for i in range(3)])
p = out.parents[1] / "transductive_analyses/sle_donor_labels/conditional/results/masked"
saved = pd.read_parquet(p / "masked_f1_unit_counts.parquet")
cols = ["n_selected", "n_true_positive", "n_masked_positives"]
bydonor = saved[["unit", "group"]].drop_duplicates().set_index("unit", verify_integrity=True).group
frame["group"] = frame.unit.map(bydonor)
units = sorted(frame.unit.unique(), key=lambda u: bydonor.loc[u] + ":" + u)
assert len(units) == 32


def arrays(t, name):
    return unit_arrays(t[t.method == name], units)


sf = arrays(frame, "Safe Fusion")
rng = np.random.default_rng(1729)
draws = rng.integers(0, 32, (2000, 32))
weights = np.vstack([np.ones(32)] + [np.bincount(d, minlength=32) for d in draws])


def f1(a):
    np.testing.assert_array_equal(a[cols[2]], sf[cols[2]])
    return (200 * (weights @ a[cols[1]]) / (weights @ (a[cols[0]] + a[cols[2]]))).mean(axis=1)


ref = f1(sf)
rows = []
for method in list(frame.method.unique()) + ["scVI", "Weighted kNN", "SVD", "MAGIC"]:
    z = f1(arrays(frame if method in frame.method.unique() else saved, method))
    lo, hi = np.quantile((ref - z)[1:], [0.025, 0.975])
    rows.append(dict(method=method, mean_f1=z[0], delta=ref[0] - z[0], low=lo, high=hi))
report = pd.DataFrame(rows)
print(report.to_string(index=False))
report.to_csv(out / "masked_paired.csv", index=False)
