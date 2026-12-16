from pathlib import Path
import pandas as pd

O = Path.cwd() / "artifacts/paper_evidence/transductive_analyses/curves_and_replicates/fill_curves"
f = pd.read_csv(O / "selector_f1_fillrate_allcell_1000_points.csv")
comparators = ["Weighted kNN", "SVD", "ALRA", "SAVER", "MAGIC", "scVI", "scGPT"]
rows = []
for dataset, frame in f.groupby("dataset"):
    wins = []
    strict = []
    margins = []
    for _, point in frame[frame.coverage_index < 100].groupby("coverage_index"):
        point = point.set_index("method")

        def counts(name):
            r = point.loc[name]
            values = [r.n_true_positive, r.n_selected, r.n_masked_positives]
            assert all(float(v).is_integer() for v in values)
            tp, selected, positive = map(int, values)
            return 2 * tp, selected + positive

        numerator, denominator = counts("Safe Fusion (transductive)")
        differences = []
        margin = []
        for method in comparators:
            n, d = counts(method)

            difference = numerator * d - n * denominator
            differences.append(difference)
            margin.append(difference / (denominator * d))
        wins.append(all(v >= 0 for v in differences))
        strict.append(all(v > 0 for v in differences))
        margins.append(min(margin))
    assert len(wins) == 100
    rows.append(
        dict(
            dataset=dataset,
            n_fractions=100,
            highest=sum(wins),
            strictly_highest=sum(strict),
            minimum_margin=min(margins),
        )
    )
pd.DataFrame(rows).to_csv(O / "highest_f1.csv", index=False)
print(rows)
