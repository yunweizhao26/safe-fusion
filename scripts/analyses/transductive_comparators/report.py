import pandas as pd

from workflow import OUT, DATASETS

absolute = pd.concat([pd.read_csv(OUT / "evaluate" / d / "absolute.csv") for d in DATASETS])
paired = pd.concat([pd.read_csv(OUT / "evaluate" / d / "paired_differences.csv") for d in DATASETS])
for dataset, n in zip(DATASETS, (24, 34, 66)):
    assert (absolute.loc[absolute.dataset == dataset, "n_units"] == n).all()
absolute.to_csv(OUT / "absolute.csv", index=False, float_format="%.4f")
paired.to_csv(OUT / "paired_differences.csv", index=False, float_format="%.4f")
