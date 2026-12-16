import json
import os
from pathlib import Path
import subprocess
import sys
import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "artifacts/paper_evidence/transductive_analyses/published_downstream_allcells"
UNITS = json.loads((OUT / "units.json").read_text())


def main():
    assert os.environ.get("SLURM_JOB_ID")
    method, index = sys.argv[1], int(sys.argv[2])
    base = method.removesuffix("_all_cells")
    u = UNITS[index]
    p = ROOT / u["source_dir"]
    dest = OUT / "fits" / method / u["key"]
    dest.mkdir(parents=True)
    old = (
        p / "inductive/svd_impute" if base == "svd" else OUT.parent / "thinning_and_scale/thinning" / u["key"] / "alra"
    )
    meta = json.loads((old / "metadata.json").read_text())
    assert meta["parameters"]["test_used_for_fit"] is False
    assert meta["seed"] == 1729 and meta["scale"] == "counts"
    script = ROOT / "scripts/analyses/published_downstream_allcells" / f"run_{base}.py"
    common = ["--splits", str(p / "splits.parquet"), "--seed", str(meta["seed"])]
    if base == "svd":
        assert meta["parameters"]["svd_components"] == 50
        common += [
            "--method",
            "svd_impute",
            "--input",
            str(p / "hybrid.h5ad"),
            "--coordinates",
            str(p / "coordinates.parquet"),
            "--components",
            "50",
        ]
    else:
        assert meta["parameters"]["power_iterations"] == 2 and meta["parameters"]["quantile_prob"] == 0.001
        common += [
            "--corrupted",
            str(p / "hybrid.h5ad"),
            "--components",
            "100",
            "--power-iterations",
            "2",
            "--quantile-prob",
            "0.001",
        ]
    a = ad.read_h5ad(p / "hybrid.h5ad", backed="r")
    cells = a.obs_names.astype(str).tolist()
    genes = a.var_names.astype(str).tolist()
    shape = a.shape
    a.file.close()
    split = pd.read_parquet(p / "splits.parquet").set_index("cell_id").loc[cells, "split"].to_numpy()
    test = split == "test"
    assert meta["cell_ids"] == cells and meta["gene_ids"] == genes
    cmd = [str(ROOT / ".venv/bin/python"), str(script), *common, "--output", str(dest), "--transductive"]
    subprocess.run(cmd, check=True)
    new = json.loads((dest / "metadata.json").read_text())
    values = np.load(dest / "mean.npy", mmap_mode="r")
    assert values.shape == shape and np.isfinite(values).all() and (values >= 0).all()
    assert new["cell_ids"] == cells and new["gene_ids"] == genes and new["scale"] == meta["scale"]
    assert new["parameters"]["test_used_for_fit"] is True and new["parameters"]["fit_cells"] == len(cells)
    assert new["parameters"]["heldout_test_cells"] == int(test.sum())


if __name__ == "__main__":
    main()
