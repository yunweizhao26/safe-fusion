import os
import subprocess
import sys

from common import O, INDUCTIVE, MAIN, ROOT, SCREENS, UNITS, base

method = sys.argv[1]
unit = UNITS[int(os.environ["SLURM_ARRAY_TASK_ID"])]
source = base(unit)
output = O / "fits" / method / unit
inputs = [
    "--corrupted",
    str(source / "hybrid.h5ad"),
    "--coordinates",
    str(source / "coordinates.parquet"),
    "--output",
    str(output),
    "--seed",
    "1729",
]
if method == "screcover":
    clusters = (
        INDUCTIVE / "kcluster" / f"deploy_{unit}.json"
        if unit in SCREENS
        else MAIN / "sex_zero_comparators/kcluster" / f"{unit}.json"
    )
    command = [
        str(ROOT / ".venv/bin/python"),
        "scripts/standard_imputers/run_published_method.py",
        "--method",
        "screcover",
        *inputs,
        "--splits",
        str(source / "splits.parquet"),
        "--kcluster-json",
        str(clusters),
        "--ncores",
        os.environ["SLURM_CPUS_PER_TASK"],
    ]
elif method == "scgpt":
    command = [
        str(ROOT / ".venv-baselines/bin/python"),
        "scripts/run_scgpt_gene_prediction.py",
        *inputs,
        "--ckpt-dir",
        "external_data/baselines/scgpt_human",
        "--batch-size",
        "64",
        "--gene-batch-size",
        "512",
        "--max-length",
        "1200",
        "--device",
        "cuda",
    ]
else:
    raise ValueError(method)
subprocess.run(command, check=True)
