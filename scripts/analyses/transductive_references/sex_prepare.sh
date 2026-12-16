#!/bin/bash
set -euo pipefail
f=$SLURM_ARRAY_TASK_ID
S=artifacts/paper_evidence/benchmark_builds/fold_specific/pancreas_crossfit/fold_$f
.venv/bin/python scripts/build_deployment_inputs.py --truth "$S/prepared.h5ad" --corrupted "$S/corrupted.h5ad" --coordinates "$S/coordinates.parquet" --splits "$S/splits.parquet" --output-dir "artifacts/paper_evidence/transductive_analyses/transductive_references/sex_zeros/deployment_benchmark/pancreas_$f"
