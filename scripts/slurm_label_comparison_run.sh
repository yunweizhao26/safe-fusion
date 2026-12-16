#!/bin/bash
#SBATCH --partition=cs
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=artifacts/paper_evidence/additional_analyses/label_comparators/%x-%A_%a.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
export TMPDIR="$PWD/artifacts/paper_evidence/additional_analyses/label_comparators/tmp"
mkdir -p "$TMPDIR"
.venv/bin/python scripts/label_comparison_run.py "$SLURM_ARRAY_TASK_ID"
