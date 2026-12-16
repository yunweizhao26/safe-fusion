#!/bin/bash
#SBATCH --partition=cs
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --job-name=feature-models
#SBATCH --output=artifacts/paper_evidence/additional_analyses/feature_importance/refit-%A_%a.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
.venv/bin/python scripts/feature_importance_permute.py "$SLURM_ARRAY_TASK_ID"
