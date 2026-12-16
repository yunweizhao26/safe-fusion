#!/bin/bash
#SBATCH --partition=cs
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=artifacts/paper_evidence/additional_analyses/label_comparators/%x-%A_%a.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sets=(adamson_crispri norman_crispra Pancreas Colon pancreas colon)
if ((SLURM_ARRAY_TASK_ID < 4)); then stage=masked; else stage=sex; fi
.venv/bin/python scripts/label_comparison_evaluate.py "$stage" "${sets[$SLURM_ARRAY_TASK_ID]}"
