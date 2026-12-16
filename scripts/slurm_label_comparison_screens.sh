#!/bin/bash
#SBATCH --partition=cs
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=artifacts/paper_evidence/additional_analyses/label_comparators/screens/%x-%j.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python scripts/label_comparison_screens.py
