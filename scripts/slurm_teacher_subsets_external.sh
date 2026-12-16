#!/usr/bin/env bash
#SBATCH --job-name=external-cost
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --output=artifacts/paper_evidence/additional_analyses/teacher_subsets/logs/external-cost-%j.out
#SBATCH --error=artifacts/paper_evidence/additional_analyses/teacher_subsets/logs/external-cost-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
exec .venv/bin/python scripts/teacher_subsets_external.py --end-to-end "$@"
