#!/usr/bin/env bash
#SBATCH --job-name=teacher-evaluate
#SBATCH --partition=cs
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
root=artifacts/paper_evidence/additional_analyses/teacher_subsets
phase="${1:?inner or outer}"
scopes=(Pancreas Colon CRISPRa pancreas_0 pancreas_1 pancreas_2 colon_0 colon_1 colon_2 norman_crispra)
scope="${scopes[SLURM_ARRAY_TASK_ID]}"
if ((SLURM_ARRAY_TASK_ID < 3)); then flag=--dataset; else flag=--unit; fi
exec .venv/bin/python scripts/teacher_subsets_evaluate.py \
 --manifest "$root/units_manifest.json" --selector-root "$root/$phase" \
 "$flag" "$scope" --output "$root/evaluation/${phase}_${scope}.csv" --draws 2000 --seed 1729
