#!/usr/bin/env bash
#SBATCH --job-name=teacher-fit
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
units=(pancreas_0 pancreas_1 pancreas_2 colon_0 colon_1 colon_2 norman_crispra)
phase="${1:?outer or inner}"
unit="${units[SLURM_ARRAY_TASK_ID / 31]}"
mask="$((SLURM_ARRAY_TASK_ID % 31 + 1))"
extra=()
if [[ "$phase" == inner ]]; then extra+=(--inner-split); fi
exec .venv/bin/python scripts/fusion_value_selectors.py \
  --units-manifest "$root/units_manifest.json" --unit "$unit" --unit-keys "$unit" \
  --output-root "$root/$phase" --transductive-root "$root/cached_teachers" \
  --subset-mask "$mask" --refit-fused-value --seed 1729 "${extra[@]}"
