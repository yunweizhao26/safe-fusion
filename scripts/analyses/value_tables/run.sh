#!/bin/bash
#SBATCH --partition=cs
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
O=artifacts/paper_evidence/transductive_analyses/value_tables
export TMPDIR=$PWD/$O/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR"
case "$1" in
  linear|masked) .venv/bin/python scripts/analyses/value_tables/tables.py "$@" ;;
  rule|recorded|thinning) .venv/bin/python scripts/analyses/value_tables/extra.py "$@" ;;
  summary) .venv/bin/python scripts/analyses/value_tables/detection_rule.py ;;
  *) echo 'Use linear, masked, rule, recorded, thinning or summary' >&2; exit 2 ;;
esac
