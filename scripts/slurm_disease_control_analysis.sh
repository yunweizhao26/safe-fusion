#!/usr/bin/env bash
#SBATCH --job-name=sf-dc-analysis
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --array=0-5
#SBATCH --output=logs/slurm-disease-control-analysis-%A_%a.out
#SBATCH --error=logs/slurm-disease-control-analysis-%A_%a.err

set -euo pipefail

SAFE_FUSION_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$SAFE_FUSION_ROOT"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

ANALYSES=(effects modules annotation)
TISSUES=(pancreas colon)
analysis="${ANALYSES[SLURM_ARRAY_TASK_ID / 2]}"
tissue="${TISSUES[SLURM_ARRAY_TASK_ID % 2]}"

PY=.venv/bin/python
if [[ "${analysis}" == modules || "${analysis}" == annotation ]]; then
  PY=.venv-scanpy/bin/python
fi

"${PY}" "scripts/disease_control_${analysis}.py" --tissue "${tissue}"
echo "analysis=${analysis} tissue=${tissue} elapsed_s=${SECONDS}"
