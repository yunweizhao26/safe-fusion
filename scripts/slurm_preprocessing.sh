#!/usr/bin/env bash
#SBATCH --partition=cs
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/artifacts/paper_evidence/additional_analyses/preprocessing/cache/tmp/${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
export MPLCONFIGDIR="$PWD/artifacts/paper_evidence/additional_analyses/preprocessing/cache/matplotlib/${SLURM_JOB_ID}"
export NUMBA_CACHE_DIR="$PWD/artifacts/paper_evidence/additional_analyses/preprocessing/cache/numba/${SLURM_JOB_ID}"
export XDG_CACHE_HOME="$PWD/artifacts/paper_evidence/additional_analyses/preprocessing/cache/xdg/${SLURM_JOB_ID}"
export PYTHONPATH="$PWD/artifacts/paper_evidence/additional_analyses/preprocessing/dependencies${PYTHONPATH:+:$PYTHONPATH}"
OUT=artifacts/paper_evidence/additional_analyses/preprocessing
case "$1" in
 reported-setting)
 .venv/bin/python scripts/preprocessing_evaluate.py --units-manifest "$OUT/units_manifest.json" --selector-root artifacts/paper_evidence/transductive_analyses/transductive_main/masked/selector_overlay --output-dir "$OUT/reported_setting" --methods 'Safe Fusion (transductive)' SVD 'Weighted kNN' ALRA SAVER MAGIC scVI scGPT DCA EnImpute scImpute scRecover
 ;;
 reported-setting-downstream) shift; .venv/bin/python scripts/preprocessing_default_downstream.py "$@" ;;
 *) .venv/bin/python scripts/preprocessing_workflow.py "$@" ;;
esac
