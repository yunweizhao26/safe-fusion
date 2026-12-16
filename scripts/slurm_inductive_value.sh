#!/usr/bin/env bash
#SBATCH --job-name=sf-inductive-value
#SBATCH --partition=cs
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/slurm-inductive-value-%x-%A_%a.out
#SBATCH --error=logs/slurm-inductive-value-%x-%A_%a.err

set -euo pipefail

SAFE_FUSION_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$SAFE_FUSION_ROOT"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

PY=.venv/bin/python
OUT=artifacts/paper_evidence/inductive_analyses/inductive_ablations/value
LF=artifacts/paper_evidence/benchmark_builds/fold_specific
TT=artifacts/paper_evidence/benchmark_builds/thinning_transfer/mask_trained
CCF=artifacts/paper_evidence/inductive_analyses/colon_crossfit
COL=artifacts/tissue_benchmarks/colon/data/colon_epithelial
COL_METHODS=artifacts/tissue_benchmarks/colon/methods/standardized/colon_epithelial/mask_010
STAGE="${STAGE:?set STAGE}"
task="${SLURM_ARRAY_TASK_ID:-0}"
VALUES=(conditional rate_poisson rate_negbin conditional_detection poisson_all poisson_all_unweighted)
FIT_UNITS=(pancreas_0 pancreas_1 pancreas_2 colon norman_crispra
           colon_thinning_050 colon_thinning_025 pancreas_thinning_050_0 pancreas_thinning_050_1 pancreas_thinning_050_2
           norman_thinning_050 colon_0 colon_1 colon_2 colon_thinning_050_0 colon_thinning_050_1 colon_thinning_050_2
           colon_thinning_025_0 colon_thinning_025_1 colon_thinning_025_2)

fit_paths() {
  local key="$1" root
  fit_split=development
  case "${key}" in
    pancreas_?)
      root="${LF}/pancreas_crossfit/fold_${key##*_}"
      input="${root}/corrupted.h5ad"; coordinates="${root}/coordinates.parquet"; splits="${root}/splits.parquet"; teachers="${root}"
      ;;
    colon)
      input="${COL}/corrupted/mask_010.h5ad"; coordinates="${COL}/coordinates/mask_010.parquet"; splits="${COL}/splits.parquet"
      teachers="${COL_METHODS}"; fit_split=validation
      ;;
    colon_?)
      root="${CCF}/fold_${key##*_}"
      input="${root}/corrupted.h5ad"; coordinates="${root}/coordinates.parquet"; splits="${root}/splits.parquet"; teachers="${root}"
      fit_split=validation
      ;;
    colon_thinning_*_?)
      root="${CCF}/thinning/mask_trained/${key}"
      input="${root}/input/hybrid.h5ad"; coordinates="${root}/input/coordinates.parquet"; splits="${root}/input/splits.parquet"
      teachers="${root}"; fit_split=validation
      ;;
    norman_crispra)
      root="${LF}/norman_crispra"
      input="${root}/corrupted.h5ad"; coordinates="${root}/coordinates.parquet"; splits="${root}/splits.parquet"; teachers="${root}/methods"
      ;;
    *_thinning_*)
      root="${TT}/${key}"
      input="${root}/input/hybrid.h5ad"; coordinates="${root}/input/coordinates.parquet"; splits="${root}/input/splits.parquet"
      teachers="${root}"
      if [[ "${key}" == colon_* ]]; then fit_split=validation; fi
      ;;
    *) echo "unknown fit unit ${key}" >&2; return 2 ;;
  esac
}

case "${STAGE}" in
  inner)
    "${PY}" scripts/inductive_value_inner.py --array-index "${task}" --output-root "${OUT}/inner" --seed 1729
    ;;
  select)
    "${PY}" scripts/inductive_value_select.py --inner-root "${OUT}/inner" --output-dir "${OUT}/selection" --draws 2000 --seed 1729
    ;;
  fit)
    key="${FIT_UNITS[task]}"
    fit_paths "${key}"
    "${PY}" scripts/inductive_value_models.py --input "${input}" --coordinates "${coordinates}" --splits "${splits}" \
      --teacher-root "${teachers}" --fit-split "${fit_split}" --values "${VALUES[@]}" \
      --output-root "${OUT}/imputations/${key}" --seed 1729
    ;;
  evaluate)
    "${PY}" scripts/inductive_value_evaluate.py --imputation-root "${OUT}/imputations" --values "${VALUES[@]}" \
      --output-dir "${OUT}/test" --draws 2000 --seed 1729
    ;;
  *)
    echo "unknown STAGE ${STAGE}" >&2
    exit 2
    ;;
esac
