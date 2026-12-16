#!/usr/bin/env bash
#SBATCH --job-name=sf-magic-baselines
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --array=0-1
#SBATCH --output=logs/slurm-magic-baselines-%A_%a.out
#SBATCH --error=logs/slurm-magic-baselines-%A_%a.err

set -euo pipefail

SAFE_FUSION_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$SAFE_FUSION_ROOT"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    corrupted=artifacts/tissue_benchmarks/pancreas/data/pancreas_islets/corrupted/mask_010.h5ad
    coordinates=artifacts/tissue_benchmarks/pancreas/data/pancreas_islets/coordinates/mask_010.parquet
    splits=artifacts/tissue_benchmarks/pancreas/data/pancreas_islets/splits.parquet
    output=artifacts/paper_evidence/baselines/magic/pancreas
    ;;
  1)
    corrupted=artifacts/tissue_benchmarks/colon/data/colon_epithelial/corrupted/mask_010.h5ad
    coordinates=artifacts/tissue_benchmarks/colon/data/colon_epithelial/coordinates/mask_010.parquet
    splits=artifacts/tissue_benchmarks/colon/data/colon_epithelial/splits.parquet
    output=artifacts/paper_evidence/baselines/magic/colon
    ;;
esac

.conda-magic/bin/python scripts/run_magic_baseline.py \
  --corrupted "${corrupted}" \
  --coordinates "${coordinates}" \
  --splits "${splits}" \
  --output "${output}" \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --seed 1729
