#!/usr/bin/env bash
#SBATCH --job-name=sf-scvi-baselines
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --array=0-1
#SBATCH --output=logs/slurm-scvi-baselines-%A_%a.out
#SBATCH --error=logs/slurm-scvi-baselines-%A_%a.err

set -euo pipefail

SAFE_FUSION_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$SAFE_FUSION_ROOT"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    corrupted=artifacts/tissue_benchmarks/pancreas/data/pancreas_islets/corrupted/mask_010.h5ad
    coordinates=artifacts/tissue_benchmarks/pancreas/data/pancreas_islets/coordinates/mask_010.parquet
    splits=artifacts/tissue_benchmarks/pancreas/data/pancreas_islets/splits.parquet
    output=artifacts/paper_evidence/baselines/scvi/pancreas
    ;;
  1)
    corrupted=artifacts/tissue_benchmarks/colon/data/colon_epithelial/corrupted/mask_010.h5ad
    coordinates=artifacts/tissue_benchmarks/colon/data/colon_epithelial/coordinates/mask_010.parquet
    splits=artifacts/tissue_benchmarks/colon/data/colon_epithelial/splits.parquet
    output=artifacts/paper_evidence/baselines/scvi/colon
    ;;
esac

.conda-scvi/bin/python scripts/run_scvi_baseline.py \
  --corrupted "${corrupted}" \
  --coordinates "${coordinates}" \
  --splits "${splits}" \
  --output "${output}" \
  --epochs 200 \
  --seed 1729
