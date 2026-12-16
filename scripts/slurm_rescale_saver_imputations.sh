#!/usr/bin/env bash
#SBATCH --job-name=sf-saver-rescale
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=logs/slurm-saver-rescale-%j.out
#SBATCH --error=logs/slurm-saver-rescale-%j.err

set -euo pipefail

SAFE_FUSION_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$SAFE_FUSION_ROOT"

B=artifacts/paper_evidence/baselines/saver
.venv/bin/python scripts/rescale_saver_imputations.py --imputation "${B}/pancreas_mask_010" \
  --corrupted artifacts/tissue_benchmarks/pancreas/data/pancreas_islets/corrupted/mask_010.h5ad
.venv/bin/python scripts/rescale_saver_imputations.py --imputation "${B}/colon_mask_010" \
  --corrupted artifacts/tissue_benchmarks/colon/data/colon_epithelial/corrupted/mask_010.h5ad
