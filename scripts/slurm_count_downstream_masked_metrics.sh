#!/usr/bin/env bash
#SBATCH --job-name=sf-masked_metrics
#SBATCH --partition=cs,cpu_short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/slurm-masked_metrics-%j.out
#SBATCH --error=logs/slurm-masked_metrics-%j.err

set -euo pipefail

SAFE_FUSION_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$SAFE_FUSION_ROOT"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"

MANIFEST="${MANIFEST:-artifacts/paper_evidence/benchmark_builds/fold_specific/units_manifest.json}"
COLON_CF="${COLON_CF:-artifacts/paper_evidence/inductive_analyses/colon_crossfit}"

.venv/bin/python scripts/count_downstream_masked_metrics.py --units-manifest "${MANIFEST}" --draws 2000 --seed 1729
echo "step=masked_metrics_metrics elapsed_s=${SECONDS}"

.venv/bin/python scripts/count_downstream_masked_metrics.py --units-manifest "${COLON_CF}/units_manifest.json" \
  --unit-keys colon_0 colon_1 colon_2 --selector-root "${COLON_CF}/fusion_value/selectors" \
  --probability-root "${COLON_CF}/fusion_value/nonzero_probability" \
  --published "${COLON_CF}/masked_f1_paired_bootstrap.csv" \
  --output-dir artifacts/paper_evidence/inductive_analyses/downstream/masked_metrics_metrics/colon_crossfit --draws 2000 --seed 1729
echo "step=masked_metrics_metrics_colon_crossfit elapsed_s=${SECONDS}"
.venv/bin/python scripts/count_downstream_screen_f1.py
echo "step=screen_f1 elapsed_s=${SECONDS}"
