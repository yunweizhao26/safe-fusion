#!/bin/bash
#SBATCH --job-name=lupus-recorded-sex
#SBATCH --partition=cs
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
code=scripts/analyses/lupus_recorded_sex
results=artifacts/paper_evidence/transductive_analyses
output=artifacts/paper_evidence/additional_analyses/lupus_recorded_sex
mkdir -p "$output"
case "${1:?configurations, folds, masked or summary}" in
  configurations)
    cases=(artifacts/paper_evidence/sle_treg_case "$results/sle_transductive/conditional" "$results/sle_donor_labels/conditional" "$results/sle_transductive/conditional_detection" "$results/sle_donor_labels/conditional_detection")
    names=(inductive transductive donor_labels transductive_weighted donor_labels_weighted)
    i=$SLURM_ARRAY_TASK_ID
    .venv-sle/bin/python scripts/analyses/sle_donor_labels/evaluate.py "${cases[i]}" sle_evaluate_zeros.py --set sex --all-donors --output-dir "$output/${names[i]}"
    ;;
  folds) .venv-sle/bin/python "$code/folds.py" ;;
  masked) .venv-sle/bin/python "$code/masked.py" ;;
  summary)
    .venv-sle/bin/python "$code/paired.py"
    .venv-sle/bin/python "$code/masked_paired.py"
    .venv-sle/bin/python "$code/qc.py"
    ;;
  *) echo 'Use configurations, folds, masked or summary' >&2; exit 2 ;;
esac
