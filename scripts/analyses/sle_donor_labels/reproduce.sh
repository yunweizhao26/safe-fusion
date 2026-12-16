#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
O=artifacts/paper_evidence/transductive_analyses/sle_donor_labels
export PYTHONDONTWRITEBYTECODE=1
python "scripts/analyses/sle_donor_labels/setup.py"
submit() {
  sbatch --parsable -p cs --output="$O/logs/%x-%A_%a.out" --error="$O/logs/%x-%A_%a.err" "$@"
}
gpu=$(submit -J sle-labels-scvi --partition=l40s_public --gres=gpu:l40s:1 --time=01:00:00 --mem=48G --array=0-11 --export=ALL,STAGE=scvi "scripts/analyses/sle_donor_labels/pipeline.sh")
chain=$(submit -J sle-labels-chain --array=0-11 --dependency=aftercorr:$gpu --export=ALL,STAGE=chain "scripts/analyses/sle_donor_labels/pipeline.sh")
e1=$(submit -J sle-labels-fused --array=0-6 --mem=128G --dependency=afterok:$chain --export=ALL,STAGE=evaluate,VARIANT=conditional "scripts/analyses/sle_donor_labels/pipeline.sh")
e2=$(submit -J sle-labels-detect --array=0-6 --mem=128G --dependency=afterok:$chain --export=ALL,STAGE=evaluate,VARIANT=conditional_detection "scripts/analyses/sle_donor_labels/pipeline.sh")
ap=$(submit -J sle-labels-ap --dependency=afterok:$chain --cpus-per-task=8 --mem=32G --time=02:00:00 --wrap="export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8; .venv-sle/bin/python scripts/analyses/sle_donor_labels/ap_bootstrap.py")
submit -J sle-labels-report --dependency=afterok:$e1:$e2:$ap --cpus-per-task=2 --mem=8G --time=00:30:00 --wrap=".venv-sle/bin/python scripts/analyses/sle_donor_labels/report.py"
