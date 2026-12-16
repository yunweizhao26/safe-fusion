#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
out=artifacts/paper_evidence/transductive_analyses/known_zeros_additional
code=scripts/analyses/known_zeros_additional
mkdir -p "$out/logs" "$out/fits"
submit() {
    local stage=$1; shift
    sbatch --parsable -J "known-zeros-$stage" -o "$out/logs/$stage-%A_%a.log" "$@"
}
recover=$(submit screcover -p cs --array=0-7 -c 32 --mem=96G -t 18:00:00 "$code/run.sh" "$code/fit.py" screcover)
gpt=$(submit scgpt -p h200_courant --array=0-7 -c 8 --mem=64G --gres=gpu:h200:1 -t 02:00:00 "$code/run.sh" "$code/fit.py" scgpt)
submit evaluate -p cs --dependency="afterok:$recover:$gpt" -c 2 --mem=16G -t 01:00:00 "$code/run.sh" "$code/evaluate.py"
