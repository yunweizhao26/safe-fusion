#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
ROOT=artifacts/paper_evidence/transductive_analyses/thinning_and_scale
DEP=()
[[ -n ${AFTER:-} ]] && DEP=(--dependency="afterok:${AFTER}")
saved=$(sbatch --parsable -J thinning-saved -c 2 --mem=8G -t 00:20:00 "${DEP[@]}" -o "$ROOT/logs/thinning-saved-%j.log" "scripts/analyses/thinning_and_scale/job.sh" .venv/bin/python -u "scripts/analyses/thinning_and_scale/thinning/run.py" saved)
fit=$(sbatch --parsable -J thinning-fit --array=0-7 --mem=64G -t 04:00:00 --dependency="afterok:$saved" -o "$ROOT/logs/thinning-fit-%A_%a.log" "scripts/analyses/thinning_and_scale/job.sh" bash "scripts/analyses/thinning_and_scale/thinning/fit.sh")
sbatch --parsable -J thinning-summary -c 2 --mem=8G -t 00:20:00 --dependency="afterok:$fit" -o "$ROOT/logs/thinning-summary-%j.log" "scripts/analyses/thinning_and_scale/job.sh" .venv/bin/python -u "scripts/analyses/thinning_and_scale/thinning/run.py" summary
