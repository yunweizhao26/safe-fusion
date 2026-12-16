#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
O=artifacts/paper_evidence/transductive_analyses/transductive_comparators
mkdir -p "$O/logs"
alra=$(sbatch --parsable -p cs --array=0-6 --job-name=comparators-alra -o "$O/logs/alra-%A_%a.log" "scripts/analyses/transductive_comparators/run.sh" alra)
evaluate=$(sbatch --parsable -p cs --array=0-2 --dependency=afterok:"$alra" --kill-on-invalid-dep=yes --job-name=comparators-eval -o "$O/logs/evaluate-%A_%a.log" "scripts/analyses/transductive_comparators/run.sh" evaluate)
sbatch --parsable -p cs --dependency=afterok:"$evaluate" --kill-on-invalid-dep=yes --job-name=comparators-report -o "$O/logs/report-%j.log" "scripts/analyses/transductive_comparators/run.sh" report
