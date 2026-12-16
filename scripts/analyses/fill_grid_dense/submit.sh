#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
O=artifacts/paper_evidence/transductive_analyses/fill_grid_dense
C=scripts/analyses/fill_grid_dense
mkdir -p "$O/logs" "$O/tmp"
main_units=$(sbatch --parsable -p cs -J fill-grid-dense-main-unit --array=0-7%2 -o "$O/logs/main-%A_%a.log" "$C/job.sh" main-unit)
dense=$(sbatch --parsable -p cs -J fill-grid-dense-dense-unit --array=0-7%2 --dependency="afterok:$main_units" -o "$O/logs/dense-%A_%a.log" "$C/job.sh" dense-unit)
sbatch --parsable -p cs -J fill-grid-dense-summary --dependency="afterok:$dense" -o "$O/logs/summary-%j.log" "$C/job.sh" summary
