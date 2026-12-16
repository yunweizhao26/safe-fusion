#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
out=artifacts/paper_evidence/transductive_analyses/fill_grid
main_units=$(sbatch --parsable -J fill-grid-main-unit --array=0-7 -o "$out/logs/main-%A_%a.log" "scripts/analyses/fill_grid/job.sh" main-unit)
grid=$(sbatch --parsable -J fill-grid-unit --array=0-7 --dependency="afterok:$main_units" -o "$out/logs/grid-%A_%a.log" "scripts/analyses/fill_grid/job.sh" grid-unit)
sbatch --parsable -J fill-grid-summary --dependency="afterok:$grid" -o "$out/logs/summary-%j.log" "scripts/analyses/fill_grid/job.sh" summary
