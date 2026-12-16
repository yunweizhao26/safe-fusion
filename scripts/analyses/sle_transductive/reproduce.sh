#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
O=artifacts/paper_evidence/transductive_analyses/sle_transductive
python "scripts/analyses/sle_transductive/setup.py"
submit() { sbatch --parsable -p cs --output="$O/logs/%x-%A_%a.out" --error="$O/logs/%x-%A_%a.err" "$@"; }
c=$(submit -J sf-sle-chain --array=0-11 --export=ALL,STAGE=chain "scripts/analyses/sle_transductive/pipeline.sh")
e1=$(submit -J sf-sle-cond --array=0-6 --mem=128G --dependency=afterok:$c --export=ALL,STAGE=evaluate,VARIANT=conditional "scripts/analyses/sle_transductive/pipeline.sh")
e2=$(submit -J sf-sle-det --array=0-6 --mem=128G --dependency=afterok:$c --export=ALL,STAGE=evaluate,VARIANT=conditional_detection "scripts/analyses/sle_transductive/pipeline.sh")
ap=$(submit -J sf-sle-ap --dependency=afterok:$c --cpus-per-task=8 --mem=32G --time=02:00:00 --wrap="export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8; .venv-sle/bin/python scripts/analyses/sle_transductive/ap_bootstrap.py")
submit -J sf-sle-report --dependency=afterok:$e1:$e2:$ap --cpus-per-task=2 --mem=8G --time=00:30:00 --wrap=".venv-sle/bin/python scripts/analyses/sle_transductive/report.py"
