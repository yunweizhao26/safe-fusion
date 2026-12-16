#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
exec .venv/bin/python -u scripts/analyses/thinning_and_scale/thinning/run.py fit "${SLURM_ARRAY_TASK_ID}"
