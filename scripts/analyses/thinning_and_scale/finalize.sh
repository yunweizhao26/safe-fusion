#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/python "scripts/analyses/thinning_and_scale/scale/code/report.py"
.venv/bin/python "scripts/analyses/thinning_and_scale/report.py"
