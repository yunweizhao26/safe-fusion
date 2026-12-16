#!/bin/bash
#SBATCH --job-name=main-tables
#SBATCH --partition=cs
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/main-tables-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python scripts/analyses/main_tables/count_units.py
.venv/bin/python scripts/analyses/main_tables/build_tables.py
