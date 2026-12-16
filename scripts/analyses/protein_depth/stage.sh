#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)}"
O=$PWD/artifacts/paper_evidence/transductive_analyses/protein_depth
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME=$O/cache MPLCONFIGDIR=$O/cache/matplotlib NUMBA_CACHE_DIR=$O/cache/numba
export TMPDIR=$O/cache/tmp/${SLURM_JOB_ID}
mkdir -p "$TMPDIR" "$O/tables" "$O/bootstrap"
case $1 in
 prepare) export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8; .venv/bin/python -B "scripts/analyses/protein_depth/prepare.py" "$2" ;;
 merge) .venv/bin/python -B "scripts/analyses/protein_depth/prepare.py" merge ;;
 pair) .venv/bin/python -B "scripts/analyses/protein_depth/evaluate.py" pair ;;
 report) .venv/bin/python -B "scripts/analyses/protein_depth/aggregate.py" ;;
 *) exit 2 ;;
esac
