#!/usr/bin/env bash
#SBATCH --job-name=sf-setup-scanpy
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=logs/slurm-setup-scanpy-%j.out
#SBATCH --error=logs/slurm-setup-scanpy-%j.err

set -euo pipefail
SAFE_FUSION_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$SAFE_FUSION_ROOT"
UV="${UV:-uv}"
"${UV}" venv --python 3.12 .venv-scanpy
"${UV}" pip install --python .venv-scanpy/bin/python numpy==1.26.4 scipy==1.15.2 pandas==2.2.3 anndata==0.11.4 \
  scikit-learn==1.7.2 pyarrow==19.0.1 h5py==3.12.1 scanpy==1.11.5 leidenalg==0.12.0 igraph==1.0.0
