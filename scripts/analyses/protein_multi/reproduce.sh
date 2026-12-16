#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)}"
selector=$(bash "scripts/analyses/protein_multi/submit_fits.sh" | sed -n 's/^selector=//p')
bash "scripts/analyses/protein_multi/submit_evaluation.sh" "$selector"
