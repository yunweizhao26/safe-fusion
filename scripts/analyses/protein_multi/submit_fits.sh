#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)}"
O=artifacts/paper_evidence/transductive_analyses/protein_multi/blood_pairs
submit() { sbatch --parsable --output="$O/logs/%x-%j.out" --error="$O/logs/%x-%j.err" "$@" "scripts/analyses/protein_multi/job.sh"; }
mkdir -p "$O/logs"
dep=()
if [[ -n ${1:-} ]]; then dep=(--dependency=afterok:$1); fi
cpu=$(submit -J protein-multi-cpu "${dep[@]}" --export=ALL,STAGE=cpu)
magic=$(submit -J protein-multi-magic "${dep[@]}" --export=ALL,STAGE=magic)
scvi=$(sbatch --parsable -J protein-multi-scvi-flex --output="$O/logs/%x-%j.out" --error="$O/logs/%x-%j.err" "${dep[@]}" "scripts/analyses/protein_multi/gpu_job.sh")
fusion=$(submit -J protein-multi-fusion --dependency=afterok:$cpu:$magic:$scvi --export=ALL,STAGE=fusion)
selector=$(submit -J protein-multi-selector -p cs --mem=128G --dependency=afterok:$fusion --export=ALL,STAGE=selector)
printf '%s\n' "cpu=$cpu" "magic=$magic" "scvi=$scvi" "fusion=$fusion" "selector=$selector"
