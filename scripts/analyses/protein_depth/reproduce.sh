#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)}"
O=$PWD/artifacts/paper_evidence/transductive_analyses/protein_depth
mkdir -p "$O/logs" "$O/inputs"
submit() {
 sbatch --parsable -p cs "$@"
}
preps=()
for kind in hao papalexi_small papalexi_full; do
 j=$(submit -J protein-depth-prepare -c 8 --mem=96G -t 02:00:00 -o "$O/logs/reproduce-$kind-%j.out" -e "$O/logs/reproduce-$kind-%j.err" "scripts/analyses/protein_depth/stage.sh" prepare "$kind")
 preps+=("$j")
done
dep=$(IFS=:; echo "${preps[*]}")
jmerge=$(submit -J protein-depth-merge -c 1 --mem=4G -t 00:10:00 --dependency=afterok:$dep -o "$O/logs/reproduce-merge-%j.out" -e "$O/logs/reproduce-merge-%j.err" "scripts/analyses/protein_depth/stage.sh" merge)
jpairs=$(submit -J protein-depth-pairs -c 1 --mem=8G -t 02:00:00 --array=0-42%12 --dependency=afterok:$jmerge -o "$O/logs/reproduce-pair-%A_%a.out" -e "$O/logs/reproduce-pair-%A_%a.err" "scripts/analyses/protein_depth/stage.sh" pair)
jreport=$(submit -J protein-depth-report -c 1 --mem=8G -t 00:30:00 --dependency=afterok:$jpairs -o "$O/logs/reproduce-report-%j.out" -e "$O/logs/reproduce-report-%j.err" "scripts/analyses/protein_depth/stage.sh" report)
