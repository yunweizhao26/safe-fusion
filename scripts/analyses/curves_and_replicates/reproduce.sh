#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
O=artifacts/paper_evidence/transductive_analyses/curves_and_replicates
part=${1:-all}
case "$part" in all|A|B|C) ;; *) echo 'Use all, A, B or C' >&2; exit 2;; esac
submit() {
  local stage=$1; shift
  local id
  id=$(sbatch --parsable -p cs -J "curves-$stage" -o "$O/logs/$stage-%A_%a.log" "$@")
  printf '%s\t%s\n' "$id" "$stage" >> "$O/reproduce_jobs.tsv"
  printf '%s' "$id"
}
if [[ $part == all || $part == A ]]; then
  for endpoint in adamson_crispri norman_crispra pancreas colon; do
    submit "a-$endpoint" -c 2 --mem=64G -t 02:00:00 "scripts/analyses/curves_and_replicates/run.sh" "scripts/analyses/curves_and_replicates/zero_controls/analyze.py" "$endpoint"
  done
fi
if [[ $part == all || $part == B ]]; then
  b=$(submit b -c 8 --mem=64G -t 02:00:00 "scripts/analyses/curves_and_replicates/run.sh" "scripts/analyses/curves_and_replicates/fill_curves/curves.py")
  submit highest --dependency="afterok:$b" -c 2 --mem=8G -t 00:10:00 "scripts/analyses/curves_and_replicates/run.sh" "scripts/analyses/curves_and_replicates/fill_curves/highest_f1.py"
fi
if [[ $part == all || $part == C ]]; then
  c0=$(submit c0 --array=0-6 -c 2 --mem=48G -t 02:00:00 "scripts/analyses/curves_and_replicates/run.sh" "scripts/analyses/curves_and_replicates/model_replicates/evaluate.py" 0)
  en=$(submit en16 --array=0-27 -c 16 --mem=96G -t 24:00:00 "scripts/analyses/curves_and_replicates/run.sh" "scripts/analyses/curves_and_replicates/model_replicates/fit.py" enimpute)
  fast=$(submit fast16 --array=0-27 -c 16 --mem=64G -t 04:00:00 "scripts/analyses/curves_and_replicates/run.sh" "scripts/analyses/curves_and_replicates/model_replicates/fit.py" fast)
  ce=$(submit ceval --dependency="afterany:$en:$fast" --array=0-27 -c 2 --mem=48G -t 02:00:00 "scripts/analyses/curves_and_replicates/run.sh" "scripts/analyses/curves_and_replicates/model_replicates/evaluate.py" 7)
  submit csum --dependency="afterany:$c0:$ce" -c 2 --mem=8G -t 00:20:00 "scripts/analyses/curves_and_replicates/run.sh" "scripts/analyses/curves_and_replicates/model_replicates/evaluate.py" summary
fi
