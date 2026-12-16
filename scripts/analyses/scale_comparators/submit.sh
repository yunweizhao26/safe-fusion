#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
submit=scripts/analyses/scale_comparators/submit.py
sizes=(25000 50000 100000 200000)
rmethods=(enimpute scimpute screcover)
declare -A mem=([50000]=1024 [100000]=2800 [200000]=2800)
declare -A fits
for n in "${sizes[@]}"; do
  fits[$n]=""
  for stage in selector_scvi selector_magic dca scgpt; do
    fits[$n]+=":$(.venv/bin/python "$submit" "$stage" "$n")"
  done
done
k25=$(.venv/bin/python "$submit" kcluster 25000)
for method in "${rmethods[@]}"; do
  first=$(.venv/bin/python "$submit" "$method" 25000 --dependency "afterok:$k25")
  fits[25000]+=":$first"
  for n in 50000 100000 200000; do
    k=$(.venv/bin/python "$submit" kcluster "$n")
    fits[$n]+=":$(.venv/bin/python "$submit" "$method" "$n" --dependency "afterok:$k:$first" --memory "${mem[$n]}")"
  done
done
evaluations=""
for n in "${sizes[@]}"; do
  evaluations+=":$(.venv/bin/python "$submit" evaluate "$n" --dependency "afterany${fits[$n]}")"
done
.venv/bin/python "$submit" report 0 --dependency "afterany$evaluations"
