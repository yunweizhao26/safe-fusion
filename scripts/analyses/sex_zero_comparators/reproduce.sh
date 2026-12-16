#!/usr/bin/env bash

set -euo pipefail
SOURCE=artifacts/paper_evidence/transductive_analyses/sex_zero_comparators
export SEX_ZERO_OUTPUT=${SEX_ZERO_OUTPUT:-${SOURCE}/evaluation_run}
if [[ -e ${SEX_ZERO_OUTPUT} ]]; then echo "Use a fresh SEX_ZERO_OUTPUT directory" >&2; exit 1; fi
mkdir -p "${SEX_ZERO_OUTPUT}"/{logs,fits,kcluster,evaluation}
common=(--parsable --output="${SEX_ZERO_OUTPUT}/logs/%x-%A_%a.log")
fits=()
for method in alra saver dca kcluster; do
  jid=$(sbatch "${common[@]}" --array=0-5 --job-name=sf-sz-${method} --export=ALL,METHOD=${method} "scripts/analyses/sex_zero_comparators/fit.sh")
  if [[ $method == kcluster ]]; then cluster=$jid; else fits+=("$jid"); fi
done
for method in scimpute enimpute; do
  jid=$(sbatch "${common[@]}" --array=0-5 --dependency=afterok:${cluster} --job-name=sf-sz-${method} --export=ALL,METHOD=${method} "scripts/analyses/sex_zero_comparators/fit.sh")
  fits+=("$jid")
done
dependency=$(IFS=:; echo "${fits[*]}")
sbatch "${common[@]}" --array=0-1 --dependency=afterany:${dependency} --job-name=sf-sz-evaluate "scripts/analyses/sex_zero_comparators/evaluate.sh"
