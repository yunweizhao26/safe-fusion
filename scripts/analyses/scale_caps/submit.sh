#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
root="$PWD/artifacts/paper_evidence/transductive_analyses/scale_caps"
submit() {
    local genes="$1" variant="$2" stage="$3" memory="$4" hours="$5" dep="$6"
    local opts=()
    [[ -z "$dep" ]] || opts+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
    sbatch --parsable -p cs --cpus-per-task=8 --mem="${memory}G" --time="${hours}:00:00" \
        --job-name="caps-${genes}-${variant}-${stage}" --output="$root/logs/%x-%j.out" --error="$root/logs/%x-%j.err" \
        "${opts[@]}" "scripts/analyses/scale_caps/run.sh" "$stage" "$genes" "$variant"
}
defaults=()
for genes in 5000 2000; do
    value=$(submit "$genes" default value 128 4 '')
    defaults+=("$(submit "$genes" default selector 96 2 "$value")")
done
for genes in 5000 2000; do
    value=$(submit "$genes" large value 160 8 "${defaults[0]}:${defaults[1]}")
    selector=$(submit "$genes" large selector 128 6 "$value")
    submit "$genes" large evaluate 128 4 "$selector"
done
