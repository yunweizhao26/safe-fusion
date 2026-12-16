#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
O=artifacts/paper_evidence/transductive_analyses/label_baselines
C=scripts/analyses/label_baselines
mkdir -p "$O/masked" "$O/screens" "$O/sex"
build=$(sbatch --parsable "$C/masked/build.sh")
scores=$(sbatch --parsable "$C/masked/refit.sh")
masked=$(sbatch --parsable --dependency="afterok:$build:$scores" "$C/masked/run.sh")
sbatch --dependency="afterok:$masked" "$C/masked/supplementary.sh"
sbatch -p cs -J label-screens -c 2 --mem=64G -t 02:00:00 -o "$O/screens/baselines_%j.log" "$C/screens/baselines.sh"
zeros=$(sbatch --parsable --array=0-1 -J label-sex-prepare --export=ALL,STAGE=prepare "$C/sex/run.sh")
ranks=$(sbatch --parsable --array=0-1 -J label-sex-rankings --export=ALL,STAGE=analyze --dependency="afterok:$zeros" "$C/sex/run.sh")
sbatch --array=0-1 -J label-sex-expected --export=ALL,STAGE=transductive --dependency="afterok:$ranks" "$C/sex/run.sh"
