# Reproduction guide

This guide rebuilds every table and figure of the paper. Run the sections in
order, because later sections read the results of earlier ones. To find the
script behind one table or figure, see [PAPER_EXPERIMENTS.md](PAPER_EXPERIMENTS.md).

All commands run from the repository root with `.venv` active. All results are
written under `artifacts/paper_evidence/`.

## Before you start

The jobs use [Slurm](https://slurm.schedmd.com/). Set your account once:

```bash
export SBATCH_ACCOUNT=<account> SLURM_ACCOUNT=<account>
```

- The scripts name the partitions of our cluster: `cs` and `cl` for processors,
  `l40s_public` and `h200_courant` for GPUs. Replace these names with yours.
- scVI was fitted on NVIDIA L40S GPUs and scGPT on NVIDIA H200 GPUs.
- The selectors were fitted on Intel Xeon Platinum 8592+ processors. Another
  processor can change the scores slightly, so use one type for all fits.
- Random seeds are fixed. Most steps use seed 1729.
- Where a command submits several jobs and returns, wait until they finish
  before you run the next command.

## 1. Environments

```bash
uv sync --python 3.11 --extra paper
source .venv/bin/activate
mkdir -p logs
python scripts/analyses/setup_folders.py

sbatch scripts/slurm_setup_baselines.sh
sbatch scripts/sbatch_setup_r_baselines.s
sbatch scripts/sbatch_setup_python_baselines.s
sbatch scripts/sbatch_setup_pertpy_env.s
sbatch scripts/slurm_setup_scanpy_env.sh
sbatch scripts/slurm_sle_setup_env.sh
for method in dca scimpute screcover enimpute; do
  sbatch --export=ALL,METHOD=$method scripts/slurm_published_methods_setup.sh
done
```

| Environment | Used for |
|---|---|
| `.venv` | Safe Fusion, ALRA and all evaluations |
| `.conda-magic`, `.conda-scvi` | MAGIC and scVI |
| `.conda-r-baselines` | SAVER |
| `.conda-dca`, `.conda-scimpute`, `.conda-screcover`, `.conda-enimpute` | DCA, scImpute, scRecover and EnImpute |
| `.venv-baselines` | scGPT, scGCL and the protein plots |
| `.venv-pertpy` | Mixscape |
| `.venv-scanpy` | Clustering and cell type mapping |
| `.venv-sle` | Lupus analysis |
| `.conda-standard-imputers` | The six methods of Supplementary Table S1, built on first use |

## 2. Data

Download the source files listed in [DATA.md](DATA.md), then prepare them.

Colon and pancreas:

```bash
python scripts/prepare_colon_atlas.py \
  --input external_data/cellxgene/63ff2c52-cb63-44f0-bac3-d0b33373e312.h5ad \
  --output external_data/prepared/colon_epithelial.h5ad \
  --report external_data/prepared/colon_epithelial.report.json
python scripts/prepare_pancreas_atlas.py \
  --input external_data/cellxgene/f89a618b-fe4b-404e-bd39-7c574529b1f5.h5ad \
  --output external_data/prepared/pancreas_islets.h5ad \
  --report external_data/prepared/pancreas_islets.report.json
python scripts/prepare_tissue_benchmarks.py colon_epithelial
python scripts/prepare_tissue_benchmarks.py pancreas_islets
python scripts/make_pancreas_crossfit_splits.py \
  --input external_data/prepared/pancreas_islets.h5ad \
  --output-dir artifacts/paper_evidence/pancreas_crossfit --folds 3
uv run --no-project --with openpyxl==3.1.5 python scripts/download_donor_records.py
```

Pancreas folds and the Norman screen:

```bash
FOLDS=scripts/slurm_fold_specific_rerun.sh
pancreas_data=$(sbatch --parsable --array=0 --mem=32G --export=ALL,STAGE=data $FOLDS)
norman_data=$(sbatch --parsable --array=1 --mem=32G \
  --export=ALL,STAGE=data,NORMAN_SOURCE=<path to perturb_processed.h5ad> $FOLDS)
```

The other screens and the zebrafish time course:

```bash
for spec in \
  "adamson_crispri AdamsonWeissman2016_GSM2406681_10X010.h5ad" \
  "dixit_ko DixitRegev2016.h5ad" \
  "papalexi_eccite PapalexiSatija2021_eccite_RNA.h5ad"; do
  set -- $spec
  python scripts/prepare_external_perturbseq.py --dataset $1 \
    --input external_data/scperturb/$2 --output external_data/prepared/$1.h5ad
  python scripts/make_masked_benchmark.py --split-column preassigned_split \
    --input external_data/prepared/$1.h5ad --output-dir artifacts/external_perturbseq/$1
done
python scripts/prepare_zebrafish_trajectory.py \
  --input external_data/trajectory/zebrafish_embryogenesis_axial_mesoderm.h5ad \
  --output external_data/prepared/zebrafish_trajectory.h5ad
python scripts/make_masked_benchmark.py --split-column preassigned_split \
  --input external_data/prepared/zebrafish_trajectory.h5ad \
  --output-dir artifacts/external_trajectory/zebrafish
```

Papalexi RNA and surface proteins:

```bash
protein_data=$(sbatch --parsable scripts/slurm_prepare_papalexi_crossmodal.sh)
fetch=$(sbatch --parsable scripts/slurm_fetch_papalexi_multimodal.sh)
panel=$(sbatch --parsable --dependency=afterok:$fetch scripts/slurm_prepare_papalexi_protein_panel.sh)
```

## 3. Inductive models

These fits use training cells only. They supply the inductive results and the
inputs that later sections share.

### 3.1 Safe Fusion and the comparison methods

```bash
teachers=$(sbatch --parsable --dependency=afterok:$protein_data scripts/slurm_prepare_complete_downstream_teachers.sh)
scvi=$(sbatch --parsable --dependency=afterok:$protein_data scripts/slurm_scvi_teachers.sh)
stack=$(sbatch --parsable --dependency=afterok:$teachers:$scvi scripts/slurm_safe_fusion_stack.sh)
selectors=$(sbatch --parsable --dependency=afterok:$stack scripts/slurm_complete_downstream_selectors.sh)
matched=$(sbatch --parsable --dependency=afterok:$teachers scripts/slurm_apply_fill_fraction.sh)
protein_selector=$(sbatch --parsable --dependency=afterok:$stack scripts/slurm_papalexi_crossmodal_mlp.sh)
protein_scvi=$(sbatch --parsable --dependency=afterok:$protein_data scripts/slurm_papalexi_crossmodal_scvi.sh)

alra_colon=$(sbatch --parsable scripts/slurm_alra_colon.sh)
alra_pancreas=$(sbatch --parsable scripts/slurm_alra_pancreas_crossfit.sh)
saver=$(sbatch --parsable scripts/sbatch_run_saver_pc.s)
saver_scale=$(sbatch --parsable --dependency=afterok:$saver scripts/slurm_rescale_saver_imputations.sh)
magic=$(sbatch --parsable scripts/slurm_magic_baselines.sh)
scvi_output=$(sbatch --parsable scripts/slurm_scvi_baselines.sh)
scgpt=$(sbatch --parsable scripts/slurm_scgpt_gene_baselines.sh)
scgcl=$(sbatch --parsable scripts/sbatch_scgcl_baselines.s)
baselines=$alra_colon:$alra_pancreas:$saver_scale:$magic:$scvi_output:$scgpt:$scgcl

stacked=$(sbatch --parsable --dependency=afterok:$teachers:$scvi:$baselines scripts/slurm_stacked_selector_baselines.sh)
curves=$(sbatch --parsable --dependency=afterok:$selectors:$stacked:$baselines scripts/slurm_matched_baseline_curves.sh)
```

### 3.2 Pancreas folds and the Norman screen

```bash
fold_job() { sbatch --parsable --export=ALL,STAGE=$1 "${@:2}" $FOLDS; }
data=afterok:$norman_data:$pancreas_data
fold_teachers=$(fold_job teachers --array=0-15 --mem=32G --dependency=$data)
fold_scvi=$(fold_job scvi_teacher --array=0-3 --mem=32G --gres=gpu:l40s:1 --dependency=$data)
fold_stack=$(fold_job stack --array=0-3 --dependency=afterok:$fold_teachers:$fold_scvi)
fold_selector=$(fold_job selector --array=0-3 --mem=32G --dependency=afterok:$fold_stack)
fold_baselines=$(fold_job alra --array=0-3 --dependency=$data)
fold_baselines+=:$(fold_job saver --array=0-2 --time=03:00:00 --dependency=$data)
fold_baselines+=:$(fold_job saver --array=3 --mem=120G --time=06:00:00 --dependency=$data)
fold_baselines+=:$(fold_job magic --array=0-3 --mem=96G --dependency=$data)
fold_baselines+=:$(fold_job scvi --array=0-3 --mem=64G --gres=gpu:l40s:1 --dependency=$data)
fold_baselines+=:$(fold_job scgpt --array=0-3 --mem=64G --gres=gpu:h200:1 --dependency=$data)
fold_stacked=$(fold_job stacked --array=0-3 --dependency=afterok:$fold_selector:$fold_baselines)
fold_evaluate=$(fold_job evaluate --array=0 --mem=64G --dependency=afterok:$fold_stacked:$curves)
```

### 3.3 Transductive fits for the same data

```bash
fusion_job() { sbatch --parsable --export=ALL,STAGE=$1 "${@:2}" scripts/slurm_fusion_value.sh; }
fusion_teachers=$(fusion_job teachers --array=0-24 --dependency=afterok:$fold_evaluate)
fusion_stack=$(fusion_job stack --array=0-4 --dependency=afterok:$fusion_teachers)
fusion_selectors=$(fusion_job selectors --array=0-89 --dependency=afterok:$fold_evaluate)
fusion_main=$(fusion_job selectors,FAMILIES=transductive --array=0-4 --dependency=afterok:$fusion_stack)
fusion_probability=$(fusion_job probability --array=0-9 --dependency=afterok:$fold_evaluate)
fusion_job evaluate --dependency=afterok:$fusion_selectors:$fusion_main:$fusion_probability
```

### 3.4 Repeated masks

```bash
repeat_job() { sbatch --parsable --export=ALL,STAGE=$1 "${@:2}" scripts/slurm_seed_replicates.sh; }
mask=$(repeat_job mask --array=0-7)
repeat_teachers=$(repeat_job teachers --array=0-63 --dependency=afterok:$mask)
repeat_scvi=$(repeat_job scvi_teacher --array=0-15 --gres=gpu:l40s:1 --dependency=afterok:$mask)
repeat_stack=$(repeat_job stack --array=0-15 --dependency=afterok:$repeat_teachers:$repeat_scvi)
repeat_linear=$(repeat_job stack,VALUE_MODEL=linear --array=0-15 --dependency=afterok:$repeat_stack)
repeat_selector=$(repeat_job selector --array=0-15 --dependency=afterok:$repeat_stack)
repeat_job magic --array=0-7 --dependency=afterok:$mask
repeat_job scvi --array=0-7 --gres=gpu:l40s:1 --dependency=afterok:$mask

norman_job() { sbatch --parsable --export=ALL,STAGE=$1 "${@:2}" scripts/slurm_norman_screen_replicates.sh; }
norman_mask=$(norman_job mask --array=0-3 --mem=16G --dependency=afterok:$norman_data)
norman_teachers=$(norman_job teachers --array=0-15 --mem=32G --dependency=afterok:$norman_mask)
norman_scvi=$(norman_job scvi_teacher --array=0-3 --mem=32G --gres=gpu:l40s:1 --dependency=afterok:$norman_mask)
norman_stack=$(norman_job stack --array=0-3 --mem=48G --dependency=afterok:$norman_teachers:$norman_scvi)
norman_linear=$(norman_job stack,VALUE_MODEL=linear --array=0-3 --mem=48G --dependency=afterok:$norman_stack)
norman_selector=$(norman_job selector --array=0-3 --mem=32G --dependency=afterok:$norman_stack)
norman_outputs=$(norman_job magic --array=0-3 --mem=96G --dependency=afterok:$norman_mask)
norman_outputs+=:$(norman_job scvi --array=0-3 --mem=64G --gres=gpu:l40s:1 --dependency=afterok:$norman_mask)
norman_job summary --array=0 --mem=32G --dependency=afterok:$norman_selector:$norman_outputs:$fold_evaluate
```

After these jobs finish:

```bash
python scripts/summarize_seed_replicates.py --datasets Pancreas Colon
```

### 3.5 Thinned counts

```bash
bash scripts/slurm_thinning_benchmark.sh submit
bash scripts/slurm_thinning_transfer.sh submit
bash scripts/slurm_count_stratified_recall.sh submit
```

After these jobs finish:

```bash
thinning_linear=$(sbatch --parsable --array=0-4 --export=ALL,VALUE_MODEL=linear scripts/slurm_thinning_benchmark.sh stack)
linear=$(sbatch --parsable --array=0-3 --export=ALL,VALUE_MODEL=linear scripts/slurm_safe_fusion_stack.sh)
VALUE=scripts/slurm_norman_screen_value.sh
norman_value=$(sbatch --parsable --array=0 --export=ALL,STAGE=linear $VALUE)
sbatch --array=0 --mem=64G --dependency=afterok:$thinning_linear:$linear:$norman_value \
  --export=ALL,STAGE=evaluate $VALUE
```

### 3.6 Filled recorded zeros

```bash
prepare=$(sbatch --parsable scripts/slurm_deployment_prepare.sh)
deploy_scvi=$(sbatch --parsable --dependency=afterok:$prepare scripts/slurm_deployment_scvi.sh)
deploy_fill=$(sbatch --parsable --dependency=afterok:$deploy_scvi scripts/slurm_deployment_fill.sh)
sbatch --dependency=afterok:$deploy_fill scripts/slurm_deployment_evaluate.sh
sbatch --array=0-3 --dependency=afterok:$stack scripts/slurm_detection_rule.sh
sbatch --array=4-7 --dependency=afterok:$deploy_fill scripts/slurm_detection_rule.sh

downstream=$(sbatch --parsable --dependency=afterok:$selectors:$matched scripts/slurm_evaluate_complete_downstream.sh)
sbatch --dependency=afterok:$downstream scripts/slurm_finalize_complete_downstream.sh
sbatch --dependency=afterok:$selectors:$matched scripts/slurm_decompose_fills.sh

norman_fill() { sbatch --parsable --export=ALL,STAGE=$1 "${@:2}" scripts/slurm_norman_screen_downstream.sh; }
n_matched=$(norman_fill matched --mem=32G --dependency=afterok:$fold_selector)
norman_fill masked_grn --time=04:00:00 --dependency=afterok:$n_matched
norman_fill detection_masked --mem=24G --dependency=afterok:$fold_stack
n_prepare=$(norman_fill deploy_prepare --dependency=afterok:$norman_data)
n_scvi=$(norman_fill deploy_scvi --mem=32G --gres=gpu:l40s:1 --dependency=afterok:$n_prepare)
n_fill=$(norman_fill deploy_fill --dependency=afterok:$n_scvi)
norman_fill deploy_eval --time=04:00:00 --dependency=afterok:$n_fill
norman_fill detection_deploy --mem=24G --dependency=afterok:$n_fill

disease_fill=$(sbatch --parsable --dependency=afterok:$deploy_fill:$stack scripts/slurm_disease_control_fill.sh)
DISEASE=scripts/slurm_disease_control_analysis.sh
sbatch --array=0-1 --dependency=afterok:$disease_fill $DISEASE
sbatch --array=2-5 --cpus-per-task=4 --mem=32G --time=01:00:00 \
  --dependency=afterok:$disease_fill:$curves:$baselines $DISEASE
```

After these jobs finish:

```bash
bash scripts/slurm_inserted_value.sh submit
```

### 3.7 Perturbation labels

```bash
label_job() { sbatch --parsable --export=ALL,STAGE=$1 "${@:2}" scripts/slurm_condition_aware_screens.sh; }
label_knn=$(label_job knn --array=0-5 --dependency=afterok:$prepare)
label_scvi=$(label_job scvi --array=0-5 --gres=gpu:l40s:1 --dependency=afterok:$prepare)
label_select=$(label_job select --array=0-5 --dependency=afterok:$teachers:$label_knn:$label_scvi)
label_matched=$(label_job matched --array=1,3,5 --dependency=afterok:$deploy_scvi:$label_knn:$label_scvi)

screen_job() { sbatch --parsable --export=ALL,STAGE=$1 "${@:2}" scripts/slurm_knockdown_norman_screen.sh; }
s_knn=$(screen_job masked_knn --dependency=afterok:$fold_stack)
s_scvi=$(screen_job masked_scvi --gres=gpu:l40s:1 --dependency=afterok:$fold_stack)
s_select=$(screen_job masked_select --dependency=afterok:$s_knn:$s_scvi)
s_prepare=$(screen_job deploy_prepare --dependency=afterok:$norman_data)
s_deploy_scvi=$(screen_job deploy_scvi --gres=gpu:l40s:1 --dependency=afterok:$s_prepare)
s_fill=$(screen_job deploy_fill --dependency=afterok:$s_deploy_scvi)

outputs=""
for method in alra magic saver scvi; do
  gpu=(); [[ $method == scvi ]] && gpu=(--gres=gpu:l40s:1)
  outputs+=:$(sbatch --parsable "${gpu[@]}" --dependency=afterok:$s_prepare:$prepare \
    --export=ALL,METHOD=$method scripts/slurm_knockdown_standard_imputers.sh)
done
scores=$(sbatch --parsable --dependency=afterok:$deploy_fill:$label_select scripts/slurm_knockdown_selector_scores.sh)

null_job() { sbatch --parsable --export=ALL,STAGE=$1 "${@:2}" scripts/slurm_knockdown_pseudolabel_null.sh; }
null_prepare=$(null_job prepare --dependency=afterok:$deploy_fill:$label_select)
null_knn=$(null_job knn --dependency=afterok:$null_prepare)
null_scvi=$(null_job scvi --gres=gpu:l40s:1 --dependency=afterok:$null_prepare)
null_select=$(null_job select --dependency=afterok:$null_knn:$null_scvi)
null_job evaluate --array=0 --dependency=afterok:$null_select

mixscape=$(sbatch --parsable --dependency=afterok:$fetch scripts/slurm_papalexi_mixscape.sh)
sbatch --dependency=afterok:$s_select:$s_fill$outputs:$scores:$mixscape:$label_matched \
  scripts/slurm_evaluate_knockdown_zero_analyses.sh
sbatch --dependency=afterok:$panel:$protein_scvi:$protein_selector \
  scripts/slurm_evaluate_protein_within_state.sh
```

### 3.8 Fill rates, data summary and runtime

```bash
standard=$(sbatch --parsable scripts/slurm_standard_imputers.sh)
sbatch --dependency=afterok:$standard scripts/slurm_evaluate_fill_decisions.sh
sbatch --dependency=afterok:$protein_data scripts/slurm_summarize_benchmark_data.sh
SUPPLEMENT=scripts/slurm_norman_screen_supplement.sh
sbatch --dependency=afterok:$norman_data --export=ALL,STAGE=benchmark_data $SUPPLEMENT
scgcl_norman=$(sbatch --parsable --cpus-per-task=16 --mem=96G --dependency=afterok:$norman_data \
  --export=ALL,STAGE=scgcl $SUPPLEMENT)
sbatch --dependency=afterok:$scgcl_norman:$fold_evaluate --export=ALL,STAGE=scgcl_compare $SUPPLEMENT
```

`scripts/summarize_runtime.py` reads the job numbers in
`scripts/runtime_jobs.tsv` and asks Slurm for their run times. Replace the job
numbers with your own to measure your runs.

## 4. Colon folds and published methods

```bash
bash scripts/slurm_colon_crossfit.sh submit
```

After these jobs finish:

```bash
bash scripts/slurm_colon_crossfit_thinning.sh submit
bash scripts/slurm_pancreas_fold_thinning.sh submit

FIT=scripts/slurm_published_methods.sh
sbatch --wait --array=0-15 --export=ALL,STAGE=kcluster $FIT
for method in dca dca_zinb scimpute screcover enimpute; do
  sbatch --wait --array=0-15 --export=ALL,STAGE=fit,METHOD=$method $FIT
done
sbatch --wait --array=0-15 -p l40s_public --gres=gpu:l40s:1 --export=ALL,STAGE=scvi_zinb $FIT

EVALUATE=scripts/slurm_published_methods_evaluate.sh
sbatch --wait --export=ALL,STAGE=units $EVALUATE
sbatch --wait --array=0-47 --export=ALL,STAGE=stacked $EVALUATE
sbatch --wait --array=0-5 --export=ALL,STAGE=fills $EVALUATE
for stage in masked masked_cf known_zeros; do
  sbatch --wait --array=0 --export=ALL,STAGE=$stage $EVALUATE
done

units=()
for fold in 0 1 2; do
  d=artifacts/paper_evidence/inductive_analyses/colon_crossfit/fold_$fold
  units+=(--unit colon_$fold $d/corrupted.h5ad $d/coordinates.parquet $d/splits.parquet)
done
python scripts/summarize_benchmark_data.py "${units[@]}" \
  --output artifacts/paper_evidence/inductive_analyses/colon_crossfit/benchmark_data.csv
```

## 5. Model settings and training targets

Changes to one setting at a time:

```bash
SETTINGS=scripts/slurm_inductive_ablation.sh
setting() { sbatch --wait -p ${3:-cs} ${4:-} --array=$2 --export=ALL,STAGE=$1 $SETTINGS; }
gpu="l40s_public --gres=gpu:l40s:1"
setting mask_input 0-15
setting mask_teachers 0-63
setting mask_scvi 0-15 $gpu
setting mask_stack 0-15
setting mask_selector 0-15
setting nocf_teachers 0-23
setting nocf_scvi 0-7 $gpu
setting nocf_stack 0-7
setting nocf_selector 0-7
setting selector_size 0-23
setting value_boosting 0-47
sbatch --wait -p cs --array=0 --cpus-per-task=4 --mem=64G --time=01:00:00 --export=ALL,STAGE=evaluate $SETTINGS
```

Other values to insert at the selected zeros:

```bash
VALUE_TEST=scripts/slurm_inductive_value.sh
sbatch --wait --array=0-15 --export=ALL,STAGE=inner $VALUE_TEST
sbatch --wait --export=ALL,STAGE=select $VALUE_TEST
sbatch --wait --array=0-19 --export=ALL,STAGE=fit $VALUE_TEST
sbatch --wait --export=ALL,STAGE=evaluate $VALUE_TEST
```

Molecule masking as the training target:

```bash
TARGET=scripts/slurm_training_target.sh
sbatch --wait --array=0-39 -c 2 --mem=24G --time=00:30:00 $TARGET inner_inputs
sbatch --wait --array=0-159 --mem=32G $TARGET inner_cpu
sbatch --wait --array=0-39 -p l40s_public --gres=gpu:l40s:1 --mem=32G $TARGET inner_gpu
sbatch --wait --array=0-79 -p cs $TARGET inner_selector
sbatch --wait -c 2 --mem=8G --time=00:20:00 $TARGET inner_evaluate
TEST=scripts/slurm_training_target_test.sh
sbatch --wait --array=0-27 -c 2 --mem=24G --time=00:30:00 $TEST inputs
sbatch --wait --array=0-111 --mem=32G $TEST cpu
sbatch --wait --array=0-27 -p l40s_public --gres=gpu:l40s:1 --mem=32G $TEST gpu
sbatch --wait --array=0-27 -p cs $TEST selector
sbatch --wait --array=0-7 -p cs $TEST masking_selector
sbatch --wait --array=0-23 --mem=32G $TEST trans_cpu
sbatch --wait --array=0-7 --mem=32G $TEST trans_magic
sbatch --wait --array=0-7 -p l40s_public --gres=gpu:l40s:1 --mem=32G $TEST trans_scvi
sbatch --wait --array=0-7 -p cs $TEST trans_selector
sbatch --wait -c 8 --mem=64G --time=03:00:00 $TEST evaluate
```

## 6. Masked recovery in the main mode

```bash
RUN=scripts/analyses/transductive_main
python $RUN/submit.py replicate
python $RUN/submit.py recorded
bash scripts/slurm_thinning_transductive.sh submit
```

After these jobs finish:

```bash
sbatch --wait --array=0-48 $RUN/run.sh fit_ablations.py
sbatch --wait --array=0-13 $RUN/run.sh attribution_exact.py
sbatch --wait --array=0-2 $RUN/run.sh masked.py 0
for step in feature_eval.py replicate_eval.py thinning.py "value.py masked" "value.py thinning" recorded_eval.py; do
  sbatch --wait $RUN/run.sh $step
done
python scripts/build_transductive_fillrate_summary.py \
  --output-dir artifacts/paper_evidence/transductive_analyses/transductive_main
python scripts/write_unit_lists.py
bash scripts/analyses/transductive_comparators/submit.sh
```

## 7. Zeros with a known reason

```bash
bash scripts/analyses/transductive_references/reproduce.sh
bash scripts/analyses/sex_zero_comparators/reproduce.sh
bash scripts/analyses/label_baselines/reproduce.sh
bash scripts/analyses/known_zeros_additional/submit.sh
```

Run each line after the jobs of the line before it finish. Then run the curves,
the repeated fits of the published methods and the donor sex comparison:

```bash
python scripts/analyses/curves_and_replicates/model_replicates/setup.py
bash scripts/analyses/curves_and_replicates/reproduce.sh
python scripts/donor_sex_comparison.py
```

Dropout probability as the training target:

```bash
DROPOUT=scripts/analyses/dropout_posterior
python $DROPOUT/build_manifest.py
sbatch --wait -p cs --array=0-13,15-53%8 $DROPOUT/run.sh
for dataset in Pancreas Colon CRISPRa; do sbatch --wait $DROPOUT/evaluate.sh masked $dataset; done
for dataset in 'Colon 050' 'Colon 025' 'Pancreas 050'; do sbatch --wait $DROPOUT/evaluate.sh thinning "$dataset"; done
sbatch --wait $DROPOUT/evaluate.sh known adamson_crispri
for tissue in Pancreas Colon; do sbatch --wait -c 2 --mem=16G $DROPOUT/evaluate.sh sex $tissue; done
sbatch --wait -c 2 --mem=16G $DROPOUT/evaluate.sh protein
```

## 8. RNA and surface protein

The 3,400-cell Papalexi analysis can start from the saved inputs in
[data/](../data/README.md), without any model fitting:

```bash
git lfs pull
tar -xzf data/papalexi_protein_inputs.tar.gz
PROTEIN=scripts/analyses/transductive_references/protein_papalexi.sh
sbatch --wait --mem=48G --time=06:00:00 --export=ALL,STAGE=evaluate $PROTEIN
sbatch --wait --export=ALL,STAGE=plot $PROTEIN
```

All 20,156 Papalexi cells:

```bash
bash scripts/analyses/protein_full/submit.sh
```

The 41 RNA and protein pairs in blood:

```bash
sbatch --wait scripts/slurm_sle_fetch_citeseq.sh
SOURCES=artifacts/paper_evidence/transductive_analyses/protein_multi/sources
mkdir -p $SOURCES
curl -fL 'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8238499/supplementaryFiles' -o $SOURCES/supplementary.zip
unzip -p $SOURCES/supplementary.zip mmc1.xlsx > $SOURCES/hao_antibodies.xlsx
curl -fL 'https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt' \
  -o $SOURCES/hgnc_complete_set.txt
uv pip install openpyxl
python scripts/analyses/protein_multi/setup.py \
  --antibodies $SOURCES/hao_antibodies.xlsx --hgnc $SOURCES/hgnc_complete_set.txt
for stage in data select; do
  sbatch --wait -p cs --export=ALL,STAGE=$stage scripts/analyses/protein_multi/job.sh
done
bash scripts/analyses/protein_multi/reproduce.sh
```

After the jobs of both analyses finish:

```bash
TRANSDUCTIVE=artifacts/paper_evidence/transductive_analyses
python scripts/analyses/protein_full/evaluate.py \
  --prepared external_data/prepared/papalexi_eccite_crossmodal.h5ad \
  --benchmark-root $TRANSDUCTIVE/transductive_references/protein_papalexi \
  --output-dir $TRANSDUCTIVE/protein_full/small_panel/evaluation
sbatch --wait -p cs scripts/analyses/protein_association_rows/run.sh
bash scripts/analyses/protein_depth/reproduce.sh
```

## 9. Downstream analyses

```bash
bash scripts/slurm_count_downstream.sh submit
```

After these jobs finish:

```bash
bash scripts/slurm_count_downstream_thinning.sh submit
bash scripts/slurm_count_downstream_null.sh submit
sbatch --wait -p cs --mem=64G --time=03:00:00 scripts/slurm_count_downstream_null.sh correlation recorded
sbatch --wait scripts/slurm_count_downstream_masked_metrics.sh
bash scripts/analyses/transductive_downstream/reproduce_all.sh
```

Error against deeper data at 19 fill fractions. Run each line after the jobs of
the line before it finish:

```bash
bash scripts/analyses/thinning_and_scale/thinning/submit.sh
bash scripts/analyses/fill_grid/submit.sh
bash scripts/analyses/fill_grid_dense/submit.sh
python scripts/analyses/published_downstream/prepare.py
python scripts/analyses/published_downstream/submit.py
python scripts/compare_selective_and_full_filling.py
```

## 10. Inserted values and the rule for the fill fraction

```bash
VALUES=scripts/analyses/value_tables/run.sh
sbatch --wait -p cs --array=0-16%6 $VALUES linear
sbatch --wait -p cs --array=0-16%5 $VALUES rule
for part in masked recorded thinning summary; do sbatch --wait -p cs $VALUES $part; done
sbatch --wait -p cs scripts/analyses/thinning_and_scale/job.sh \
  .venv/bin/python scripts/analyses/thinning_and_scale/calibration/analyze.py
```

## 11. Scaling to 200,000 cells

Each `submit` command waits for the steps named in `AFTER`:

```bash
scale() { bash scripts/slurm_scale.sh submit $1; }
sbatch --wait --array=0 --time=04:00:00 --mem=64G --export=ALL,STAGE=prepare scripts/slurm_scale.sh
scale mask
for step in teachers scvi_teacher magic scvi alra saver; do AFTER=mask scale $step; done
AFTER="teachers scvi_teacher" scale stack
AFTER=stack scale selector
AFTER=scvi scale scvi_probability
AFTER="magic scvi" scale transductive_teachers
AFTER=transductive_teachers scale transductive_stack
AFTER=transductive_stack scale transductive_selector
AFTER="teachers scvi_teacher" scale without_magic_stack
AFTER=without_magic_stack scale without_magic_selector
```

After these jobs finish:

```bash
sbatch --wait --array=0-11 --mem=160G --time=24:00:00 --export=ALL,STAGE=stack_replicate scripts/slurm_scale.sh
sbatch --wait --array=0 --mem=96G --time=08:00:00 --export=ALL,STAGE=evaluate scripts/slurm_scale.sh
sbatch --wait --array=0 --mem=16G --time=01:00:00 --export=ALL,STAGE=report scripts/slurm_scale.sh
bash scripts/analyses/thinning_and_scale/scale/code/submit.sh
```

After these jobs finish:

```bash
bash scripts/analyses/thinning_and_scale/finalize.sh
bash scripts/analyses/scale_caps/submit.sh
bash scripts/analyses/scale_comparators/submit.sh
```

## 12. Lupus regulatory T cells

```bash
sbatch --wait scripts/slurm_sle_fetch.sh
LUPUS=scripts/slurm_sle_pipeline.sh
lupus() { sbatch --wait --export=ALL,STAGE=$1 --array=$2 "${@:3}" $LUPUS; }
gpu="-p l40s_public --gres=gpu:l40s:1"
lupus prepare 0-2 --mem=96G
lupus build 0-8
lupus teachers 0-47 --mem=48G --time=06:00:00
lupus scvi_teacher 0-11 $gpu --mem=48G --time=10:00:00
lupus magic 0-11
lupus scvi 0-11 $gpu --mem=48G
lupus stack 0-11 --mem=48G --time=03:00:00
lupus selector 0-11 -p cs --mem=128G --time=10:00:00
lupus fills 0-11
lupus evaluate 0-6 --mem=128G --time=08:00:00
bash scripts/analyses/sle_transductive/reproduce.sh
bash scripts/analyses/sle_donor_labels/reproduce.sh
```

After these jobs finish, compare the fills with the recorded donor sex:

```bash
SEX=scripts/analyses/lupus_recorded_sex/run.sh
sbatch --wait -p cs -c 2 --mem=128G -t 08:00:00 --array=0-4 $SEX configurations
sbatch --wait -p cs -c 2 --mem=128G -t 08:00:00 --array=0-2 $SEX folds
sbatch --wait -p cs -c 2 --mem=128G -t 08:00:00 --array=0-2 $SEX masked
sbatch --wait -p cs -c 2 --mem=128G -t 08:00:00 $SEX summary
```

## 13. All 31 sets of teachers

A teacher is one of the five methods that propose a count. Each set has a
number from 1 to 31. The number 31 is the full set.

```bash
python scripts/teacher_subsets_jobs.py outer
python scripts/teacher_subsets_jobs.py inner
python scripts/teacher_subsets_jobs.py runtime
python scripts/teacher_subsets_jobs.py comparators
```

After these jobs finish, choose the smallest set that keeps the accuracy:

```bash
python scripts/teacher_subsets_jobs.py resources
for phase in inner outer; do
  sbatch --wait --array=0-9 scripts/slurm_teacher_subsets_evaluate.sh $phase
done
python scripts/teacher_subsets_select.py
for dataset in Pancreas Colon CRISPRa; do
  python scripts/teacher_subsets_comparators.py --dataset $dataset
done
```

Test the chosen set on the blood and lupus data:

```bash
SUBSETS=artifacts/paper_evidence/additional_analyses/teacher_subsets
python scripts/teacher_subsets_external.py --prepare
python scripts/teacher_subsets_jobs.py external
units=$(python -c "import json; print(*[u['key'] for u in json.load(open('$SUBSETS/external/units_manifest.json'))])")
for unit in $units; do
  fits=""
  for mask in 27 31; do
    fits+=:$(sbatch --parsable -p cs -c 8 --mem=192G -t 12:00:00 \
      --wrap ".venv/bin/python scripts/teacher_subsets_external.py --unit $unit --subset-mask $mask")
  done
  sbatch -p cs -c 8 --mem=96G -t 04:00:00 --dependency=afterok$fits \
    --wrap ".venv/bin/python scripts/teacher_subsets_evaluate.py --manifest $SUBSETS/external/units_manifest.json \
    --selector-root $SUBSETS/external/selectors --unit $unit --masks 27 31 --output $SUBSETS/evaluation/external_$unit.csv"
done
```

After these jobs finish:

```bash
python scripts/teacher_subsets_protein.py --case papalexi_small
for i in $(seq -f %03g 0 40); do python scripts/teacher_subsets_protein.py --case hao_$i; done
python scripts/teacher_subsets_protein.py --blood-summary
python scripts/teacher_subsets_jobs.py resources
```

## 14. Feature importance and equal use of labels

```bash
sbatch --wait --array=0-13 scripts/slurm_feature_importance_permute.sh
sbatch --wait --array=0-53 scripts/slurm_feature_importance_analyze.sh
python scripts/feature_importance_tables.py

sbatch --wait --array=0-31 scripts/slurm_label_comparison_run.sh
sbatch --wait --array=0-5 scripts/slurm_label_comparison_evaluate.sh
sbatch --wait scripts/slurm_label_comparison_screens.sh
python scripts/label_comparison_tables.py
python scripts/label_comparison_matched_cells.py
```

## 15. Preprocessing

```bash
python scripts/preprocessing_submit.py
```

After these jobs finish:

```bash
python scripts/preprocessing_tables.py
```

## 16. Main tables and figures

```bash
sbatch --wait -p cs scripts/analyses/main_tables/run.sh
sbatch --wait -p cs scripts/analyses/protein_main_table/run.sh
python scripts/analyses/published_protein/summarize.py
python scripts/analyses/published_downstream/build_gap_table.py
python scripts/table_hao_protein_pairs.py

python scripts/plot_method_schematic.py
python scripts/plot_overview_f1.py
python scripts/plot_inserted_value.py
python scripts/plot_fill_grid_main.py
python scripts/teacher_subsets_plot.py
python scripts/feature_importance_tables.py
```

The figures are written to `artifacts/paper_evidence/figures/`.
