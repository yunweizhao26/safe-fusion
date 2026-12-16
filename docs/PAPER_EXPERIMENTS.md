# Tables and figures

This page links each table and figure of the paper to its script and its output.
The section column refers to the [reproduction guide](REPRODUCTION.md).

Script paths start from `scripts/`. Output paths start from
`artifacts/paper_evidence/`. Three folders are shortened:

- `inductive/` stands for `inductive_analyses/`.
- `main/` stands for `transductive_analyses/`.
- `added/` stands for `additional_analyses/`.

## Main text

| Item | Content | Section | Script | Output |
|---|---|---|---|---|
| Figure 1 | Method overview | 16 | `plot_method_schematic.py` | `figures/safe_fusion_method.pdf` |
| Figure 2 | Masked F1 by fill fraction | 16 | `plot_overview_f1.py` | `figures/overview_f1_fillrate.pdf` |
| Figure 3 | Accuracy of the filled values | 16 | `plot_inserted_value.py` | `figures/inserted_value_main.pdf` |
| Figure 4 | Downstream error by fill fraction | 16 | `plot_fill_grid_main.py` | `figures/fill_grid_main.pdf` |
| Figure 5 | Accuracy and cost of sets of teachers | 16 | `teacher_subsets_plot.py` | `figures/accuracy_vs_cost.pdf` |
| Table 1 | Masked F1 | 16 | `analyses/main_tables/run.sh` | `main/main_tables/estimates.csv` |
| Table 2 | Zeros of perturbed and sex-linked genes | 7, 16 | `analyses/main_tables/run.sh`, `analyses/known_zeros_additional/submit.sh` | `main/main_tables/estimates.csv`, `main/known_zeros_additional/evaluation/estimates.csv`, `added/donor_control/study/` |
| Table 3 | CD274 zeros and surface PD-L1 | 16 | `analyses/published_protein/summarize.py` | `main/published_protein/protein_main_rows.csv` |
| Table 4 | Accuracy differences and cost | 13 | `teacher_subsets_comparators.py`, `teacher_subsets_jobs.py` | `added/teacher_subsets/` |

## Supplement

| Item | Content | Section | Script | Output |
|---|---|---|---|---|
| Table S1 | Fill rates of six imputation methods | 3.8 | `slurm_evaluate_fill_decisions.sh` | `fill_decisions/fill_rate_table.csv` |
| Table S2 | Benchmark data | 3.8, 4 | `summarize_benchmark_data.py` | `benchmark_data/`, `inductive/colon_crossfit/benchmark_data.csv` |
| Tables S3–S5 | Methods and settings | | | |
| Table S6 | Preprocessing | 15 | `preprocessing_tables.py` | `added/preprocessing/` |
| Table S7 | Masked F1, paired differences | 6 | `analyses/transductive_main/masked.py` | `main/transductive_main/masked/`, `main/transductive_comparators/paired_differences.csv` |
| Table S8 | Repeated masks and fits | 6, 7 | `analyses/transductive_main/replicate_eval.py`, `analyses/curves_and_replicates/reproduce.sh` | `main/curves_and_replicates/model_replicates/` |
| Table S9 | All other rankings | 6 | `analyses/transductive_main/masked.py`, `analyses/transductive_comparators/submit.sh` | `main/transductive_comparators/` |
| Tables S10, S11 | Teachers, classifiers and features | 6 | `analyses/transductive_main/fit_ablations.py`, `analyses/transductive_main/feature_eval.py` | `main/transductive_main/` |
| Table S12 | Settings of the inductive mode | 5 | `slurm_inductive_ablation.sh` | `inductive/inductive_ablations/` |
| Table S13 | Other training targets | 5, 7 | `slurm_training_target_test.sh`, `analyses/dropout_posterior/evaluate.sh` | `inductive/training_targets/`, `main/dropout_posterior/evaluation/` |
| Table S14, importance figure | Feature importance | 14 | `feature_importance_tables.py` | `added/feature_importance/` |
| Table S15 | Thinned counts | 6 | `analyses/transductive_main/thinning.py` | `main/transductive_main/thinning_evaluation/` |
| Table S16 | Recall by count | 3.5 | `slurm_count_stratified_recall.sh` | `benchmark_builds/thinning_transfer/count_stratified_recall/` |
| Tables S17–S20 | Filled values | 10 | `analyses/value_tables/run.sh` | `main/value_tables/results/` |
| Section on filled values | Four other values | 5 | `slurm_inductive_value.sh` | `inductive/inductive_ablations/value/test/` |
| Table S21 | Intervals for Table 2 | 7, 16 | `analyses/main_tables/run.sh`, `analyses/known_zeros_additional/submit.sh` | `main/main_tables/estimates.csv`, `main/known_zeros_additional/evaluation/estimates.csv` |
| Table S22 | Zeros of perturbed genes by screen | 7 | `analyses/label_baselines/reproduce.sh` | `main/label_baselines/screens/` |
| Table S23 | Masked F1 by screen | 7 | `analyses/transductive_references/reproduce.sh` | `main/transductive_references/knockdown/masked_f1/` |
| Tables S24, S25 | Methods given the same labels | 14 | `label_comparison_tables.py`, `label_comparison_screens.py` | `added/label_comparators/` |
| Table S26 | Zeros of sex-linked genes | 7 | `donor_sex_comparison.py` | `added/donor_control/study/` |
| Table S27, PD-L1 figure | CD274 zeros and surface PD-L1 | 8 | `analyses/transductive_references/protein_papalexi.sh` | `main/transductive_references/protein_papalexi/` |
| Table S28 | PD-L1 in both sets of cells | 8, 16 | `analyses/protein_full/submit.sh`, `analyses/published_protein/summarize.py` | `main/published_protein/` |
| Table S29 | RNA and protein pairs in blood | 8, 16 | `analyses/protein_multi/reproduce.sh`, `table_hao_protein_pairs.py` | `main/protein_depth/tables/` |
| Tables S30, S32–S34 | Downstream analyses | 9 | `analyses/transductive_downstream/reproduce_all.sh` | `main/transductive_downstream/` |
| Table S31 | Error against deeper data | 9, 16 | `analyses/published_downstream/build_gap_table.py` | `main/published_downstream/` |
| Table S35 | Correlations in permuted counts | 9 | `slurm_count_downstream_null.sh`, `analyses/transductive_downstream/reproduce_all.sh` | `main/transductive_downstream/correlation/null/` |
| Tables S36, S37 | All 31 sets of teachers | 13 | `teacher_subsets_evaluate.py` | `added/teacher_subsets/evaluation/` |
| Table S38 | Chosen sets on held-out data | 13 | `teacher_subsets_select.py`, `teacher_subsets_external.py` | `added/teacher_subsets/selection.json`, `added/teacher_subsets/evaluation/` |
| Table S39 | Rule for the fill fraction | 10 | `analyses/value_tables/run.sh` | `main/value_tables/results/rule/summary.csv` |
| Table S40 | Time and memory of each step | 3.8 | `summarize_runtime.py` | `runtime/runtime_table.csv` |
| Table S41 | Scaling to 200,000 cells | 11 | `slurm_scale.sh`, `analyses/scale_comparators/submit.sh` | `inductive/scale/results/`, `main/scale_comparators/` |
| Table S42 | Lupus regulatory T cells | 12 | `analyses/sle_donor_labels/reproduce.sh`, `analyses/lupus_recorded_sex/run.sh` | `main/sle_donor_labels/`, `added/lupus_recorded_sex/` |

## Unfinished fits

On all 20,156 Papalexi cells, scImpute ran out of 96 GB of memory after 7.7
hours. scRecover and EnImpute were stopped after 11.8 and 11.6 hours. The tables
report these fits as not finished.
