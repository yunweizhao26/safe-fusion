# Fill rates of six imputation methods

These scripts run SAUCIE, MAGIC, DeepImpute, scScope, scVI and kNN smoothing on
four subsets of the colon data. They produce Supplementary Table S1.

```bash
job=$(sbatch --parsable scripts/slurm_standard_imputers.sh)
sbatch --dependency=afterok:$job scripts/slurm_evaluate_fill_decisions.sh
```

The first script builds the environment `.conda-standard-imputers` from
`environment.yaml` and writes the imputed matrices to
`artifacts/paper_evidence/standard_imputers/`. The second script writes the table
to `artifacts/paper_evidence/fill_decisions/fill_rate_table.csv`.

| Method | Settings |
|---|---|
| SAUCIE | 1,000 training steps, other settings at their defaults |
| MAGIC | Genes detected in at least five cells, square root of normalized counts, t = 7, 20 principal components |
| DeepImpute | Default settings, `minVMR = 0.5` |
| scScope | 15 latent dimensions, batch size 64, 500 epochs, learning rate 1e-4 |
| scVI | Default settings, normalized expression |
| kNN smoothing | Mean of the ten nearest cells |

All methods run on processors with seed 1729, so two runs give the same output.

The folder `vendor/` holds copies of SAUCIE (MIT license), DeepImpute 1.2 (MIT
license) and scScope 0.1.5 (Apache 2.0 license) with their license files. We
changed them to run with TensorFlow 2 and added a seed to scScope.
