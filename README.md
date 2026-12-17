# Safe Fusion

In single-cell RNA sequencing, a count of zero can mean that a cell did
not express a gene or that sequencing missed its transcripts. Safe Fusion
lets you choose what fraction of zeros to impute. It learns which zeros to
fill and what count to assign to each one.

To train Safe Fusion, we temporarily hide a fraction of the nonzero counts
in the training cells. A neural network learns to distinguish these hidden
counts from the zeros in the original data. Safe Fusion uses the network
to rank the zeros and fills the highest-ranked ones, leaving all observed
nonzero counts unchanged.

For each selected zero, a gradient-boosted regression model combines the
gene’s median nonzero count with predictions from four methods: singular
value decomposition (SVD), weighted k-nearest neighbors (kNN), MAGIC and
scVI. The model learns how to combine these estimates by predicting the
counts we hid during training.

For a dataset you have already collected, the five methods can use all cells
(transductive mode). To apply the model to new cells, fit the five methods
on training cells only (inductive mode). In either mode, you can supply
donor or perturbation labels.

## Install

Safe Fusion needs Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/yunweizhao26/safe-fusion.git
cd safe-fusion
uv sync --python 3.11 --extra paper
source .venv/bin/activate
```

MAGIC, scVI and the comparison methods run in their own environments. The
[reproduction guide](docs/REPRODUCTION.md#1-environments) shows how to build them.

## Run Safe Fusion on one dataset

This example tests how well Safe Fusion recovers counts that we hide from the
model. Start with an `.h5ad` file that stores raw counts in
`adata.layers["counts"]` and cell groups, such as donors or perturbations, in
`adata.obs["condition"]`.

The first command reserves 30% of the cells in each group for testing and
masks 10% of the nonzero counts. The example uses transductive mode, so the
five methods see the masked data from all cells. We use the hidden counts
in the test cells only to evaluate the predictions. The scVI step requires
a GPU.

```bash
python scripts/make_masked_benchmark.py --input dataset.h5ad --output-dir run

files="--coordinates run/coordinates.parquet --splits run/splits.parquet --seed 1729"
for method in gene_median svd_impute graph_smooth; do
  python scripts/fit_safe_fusion.py --method $method --transductive \
    --input run/corrupted.h5ad $files --output run/$method
done
.conda-magic/bin/python scripts/run_magic_baseline.py --corrupted run/corrupted.h5ad $files --output run/magic_output
.conda-scvi/bin/python scripts/run_scvi_baseline.py --corrupted run/corrupted.h5ad $files --output run/scvi_output
for method in magic scvi; do
  python scripts/count_scale_imputation.py --imputation run/${method}_output \
    --corrupted run/corrupted.h5ad --output run/$method
done

teachers=""
for method in gene_median svd_impute graph_smooth magic scvi; do
  teachers="$teachers --teacher-imputation run/$method"
done
python scripts/fit_safe_fusion.py --method safe_fusion --transductive \
  --input run/corrupted.h5ad $files $teachers --output run/safe_fusion
python scripts/calibrated_selective_fill.py --corrupted run/corrupted.h5ad --truth dataset.h5ad \
  $files $teachers --fusion-imputation run/safe_fusion --fit-split development \
  --architecture mlp --budget-mode apply_topk --budgets 0.01 0.05 0.10 --output-dir run/filled
```

The last command writes three matrices to `run/filled/`. They differ in the
fraction of zeros filled in the test cells: 1%, 5% or 10%.

## Reproduce the paper

To help you reproduce our experiments, we provide the data sources and
scripts for each table and figure. To run the full study, download the
datasets listed in the [data guide](docs/DATA.md) and follow the
[reproduction guide](docs/REPRODUCTION.md) in order. If you are interested
in a single result, the [table and figure index](docs/PAPER_EXPERIMENTS.md)
links it to the script that produced it and the corresponding output file.

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | Data loading, splits, masking and metrics |
| `scripts/` | Safe Fusion, the comparison methods, the evaluations and the Slurm jobs |
| `scripts/analyses/` | One folder for each larger analysis in the paper |
| `environments/`, `configs/` | Package lists and gene lists |
| `data/` | Saved inputs of the RNA and protein analysis (Git LFS) and values for each perturbed gene |
| `docs/` | Data sources and the reproduction guide |

Results are written to `artifacts/`, which Git ignores.

## Cite Safe Fusion

If you use Safe Fusion, you can copy this BibTeX entry to cite the software.

```bibtex
@misc{zhao_safefusion,
  author = {Zhao, Yunwei and Balasubramanian, Preetha and Chen, Samuel and Subramanian, Lakshminarayanan},
  title  = {{Safe Fusion}: Selective Zero Imputation for Single-Cell {RNA} Sequencing},
  howpublished = {GitHub repository},
  url    = {https://github.com/yunweizhao26/safe-fusion}
}
```

## License

The code is released under the [MIT license](LICENSE). The folder
`scripts/standard_imputers/vendor/` holds code from other authors, which keeps its
own licenses. The datasets keep the terms of their sources.
