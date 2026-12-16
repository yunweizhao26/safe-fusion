# Safe Fusion

Most entries of a single-cell RNA sequencing count matrix are zero. Safe Fusion
fills a chosen fraction of these zeros and keeps every recorded count unchanged.

The method has three steps:

1. Five existing imputation methods propose a count for each zero: the gene
   median, singular value decomposition (SVD), weighted k-nearest neighbors
   (kNN), MAGIC and scVI.
2. A boosted regression combines the five proposals into one value. It learns
   from detected counts that were hidden on purpose.
3. A small neural network ranks the zeros by how much they resemble hidden
   counts. Safe Fusion fills the top of this ranking, up to the fraction that
   the user chooses.

In the main mode, the five methods are fitted on all cells. In the inductive
mode, they are fitted on training cells only. Perturbation or donor labels can
be added when they are available.

This repository holds the method and the scripts behind every table and figure
of the paper "Safe Fusion: Selective Zero Imputation for Single-Cell RNA
Sequencing".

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

Start with one `.h5ad` file that has the raw counts in the layer `counts` and a
cell group, such as donor or perturbation, in the column `condition`. The first
command holds out 30% of the cells for testing and hides 10% of the detected
counts, so that the filled values can be checked. The scVI step needs a GPU.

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

The last command fills 1%, 5% and 10% of the zeros of the test cells and writes
one matrix for each fraction under `run/filled/`.

## Reproduce the paper

- [docs/DATA.md](docs/DATA.md) lists the public datasets and where to put them.
- [docs/REPRODUCTION.md](docs/REPRODUCTION.md) gives the commands in order.
- [docs/PAPER_EXPERIMENTS.md](docs/PAPER_EXPERIMENTS.md) links each table and
  figure to its script and output file.

| Folder | Contents |
|---|---|
| `src/safefusion_benchmark/` | Data loading, splits, masking and metrics |
| `scripts/` | Safe Fusion, the comparison methods, the evaluations and the Slurm jobs |
| `scripts/analyses/` | One folder for each larger analysis in the paper |
| `environments/`, `configs/` | Package lists and gene lists |
| `data/` | Saved inputs of the RNA and protein analysis (Git LFS) and values for each perturbed gene |
| `docs/` | Data sources and the reproduction guide |

Results are written to `artifacts/`, which Git ignores.

## Cite

See [CITATION.cff](CITATION.cff).

## License

The code is released under the [MIT license](LICENSE). The folder
`scripts/standard_imputers/vendor/` holds code from other authors, which keeps its
own licenses. The datasets keep the terms of their sources.
