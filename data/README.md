# Saved data

## Inputs of the Papalexi protein analysis

`papalexi_protein_inputs.tar.gz` lets you repeat the analysis of CD274 zeros and
surface PD-L1 in 3,400 cells without fitting any model. It is 442 MB and is
stored with Git LFS.

| Contents | Folder inside the archive |
|---|---|
| RNA counts and cell annotations | `external_data/prepared/` |
| Surface protein counts of the same cells | `artifacts/paper_evidence/papalexi_crossmodal/protein_panel/` |
| Hidden counts, cell splits, the five proposals, the fused value and the selector scores | `artifacts/paper_evidence/transductive_analyses/transductive_references/protein_papalexi/` |
| SVD, weighted kNN and scVI values used for comparison | `artifacts/paper_evidence/papalexi_crossmodal/benchmark/` |
| Scores for the comparison within perturbation targets | `artifacts/paper_evidence/benchmark_builds/protein/` |

Run these commands from the repository root:

```bash
git lfs install
git lfs pull
echo "26c0fc6de50a809406252164ce1cc9205a5f208cc4e6f13670797f10645c23af  data/papalexi_protein_inputs.tar.gz" | sha256sum --check
tar -xzf data/papalexi_protein_inputs.tar.gz
mkdir -p logs

PROTEIN=scripts/analyses/transductive_references/protein_papalexi.sh
sbatch --wait --mem=48G --time=06:00:00 --export=ALL,STAGE=evaluate $PROTEIN
sbatch --wait --export=ALL,STAGE=plot $PROTEIN
```

The tables and the figure are written to the `protein_papalexi` folder. Safe
Fusion should reach a Spearman correlation of 0.547 with PD-L1 and a mean AUROC
of 76.5%. Its correlation should exceed that of SVD by 0.039, with a 95%
interval from 0.006 to 0.080.

## Values for each perturbed gene

`perturbed_gene_zeros_by_target.csv` has one row for each of the 73 perturbed
genes behind the first eight methods of Supplementary Table S22: 26 in Adamson, 41
in Norman and 6 in Papalexi. It gives the number of zeros, the library sizes and
the AUROC of each method.

| Column name | Meaning |
|---|---|
| `auroc_fill_order_...` | AUROC of the order in which a method fills the zeros |
| `auroc_continuous_...` | AUROC of the selector score or the imputed value |
| `..._condition` | The method also used perturbation labels |
| `..._magic`, `..._scvi` | The method was fitted on training cells only |
| `..._magic_standard`, `..._scvi_standard` | The method was fitted on all cells |

`scripts/evaluate_knockdown_zero_analyses.py` writes this table.
