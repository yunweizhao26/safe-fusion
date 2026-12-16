#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safefusion_benchmark.imputations import order_hash
from safefusion_benchmark.imputations import write_imputation
from safefusion_benchmark.hashing import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corrupted", required=True)
    parser.add_argument("--coordinates", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--condition-column",
        default=None,
        help=("Obs column used as a categorical covariate of the decoder, so the standard fit is label-aware."),
    )
    parser.add_argument(
        "--batch-column",
        default=None,
        help="Recorded technical batch or donor obs column; never a perturbation label.",
    )
    args = parser.parse_args()
    if args.batch_column is not None and args.condition_column is not None:
        parser.error("--batch-column and --condition-column are mutually exclusive")

    import scvi

    scvi.settings.seed = args.seed
    source = ad.read_h5ad(args.corrupted)
    matrix = source.layers["corrupted_counts"]
    counts = (
        matrix.tocsr().astype(np.float32)
        if sparse.issparse(matrix)
        else sparse.csr_matrix(np.asarray(matrix, dtype=np.float32))
    )
    model_adata = ad.AnnData(X=counts, obs=source.obs.copy(), var=source.var.copy())
    model_adata.obs_names = source.obs_names.copy()
    model_adata.var_names = source.var_names.copy()

    batch_key = None
    if args.batch_column is not None:
        if args.batch_column not in model_adata.obs:
            raise ValueError(f"missing batch column {args.batch_column!r}")
        if model_adata.obs[args.batch_column].isna().any():
            raise ValueError("batch column contains missing values")
        model_adata.obs[args.batch_column] = model_adata.obs[args.batch_column].astype(str).astype("category")
        batch_key = args.batch_column
    if args.condition_column is not None:
        model_adata.obs["condition"] = model_adata.obs[args.condition_column].astype(str).astype("category")
        batch_key = "condition"
    scvi.model.SCVI.setup_anndata(model_adata, batch_key=batch_key)
    model = scvi.model.SCVI(
        model_adata,
        n_hidden=128,
        n_latent=10,
        n_layers=2,
        dispersion="gene",
        gene_likelihood="nb",
    )
    model.train(
        max_epochs=args.epochs,
        accelerator="gpu",
        devices=1,
        early_stopping=True,
        check_val_every_n_epoch=1,
    )
    expression = model.get_normalized_expression(
        model_adata,
        library_size=1e4,
        batch_size=256,
        return_mean=True,
    )
    mean = (
        expression.to_numpy(dtype=np.float32)
        if hasattr(expression, "to_numpy")
        else np.asarray(expression, dtype=np.float32)
    )

    split = pd.read_parquet(args.splits).set_index("cell_id").loc[source.obs_names.astype(str), "split"].to_numpy()
    cell_ids = source.obs_names.astype(str).tolist()
    gene_ids = source.var_names.astype(str).tolist()
    metadata = {
        "method": "scvi",
        "method_version": str(scvi.__version__),
        "scale": "normalized_expression_1e4",
        "cell_ids": cell_ids,
        "gene_ids": gene_ids,
        "cell_order_sha256": order_hash(cell_ids),
        "gene_order_sha256": order_hash(gene_ids),
        "training_splits": ["transductive_full_corrupted_matrix"],
        "parameters": {
            "standard_usage": True,
            "transductive": True,
            "test_used_for_fit": True,
            "fit_cells": len(source),
            "heldout_test_cells": int(np.sum(split == "test")),
            "n_hidden": 128,
            "n_latent": 10,
            "n_layers": 2,
            "gene_likelihood": "nb",
            "maximum_epochs": args.epochs,
            "epochs_trained": int(model.history["elbo_train"].shape[0]),
            "condition_column": args.condition_column,
            "disclosure": (
                "Standard scVI is fit to the full corrupted matrix without"
                " masking labels or original hidden values. It is a"
                " transductive sensitivity baseline, not a heldout projection"
                " result."
            ),
        },
        "seed": args.seed,
        "input_sha256": sha256_file(args.corrupted),
        "coordinates_sha256": sha256_file(args.coordinates),
    }
    if args.batch_column is not None:
        metadata["parameters"]["batch_column"] = args.batch_column
    write_imputation(args.output, mean, metadata)
    model.save(str(Path(args.output) / "model"), overwrite=True, save_anndata=False)
    print(
        json.dumps(
            {
                "method": "scvi",
                "shape": list(mean.shape),
                "parameters": metadata["parameters"],
            }
        )
    )


if __name__ == "__main__":
    main()
