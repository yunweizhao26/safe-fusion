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


def normalize_counts(counts: np.ndarray, normalization: str):
    library = counts.sum(axis=1, dtype=np.float64)
    target = float(np.median(library)) if normalization == "log1p_median" else 1e4
    if target <= 0:
        raise ValueError("median library size must be positive")
    scale = np.divide(target, library, out=np.zeros_like(library), where=library > 0)
    transformed = counts * scale[:, None]
    transformed = np.sqrt(transformed) if normalization == "sqrt_cpm" else np.log1p(transformed)
    return transformed.astype(np.float32), library, target


def inverse_normalization(mean: np.ndarray, library: np.ndarray, target: float, normalization: str):
    values = np.maximum(mean.astype(np.float64), 0.0)
    values = np.square(values) if normalization == "sqrt_cpm" else np.expm1(values)
    return (values * (library[:, None] / target)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corrupted", required=True)
    parser.add_argument("--coordinates", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--normalization",
        choices=["log1p_cpm", "log1p_median", "sqrt_cpm"],
        default="log1p_cpm",
    )
    parser.add_argument(
        "--components",
        type=int,
        default=None,
        help="Override MAGIC n_pca; omitted preserves the package default.",
    )
    args = parser.parse_args()
    if args.components is not None and args.components < 1:
        parser.error("--components must be positive")

    import magic

    source = ad.read_h5ad(args.corrupted)
    matrix = source.layers["corrupted_counts"]
    counts = matrix.toarray().astype(np.float32) if sparse.issparse(matrix) else np.asarray(matrix, dtype=np.float32)
    normalized, library, target = normalize_counts(counts, args.normalization)
    options = {} if args.components is None else {"n_pca": args.components}
    operator = magic.MAGIC(random_state=args.seed, n_jobs=args.n_jobs, verbose=1, **options)
    mean = np.asarray(operator.fit_transform(normalized), dtype=np.float32)
    if args.normalization != "log1p_cpm":
        mean = inverse_normalization(mean, library, target, args.normalization)

    split = pd.read_parquet(args.splits).set_index("cell_id").loc[source.obs_names.astype(str), "split"].to_numpy()
    cell_ids = source.obs_names.astype(str).tolist()
    gene_ids = source.var_names.astype(str).tolist()
    metadata = {
        "method": "magic",
        "method_version": str(getattr(magic, "__version__", "3.0.0")),
        "scale": "log1p_cpm" if args.normalization == "log1p_cpm" else "counts",
        "cell_ids": cell_ids,
        "gene_ids": gene_ids,
        "cell_order_sha256": order_hash(cell_ids),
        "gene_order_sha256": order_hash(gene_ids),
        "training_splits": ["transductive_full_corrupted_matrix"],
        "parameters": {
            "standard_defaults": True,
            "transductive": True,
            "test_used_for_fit": True,
            "fit_cells": len(source),
            "heldout_test_cells": int(np.sum(split == "test")),
            "n_jobs": args.n_jobs,
            "disclosure": (
                "Standard MAGIC is fit to the full corrupted matrix without"
                " masking labels or original hidden values. It is a"
                " transductive sensitivity baseline, not a heldout projection"
                " result."
            ),
        },
        "seed": args.seed,
        "input_sha256": sha256_file(args.corrupted),
        "coordinates_sha256": sha256_file(args.coordinates),
    }
    if args.normalization != "log1p_cpm" or args.components is not None:
        metadata["parameters"].update(
            {
                "normalization": args.normalization,
                "normalization_target": target,
                "n_pca": operator.n_pca,
                "standard_defaults": False,
            }
        )
    write_imputation(args.output, mean, metadata)
    print(
        json.dumps(
            {
                "method": "magic",
                "shape": list(mean.shape),
                "parameters": metadata["parameters"],
            }
        )
    )


if __name__ == "__main__":
    main()
