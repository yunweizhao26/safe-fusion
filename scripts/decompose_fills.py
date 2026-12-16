#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from safefusion_benchmark.imputations import write_imputation

PARTS = ("masked_only", "zeros_only")


def dense(value) -> np.ndarray:
    return value.toarray() if sparse.issparse(value) else np.asarray(value)


def parse_source(value: str) -> tuple[str, Path]:
    name, path = value.split("=", 1)
    if not name or not path:
        raise ValueError("sources must use name=imputation_directory")
    return name, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corrupted", required=True)
    parser.add_argument("--coordinates", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--source", action="append", required=True, help="name=sparse_imputation_directory")
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()

    adata = ad.read_h5ad(args.corrupted)
    counts = dense(adata.layers["corrupted_counts"]).astype(np.float32)
    cell_ids = adata.obs_names.astype(str).tolist()
    gene_ids = adata.var_names.astype(str).tolist()
    split = pd.read_parquet(args.splits).set_index("cell_id").loc[cell_ids, "split"].to_numpy()
    test = split == "test"
    candidate = (counts == 0) & test[:, None]
    coordinates = pd.read_parquet(args.coordinates)
    masked = np.zeros(counts.shape, dtype=bool)
    masked[
        coordinates["cell_index"].to_numpy(dtype=int),
        coordinates["gene_index"].to_numpy(dtype=int),
    ] = True
    masked &= candidate
    recorded_zero = candidate & ~masked

    output_root = Path(args.output_root)
    summary: list[dict] = []
    for name, source in (parse_source(value) for value in args.source):
        mean = np.load(source / "mean.npy", allow_pickle=False)
        metadata = json.loads((source / "metadata.json").read_text())
        if metadata["cell_ids"] != cell_ids or metadata["gene_ids"] != gene_ids:
            raise ValueError(f"cell or gene order differs for {source}")
        outside = ~candidate
        if not np.array_equal(mean[test][outside[test]], counts[test][outside[test]]):
            raise ValueError(f"{source} changes test entries that are not candidate zeros")
        changed = candidate & (mean != counts)
        for part, keep in (("masked_only", masked), ("zeros_only", recorded_zero)):
            output = mean.copy()
            drop = changed & ~keep
            output[drop] = counts[drop]
            write_imputation(
                output_root / f"{name}__{part}",
                output,
                {
                    **metadata,
                    "method": f"{name}__{part}",
                    "parameters": {
                        **metadata.get("parameters", {}),
                        "decomposition": {
                            "part": part,
                            "source_imputation": str(source),
                            "kept_entries": "selected masked positives"
                            if part == "masked_only"
                            else "selected recorded zeros",
                        },
                    },
                },
            )
        summary.append(
            {
                "source": name,
                "n_candidates": int(candidate.sum()),
                "n_masked_candidates": int(masked.sum()),
                "n_changed": int(changed.sum()),
                "n_changed_masked": int((changed & masked).sum()),
                "n_changed_recorded_zero": int((changed & recorded_zero).sum()),
                "share_changed_masked": float((changed & masked).sum() / max(1, changed.sum())),
                "mean_inserted_masked": float(mean[changed & masked].mean())
                if (changed & masked).any()
                else float("nan"),
                "mean_inserted_recorded_zero": float(mean[changed & recorded_zero].mean())
                if (changed & recorded_zero).any()
                else float("nan"),
            }
        )
        print(json.dumps(summary[-1]), flush=True)
    output_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(output_root / "decomposition_counts.csv", index=False)


if __name__ == "__main__":
    main()
