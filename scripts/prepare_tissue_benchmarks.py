import argparse
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse

from safefusion_benchmark.corruption import corrupt_counts
from safefusion_benchmark.splits import split_biological_units

SEED = 1729
MASK = dict(kind="stratified_nonzero_mask", fraction=0.10, gene_bins=4, library_bins=4)
BENCHMARKS = {
    "colon_epithelial": dict(
        output="artifacts/tissue_benchmarks/colon",
        corruptions={
            "mask_010": MASK,
            "thinning_025": dict(kind="binomial_thinning", retained_fraction=0.25),
            "thinning_050": dict(kind="binomial_thinning", retained_fraction=0.50),
        },
    ),
    "pancreas_islets": dict(output="artifacts/tissue_benchmarks/pancreas", corruptions={"mask_010": MASK}),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=BENCHMARKS)
    parser.add_argument("--output-root", type=Path, default=Path("."))
    args = parser.parse_args()
    benchmark = BENCHMARKS[args.dataset]
    output = args.output_root / benchmark["output"] / "data" / args.dataset
    for folder in ["corrupted", "coordinates"]:
        (output / folder).mkdir(parents=True, exist_ok=True)

    data = ad.read_h5ad(f"external_data/prepared/{args.dataset}.h5ad")
    counts = sparse.csr_matrix(data.layers["counts"] if "counts" in data.layers else data.X).astype(np.int32)
    library = np.asarray(counts.sum(axis=1)).ravel()
    scale = np.divide(1e4, library, out=np.zeros_like(library, dtype=float), where=library > 0)
    normalized = sparse.diags(scale) @ counts
    normalized.data = np.log1p(normalized.data)
    data.X = counts.copy()
    data.layers["counts"] = counts.copy()
    data.layers["log1p_cpm"] = normalized.astype(np.float32)
    data.write_h5ad(output / "preprocessed.h5ad")

    splits = split_biological_units(data.obs, "donor", 0.50, 0.25, SEED)
    splits.to_parquet(output / "splits.parquet", index=False)
    for name, spec in benchmark["corruptions"].items():
        corrupted, coordinates = corrupt_counts(
            counts.toarray(),
            data.obs_names.astype(str).to_numpy(),
            data.var_names.astype(str).to_numpy(),
            splits["biological_unit"].to_numpy(),
            splits["split"].to_numpy(),
            spec,
            SEED,
        )
        result = data.copy()
        result.X = sparse.csr_matrix(corrupted)
        result.layers.clear()
        result.layers["corrupted_counts"] = result.X.copy()
        result.write_h5ad(output / "corrupted" / f"{name}.h5ad")
        coordinates.to_parquet(output / "coordinates" / f"{name}.parquet", index=False)


if __name__ == "__main__":
    main()
