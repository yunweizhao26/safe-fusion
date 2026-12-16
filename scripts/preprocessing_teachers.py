#!/usr/bin/env python3
import argparse
import json

import anndata as ad
import numpy as np
from scipy import sparse

from fit_safe_fusion import GraphTeacher, fit_pca, svd_reconstruct
from run_magic_baseline import normalize_counts, inverse_normalization
from safefusion_benchmark.imputations import order_hash, write_imputation
from safefusion_benchmark.hashing import sha256_file


class EmbeddedGraph(GraphTeacher):
    def __init__(self, counts, embedding, neighbors):
        self.embedding = embedding
        self.shape = counts.shape
        super().__init__(counts, np.ones(len(counts), dtype=bool), None, neighbors)

    def embed(self, counts):
        if counts.shape != self.shape:
            raise ValueError("precomputed embedding requires the complete transductive matrix")
        return self.embedding


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--coordinates", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--method", choices=["svd_impute", "graph_smooth"], required=True)
    p.add_argument("--normalization", choices=["log1p_cpm", "log1p_median", "sqrt_cpm"], default="log1p_cpm")
    p.add_argument("--components", type=int, default=50)
    p.add_argument("--batch-column")
    p.add_argument("--seed", type=int, default=1729)
    a = p.parse_args()
    x = ad.read_h5ad(a.input)
    matrix = x.layers["corrupted_counts"]
    counts = (matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)).astype(np.float32)
    norm, library, target = normalize_counts(counts, a.normalization)
    pca = fit_pca(norm, a.components, a.seed)
    harmony_version = None
    if a.method == "svd_impute":
        if a.batch_column:
            raise ValueError("batch correction is defined only for kNN search")
        if a.normalization == "log1p_cpm":
            prediction = svd_reconstruct(pca, counts)
        else:
            reconstructed = pca.inverse_transform(pca.transform(norm))
            if a.normalization == "log1p_median":
                reconstructed = np.clip(reconstructed, 0, 20)
            prediction = inverse_normalization(reconstructed, library.astype(np.float32), target, a.normalization)
    else:
        embedding = pca.transform(norm)
        if a.batch_column:
            if a.batch_column != "donor" or a.batch_column not in x.obs or x.obs[a.batch_column].isna().any():
                raise ValueError("a recorded donor batch is required")
            import harmonypy
            from importlib.metadata import version

            harmony_version = version("harmonypy")
            corrected = harmonypy.run_harmony(embedding, x.obs, a.batch_column, random_state=a.seed)
            embedding = corrected.Z_corr.T
            if embedding.shape != (len(counts), pca.n_components_):
                raise ValueError("Harmony returned incompatible component axes")
        graph = EmbeddedGraph(counts, embedding, 30)
        prediction = graph.smooth(counts, np.full(len(counts), -1))
    if not np.isfinite(prediction).all() or (prediction < 0).any():
        raise ValueError("invalid proposals")
    metadata = dict(
        method=a.method,
        scale="counts",
        cell_ids=x.obs_names.astype(str).tolist(),
        gene_ids=x.var_names.astype(str).tolist(),
        cell_order_sha256=order_hash(x.obs_names.astype(str).tolist()),
        gene_order_sha256=order_hash(x.var_names.astype(str).tolist()),
        seed=a.seed,
        input_sha256=sha256_file(a.input),
        coordinates_sha256=sha256_file(a.coordinates),
        training_splits=["transductive_full_corrupted_matrix"],
        parameters=dict(
            transductive=True,
            test_labels_used_for_fit=False,
            test_used_for_fit=True,
            components=a.components,
            normalization=a.normalization,
            normalization_target=target,
            batch_column=a.batch_column,
            harmonypy=harmony_version,
            neighbors=30,
        ),
    )
    write_imputation(a.output, prediction, metadata)
    print(json.dumps(metadata["parameters"]), flush=True)


if __name__ == "__main__":
    main()
