import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path.cwd() / "artifacts/paper_evidence/additional_analyses/feature_importance/mplconfig")
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from feature_importance_permute import OUT, KEYS

LABELS = [
    "Gene median proposal",
    "SVD proposal",
    "Weighted kNN proposal",
    "MAGIC proposal",
    "scVI proposal",
    "Gene mean",
    "Gene zero fraction",
    "Library size",
    "Label-specific gene mean",
    "Label-specific zero fraction",
]


AXIS_LABELS = [
    "log1p(gene median proposal)",
    "log1p(SVD proposal)",
    "log1p(weighted kNN proposal)",
    "log1p(MAGIC proposal)",
    "log1p(scVI proposal)",
    "log1p(gene mean)",
    "Gene zero fraction",
    "log1p(library size)",
    "log1p(label-specific gene mean)",
    "Label-specific zero fraction",
]


def make_bins():
    rows = []
    for dataset, keys in [("Pancreas", KEYS[:3]), ("Colon", KEYS[3:6]), ("Norman", KEYS[6:])]:
        for config in ["label_free", "labels"]:
            frames = []
            scores = []
            for key in keys:
                p = OUT / "refit" / key / config
                frames.append(np.load(p / "test_features.npy", mmap_mode="r"))
                scores.append(np.load(p / "test_scores.npy", mmap_mode="r"))
            y = np.concatenate(scores)
            for j in range(8 if config == "label_free" else 10):
                x = np.concatenate([f[:, j] for f in frames])
                edges = np.quantile(x, np.linspace(0, 1, 21))
                bins = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 19)
                n = np.bincount(bins, minlength=20)
                sx = np.bincount(bins, weights=x, minlength=20)
                sy = np.bincount(bins, weights=y, minlength=20)
                for b in range(20):
                    rows.append(
                        {
                            "dataset": dataset,
                            "configuration": config,
                            "feature_index": j,
                            "feature": LABELS[j],
                            "input_scale": AXIS_LABELS[j],
                            "quantile_bin": b + 1,
                            "quantile_lower": b / 20,
                            "quantile_upper": (b + 1) / 20,
                            "feature_lower": edges[b],
                            "feature_upper": edges[b + 1],
                            "n_candidates": int(n[b]),
                            "mean_feature": float(sx[b] / n[b]) if n[b] else np.nan,
                            "mean_selector_score": float(sy[b] / n[b]) if n[b] else np.nan,
                        }
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "score_feature_bins.csv", index=False)
    assert len(frame) == 20 * 3 * 18
    with PdfPages(OUT / "score_feature_bins.pdf") as pdf:
        for config in ["label_free", "labels"]:
            nf = 8 if config == "label_free" else 10
            fig, axes = plt.subplots(nf, 3, figsize=(11, 2 * nf), squeeze=False)
            for j in range(nf):
                for k, dataset in enumerate(["Pancreas", "Colon", "Norman"]):
                    ax = axes[j, k]
                    part = frame[
                        (frame.configuration == config) & (frame.dataset == dataset) & (frame.feature_index == j)
                    ]
                    occupied = part[part.n_candidates > 0]
                    ax.plot(occupied.mean_feature, occupied.mean_selector_score, "o-", markersize=3, linewidth=1)
                    ax.set_ylim(0, 1)
                    ax.set_xlabel(AXIS_LABELS[j], fontsize=9)
                    if k == 0:
                        ax.set_ylabel("Mean selector score", fontsize=9)
                    if j == 0:
                        ax.set_title(dataset, fontsize=11)
                    ax.tick_params(labelsize=8)
                    ax.grid(alpha=0.2)
            fig.suptitle(
                ("With labels" if config == "labels" else "Without labels")
                + ": observed score-feature associations\n20 quantile bins; other features observed; empty tied bins omitted from line",
                fontsize=12,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.97])
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def main():
    paths = sorted((OUT / "analysis").glob("*/*/feature_*/importance.csv"))
    assert len(paths) == 54, f"Only {len(paths)}/54 complete feature jobs"
    frame = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    assert len(frame) == 18 * (3 * 2 + 3 * 2 + 1 * 2 + 2 * 2), len(frame)
    frame.to_csv(OUT / "importance_all_folds_and_pooled.csv", index=False)
    pooled = frame[(frame.scope == "pooled") | (frame.dataset == "Norman")].copy()
    pooled.to_csv(OUT / "importance_pooled.csv", index=False)
    for config in ["label_free", "labels"]:
        frame[frame.configuration == config].to_csv(OUT / f"importance_{config}.csv", index=False)
    baseline = pooled[pooled.feature_index == 0][
        ["dataset", "configuration", "metric", "baseline", "baseline_lower", "baseline_upper", "n_bootstrap_units"]
    ]
    baseline.to_csv(OUT / "baseline_metrics.csv", index=False)
    for _, part in pooled.groupby(["dataset", "configuration", "metric"]):
        assert all(part[col].nunique() == 1 for col in ["baseline", "baseline_lower", "baseline_upper"])
    make_bins()


if __name__ == "__main__":
    main()
