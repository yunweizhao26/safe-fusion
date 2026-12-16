#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ERROR_METHODS = [
    ("safe_fusion", "Fused value μ", "#7B2CBF"),
    ("safe_fusion_linear", "Linear combination", "#7F8C8D"),
    ("scvi_inductive", "scVI", "#0072B2"),
    ("magic_inductive", "MAGIC", "#D55E00"),
    ("svd_impute", "SVD", "#009E73"),
    ("graph_smooth", "Weighted kNN", "#4D4D4D"),
    ("gene_median", "Gene median", "#B08968"),
]

ERROR_DATASETS = [
    ("pancreas", "Pancreas"),
    ("colon", "Colon"),
    ("norman_crispra", "CRISPRa"),
]

BIAS_METHODS = [
    ("conditional_detection", "Detection-weighted value dμ", "#1D3557"),
    ("safe_fusion", "Fused value μ", "#7B2CBF"),
    ("safe_fusion_linear", "Linear combination", "#7F8C8D"),
    ("scvi_inductive", "scVI", "#0072B2"),
]

BIAS_DATASETS = [
    ("Pancreas, 50%", "Pancreas\n50% kept"),
    ("Colon, 50%", "Colon\n50% kept"),
    ("Colon, 25%", "Colon\n25% kept"),
    ("CRISPRa, 50%", "CRISPRa\n50% kept"),
]

INK = "#2B2B2B"
MUTED = "#6B6B6B"


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#BDBDBD")
    ax.spines["bottom"].set_color("#BDBDBD")
    ax.tick_params(axis="x", labelsize=10.5, colors=INK, length=0, pad=5)
    ax.tick_params(axis="y", labelsize=10.0, colors=MUTED)
    ax.grid(axis="y", color="#EDEDED", linewidth=0.6, zorder=0)


def reorder_row_major(handles, labels, ncol):
    n = len(handles)
    nrow = (n + ncol - 1) // ncol
    grid = [None] * (nrow * ncol)
    for idx in range(n):
        r, c = divmod(idx, ncol)
        grid[c * nrow + r] = idx
    order = [i for i in grid if i is not None]
    return [handles[i] for i in order], [labels[i] for i in order]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tables",
        type=Path,
        default=Path("artifacts/paper_evidence/transductive_analyses/value_tables/results"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/paper_evidence/figures/inserted_value_main.png"),
    )
    args = parser.parse_args()

    error = pd.read_csv(args.tables / "masked" / "log_error.csv")
    bias = pd.read_csv(args.tables / "thinning" / "bias.csv")
    bias = bias[bias.scope == "all positives"]

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(12.0, 3.85),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.25},
    )

    style_ax(ax_a)
    x_a = np.arange(len(ERROR_DATASETS))
    n_m = len(ERROR_METHODS)
    w_a = 0.105
    offs_a = (np.arange(n_m) - (n_m - 1) / 2.0) * (w_a + 0.012)

    for idx, (mkey, mlabel, mcolor) in enumerate(ERROR_METHODS):
        rows = [error[(error.dataset == dkey) & (error.value == mkey)].iloc[0] for dkey, _ in ERROR_DATASETS]
        vals = [r["log_error"] for r in rows]
        ax_a.bar(
            x_a + offs_a[idx],
            vals,
            width=w_a,
            color=mcolor,
            edgecolor="none",
            label=mlabel,
            zorder=2,
        )

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([dlbl for _, dlbl in ERROR_DATASETS])
    ax_a.set_ylim(0.0, 0.90)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_a.set_ylabel("Mean absolute error on log(1 + count)", fontsize=10.5, color=INK)
    ax_a.set_title("Prediction error across all masked counts", fontsize=11.5, color=INK, pad=44)
    h_a, l_a = ax_a.get_legend_handles_labels()
    h_a, l_a = reorder_row_major(h_a, l_a, ncol=4)
    ax_a.legend(
        h_a,
        l_a,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=False,
        fontsize=9.4,
        handlelength=1.15,
        handletextpad=0.35,
        columnspacing=0.9,
        labelcolor=INK,
    )

    style_ax(ax_b)
    ax_b.axhline(0.0, color="#6B6B6B", linewidth=0.9, zorder=3)
    x_b = np.arange(len(BIAS_DATASETS))
    n_b = len(BIAS_METHODS)
    w_b = 0.165
    offs_b = (np.arange(n_b) - (n_b - 1) / 2.0) * (w_b + 0.016)

    for idx, (mkey, mlabel, mcolor) in enumerate(BIAS_METHODS):
        rows = [bias[(bias.dataset == dkey) & (bias.value == mkey)].iloc[0] for dkey, _ in BIAS_DATASETS]
        vals = [r["estimate"] for r in rows]
        yerr_lo = [max(0.0, r["estimate"] - r["lower"]) for r in rows]
        yerr_hi = [max(0.0, r["upper"] - r["estimate"]) for r in rows]
        ax_b.bar(
            x_b + offs_b[idx],
            vals,
            width=w_b,
            color=mcolor,
            edgecolor="none",
            label=mlabel,
            zorder=2,
        )
        ax_b.errorbar(
            x_b + offs_b[idx],
            vals,
            yerr=[yerr_lo, yerr_hi],
            fmt="none",
            ecolor="#2B2B2B",
            elinewidth=0.9,
            capsize=2.0,
            zorder=4,
        )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([dlbl for _, dlbl in BIAS_DATASETS], fontsize=9.8)
    ax_b.set_ylim(-0.20, 0.54)
    ax_b.set_yticks([-0.2, 0.0, 0.2, 0.4])
    ax_b.set_ylabel("Mean bias on log(1 + count)", fontsize=10.5, color=INK)
    ax_b.set_title("Bias for counts lost to thinning", fontsize=11.5, color=INK, pad=44)
    h_b, l_b = ax_b.get_legend_handles_labels()
    h_b, l_b = reorder_row_major(h_b, l_b, ncol=2)
    ax_b.legend(
        h_b,
        l_b,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=9.4,
        handlelength=1.15,
        handletextpad=0.35,
        columnspacing=1.0,
        labelcolor=INK,
    )

    fig.subplots_adjust(left=0.06, right=0.99, top=0.73, bottom=0.14)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for target in (args.output, args.output.with_suffix(".pdf")):
        fig.savefig(
            target,
            dpi=300,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.05,
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
