#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["pdf.fonttype"] = 42
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("artifacts/paper_evidence/additional_analyses/teacher_subsets")
SCALE_CSV = Path("artifacts/paper_evidence/inductive_analyses/scale/results/safe_fusion_totals.csv")

SUBSETS = [
    (31, "All 5 teachers", "full"),
    (27, "Safe Fusion-4: without kNN", "compact"),
    (22, "Safe Fusion-3: SVD + kNN + scVI", "compact"),
    (26, "SVD + MAGIC + scVI", "triple"),
    (18, "SVD + scVI", "pair"),
    (24, "MAGIC + scVI", "pair"),
    (6, "SVD + kNN", "pair"),
    (16, "Safe Fusion, scVI only", "single"),
    (8, "Safe Fusion, MAGIC only", "single"),
    (2, "Safe Fusion, SVD only", "single"),
    (4, "Safe Fusion, kNN only", "single"),
]

DATASETS = ["Pancreas", "Colon", "CRISPRa"]
INK = "#2B2B2B"
MUTED = "#6B6B6B"
PURPLE = "#7B2CBF"
BLUE = "#1D3557"
SLATE = "#5C677D"


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#BDBDBD")
    ax.spines["bottom"].set_color("#BDBDBD")
    ax.tick_params(axis="x", labelsize=9.8, colors=MUTED)
    ax.tick_params(axis="y", labelsize=9.8, colors=INK, length=0)
    ax.grid(axis="x", color="#EDEDED", linewidth=0.6, zorder=0)


def row_color(role):
    if role == "full":
        return PURPLE
    if role == "compact":
        return BLUE
    return SLATE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--scale-csv", type=Path, default=SCALE_CSV)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/paper_evidence/figures"))
    args = parser.parse_args()

    frames = {}
    for ds in DATASETS:
        df = pd.read_csv(args.root / "evaluation" / f"outer_{ds}.csv")
        assert set(df["mask"]) == set(range(1, 32))
        frames[ds] = df[df["quantity"] == "minus_full"]

    res = pd.read_csv(args.root / "resources.csv")
    ext_rt = res[(res["kind"] == "external_runtime") & (res["State"] == "COMPLETED")].copy()
    ext_rt["minutes"] = ext_rt["ElapsedRaw"] / 60.0

    fig = plt.figure(figsize=(12.4, 5.4))
    gs = fig.add_gridspec(
        2,
        4,
        width_ratios=[1.0, 1.0, 1.0, 1.15],
        wspace=0.14,
        hspace=0.36,
        left=0.225,
        right=0.985,
        top=0.88,
        bottom=0.11,
    )

    y_pos = np.arange(len(SUBSETS))
    labels = [lbl for _, lbl, _ in SUBSETS]
    colors = [row_color(r) for _, _, r in SUBSETS]

    f1_floor = -2.12
    for col, ds in enumerate(DATASETS):
        ax = fig.add_subplot(gs[0, col])
        style_ax(ax)
        ax.axvspan(-0.10, 0.22, color="#F3E8FF", zorder=1)
        ax.axvline(0.0, color=PURPLE, linewidth=1.0, linestyle="--", zorder=2)

        sub = frames[ds][frames[ds]["statistic"] == "mean_f1_1_to_10"].set_index("mask")
        for idx, (m, _, role) in enumerate(SUBSETS):
            c = colors[idx]
            if m == 31:
                ax.plot(0.0, idx, marker="o", markersize=6.0, color=PURPLE, zorder=4)
                continue
            est = sub.loc[m, "estimate"]
            lo = sub.loc[m, "lower"]
            hi = sub.loc[m, "upper"]
            if est < f1_floor:
                ax.plot(f1_floor + 0.045, idx, marker="<", markersize=5.5, color=c, zorder=4)
                ax.text(
                    f1_floor + 0.10,
                    idx,
                    f"\u2212{abs(est):.1f}",
                    va="center",
                    ha="left",
                    fontsize=8.4,
                    color=INK,
                )
            else:
                ax.plot([max(f1_floor, lo), hi], [idx, idx], color=c, linewidth=1.4, zorder=3)
                ax.plot(est, idx, marker="o", markersize=5.2, color=c, zorder=4)

        ax.set_xlim(f1_floor, 0.22)
        ax.set_xticks([-2.0, -1.0, 0.0])
        ax.set_yticks(y_pos)
        if col == 0:
            ax.set_yticklabels(labels)
            for idx, (_, _, role) in enumerate(SUBSETS):
                if role in ("full", "compact"):
                    ax.get_yticklabels()[idx].set_fontweight("bold")
                    ax.get_yticklabels()[idx].set_color(row_color(role))
        else:
            ax.set_yticklabels([])
        ax.set_ylim(len(SUBSETS) - 0.45, -0.55)
        ax.set_title(ds, fontsize=11.0, color=INK, pad=6)
        for sep in (0.5, 3.5, 6.5):
            ax.axhline(sep, color="#ECEFF3", linewidth=0.7, zorder=1)

    fig.axes[1].set_xlabel(
        "Masked F1 relative to all five teachers (percentage points)",
        fontsize=10.2,
        color=INK,
        labelpad=5,
    )

    mae_ceil = 0.046
    for col, ds in enumerate(DATASETS):
        ax = fig.add_subplot(gs[1, col])
        style_ax(ax)
        ax.axvspan(-0.003, 0.005, color="#F3E8FF", zorder=1)
        ax.axvline(0.0, color=PURPLE, linewidth=1.0, linestyle="--", zorder=2)

        sub = frames[ds][frames[ds]["statistic"] == "log_error"].set_index("mask")
        for idx, (m, _, role) in enumerate(SUBSETS):
            c = colors[idx]
            if m == 31:
                ax.plot(0.0, idx, marker="o", markersize=6.0, color=PURPLE, zorder=4)
                continue
            est = sub.loc[m, "estimate"]
            lo = sub.loc[m, "lower"]
            hi = sub.loc[m, "upper"]
            if est > mae_ceil:
                ax.plot(mae_ceil - 0.001, idx, marker=">", markersize=5.5, color=c, zorder=4)
                ax.text(
                    mae_ceil - 0.0022,
                    idx,
                    f"+{est:.2f}",
                    va="center",
                    ha="right",
                    fontsize=8.4,
                    color=INK,
                )
            else:
                ax.plot([lo, min(mae_ceil, hi)], [idx, idx], color=c, linewidth=1.4, zorder=3)
                ax.plot(est, idx, marker="o", markersize=5.2, color=c, zorder=4)

        ax.set_xlim(-0.003, mae_ceil)
        ax.set_xticks([0.00, 0.02, 0.04])
        ax.set_yticks(y_pos)
        if col == 0:
            ax.set_yticklabels(labels)
            for idx, (_, _, role) in enumerate(SUBSETS):
                if role in ("full", "compact"):
                    ax.get_yticklabels()[idx].set_fontweight("bold")
                    ax.get_yticklabels()[idx].set_color(row_color(role))
        else:
            ax.set_yticklabels([])
        ax.set_ylim(len(SUBSETS) - 0.45, -0.55)
        for sep in (0.5, 3.5, 6.5):
            ax.axhline(sep, color="#ECEFF3", linewidth=0.7, zorder=1)

    fig.axes[4].set_xlabel(
        "Change in log(1 + count) MAE relative to all five teachers (lower is better)",
        fontsize=10.2,
        color=INK,
        labelpad=5,
    )

    pos_r0 = gs[0, 3].get_position(fig)
    pos_r1 = gs[1, 3].get_position(fig)
    ax_tr = fig.add_axes([pos_r0.x0 + 0.035, pos_r0.y0, pos_r0.width - 0.035, pos_r0.height])
    ax_in = fig.add_axes([pos_r1.x0 + 0.035, pos_r1.y0, pos_r1.width - 0.035, pos_r1.height])

    inventory = pd.read_csv(args.root / "external/inventory.csv")
    lupus = inventory[inventory["protocol"] == "scale"].sort_values("cells")
    cells = lupus["cells"].tolist()
    if cells != [25000, 50000, 100000, 200000] or not lupus["genes"].eq(2000).all():
        raise ValueError("Expected the four 2,000-gene lupus benchmarks")
    cells_k = lupus["cells"] / 1000
    timings = ext_rt.pivot(index="unit", columns="subset_mask", values="minutes")
    tr_31, tr_27 = timings.loc[lupus["unit"], [31, 27]].to_numpy().T
    totals = pd.read_csv(args.scale_csv)
    completed = totals[totals["steps"] == totals["completed"]]
    inductive = completed.pivot(index="cells", columns="variant", values="wall_minutes_sum")
    in_with_magic, in_no_magic = inductive.loc[cells, ["Safe Fusion", "Safe Fusion without MAGIC teacher"]].to_numpy().T
    if not np.isfinite([tr_31, tr_27, in_with_magic, in_no_magic]).all():
        raise ValueError("Incomplete lupus runtime measurements")

    style_ax(ax_tr)
    ax_tr.grid(axis="x", visible=False)
    ax_tr.grid(axis="y", color="#EDEDED", linewidth=0.6, zorder=0)
    ax_tr.tick_params(axis="y", labelsize=9.5, colors=MUTED, length=3)
    ax_tr.tick_params(axis="x", labelsize=9.2, colors=INK, length=3)
    ax_tr.plot(cells_k, tr_31, color=PURPLE, linewidth=1.8, marker="o", markersize=4.8, label="All 5 teachers")
    ax_tr.plot(
        cells_k, tr_27, color=BLUE, linewidth=1.8, marker="o", markersize=4.8, linestyle="--", label="Safe Fusion-4"
    )
    ax_tr.set_xlim(12, 214)
    ax_tr.set_xticks([25, 50, 100, 200])
    ax_tr.set_ylim(0, 140)
    ax_tr.set_yticks([0, 60, 120])
    ax_tr.set_ylabel("Minutes", fontsize=9.8, color=INK)
    ax_tr.set_title("Transductive runtime (2k genes)", fontsize=10.5, color=INK, pad=6)
    ax_tr.legend(loc="upper left", frameon=False, fontsize=8.8, handlelength=1.6, labelcolor=INK)

    style_ax(ax_in)
    ax_in.grid(axis="x", visible=False)
    ax_in.grid(axis="y", color="#EDEDED", linewidth=0.6, zorder=0)
    ax_in.tick_params(axis="y", labelsize=9.5, colors=MUTED, length=3)
    ax_in.tick_params(axis="x", labelsize=9.2, colors=INK, length=3)
    ax_in.plot(cells_k, in_with_magic, color=PURPLE, linewidth=1.8, marker="o", markersize=4.8, label="All 5 teachers")
    ax_in.plot(
        cells_k,
        in_no_magic,
        color=BLUE,
        linewidth=1.8,
        marker="o",
        markersize=4.8,
        linestyle="--",
        label="Without MAGIC",
    )
    ax_in.set_xlim(12, 214)
    ax_in.set_xticks([25, 50, 100, 200])
    ax_in.set_ylim(0, 560)
    ax_in.set_yticks([0, 250, 500])
    ax_in.set_ylabel("Minutes", fontsize=9.8, color=INK)
    ax_in.set_xlabel("Lupus blood cells (thousands)", fontsize=10.0, color=INK, labelpad=5)
    ax_in.set_title("Inductive runtime (2k genes)", fontsize=10.5, color=INK, pad=6)
    ax_in.legend(loc="upper left", frameon=False, fontsize=8.8, handlelength=1.6, labelcolor=INK)

    legend_handles = [
        Patch(facecolor=PURPLE, label="All 5 teachers (reference = 0)"),
        Patch(facecolor=BLUE, label="Highlighted subsets (3 or 4 teachers)"),
        Patch(facecolor=SLATE, label="Other subsets (95% CI)"),
        Patch(facecolor="#F3E8FF", edgecolor="#D8B4FE", label="Within 0.10 F1 points / 0.005 MAE"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.985),
        ncol=4,
        frameon=False,
        fontsize=9.6,
        columnspacing=1.1,
        handlelength=1.2,
        handletextpad=0.4,
        labelcolor=INK,
    )

    for out_folder in (args.root / "figures", args.output_dir):
        out_folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_folder / "accuracy_vs_cost.pdf", bbox_inches="tight", pad_inches=0.05)
        fig.savefig(
            out_folder / "accuracy_vs_cost.png",
            dpi=300,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.05,
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
