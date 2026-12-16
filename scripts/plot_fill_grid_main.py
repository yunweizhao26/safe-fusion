import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["pdf.fonttype"] = 42
from matplotlib.collections import Collection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import pandas as pd

METHODS = [
    ("detection", "Safe Fusion", "#7B2CBF", 2.8, 10, "-"),
    ("magic", "MAGIC", "#D55E00", 1.5, 6, "-"),
    ("scvi", "scVI", "#0072B2", 1.5, 7, "-"),
    ("alra_all_cells", "ALRA", "#E69F00", 1.5, 5, (0, (4, 1.6))),
    ("saver", "SAVER", "#CC79A7", 1.5, 4, "-"),
    ("dca", "DCA", "#009E73", 1.5, 4, "-"),
    ("scimpute", "scImpute", "#56B4E9", 1.5, 3, (0, (4, 1.6))),
    ("screcover", "scRecover", "#8C564B", 1.5, 3, "-"),
    ("enimpute", "EnImpute", "#4D4D4D", 1.5, 4, (0, (4, 1.6))),
]
IMPROVE = [
    ("colon", "Marker AUPRC", "Marker recovery, colon"),
    ("pancreas", "Marker AUPRC", "Marker recovery, pancreas"),
    ("zebrafish", "Dynamics", "Developmental dynamics, zebrafish"),
    ("norman_crispra", "Edge AUPRC", "Response edges, Norman"),
]
WORSEN = [
    ("colon", "Reference mapping F1", "Cell type mapping, colon"),
    ("pancreas", "Reference mapping F1", "Cell type mapping, pancreas"),
    ("zebrafish", "Stage error", "Stage prediction, zebrafish"),
]
TICKS = [0.25, 1, 3, 10, 30, 100]
FLOOR = -150
INK = "#2B2B2B"
MUTED = "#6B6B6B"


def panel(ax, data, dataset, endpoint, title):
    sub = data[(data.dataset == dataset) & (data.endpoint == endpoint)]
    ax.axhline(0, color="#8C8C8C", linewidth=1.0, zorder=1)
    ax.axvline(1, color="#9A9A9A", linewidth=0.9, linestyle=":", zorder=1)
    for key, label, color, width, z, style in METHODS:
        rows = sub[sub.method == key].sort_values("fill_pct")
        if rows.empty:
            continue
        if key == "detection":
            ax.fill_between(
                rows.fill_pct,
                rows.gap_ci_low_pct,
                rows.gap_ci_high_pct,
                color=color,
                alpha=0.14,
                linewidth=0,
                zorder=2,
            )
        ax.plot(
            rows.fill_pct,
            rows.gap_closed_pct,
            color=color,
            linewidth=width,
            zorder=z,
            linestyle=style,
            solid_joinstyle="round",
            dash_joinstyle="round",
        )
    shown = sub[sub.method.isin([m[0] for m in METHODS])]
    band = sub[sub.method == "detection"]
    low = min(shown.gap_closed_pct.min(), band.gap_ci_low_pct.min())
    high = max(shown.gap_closed_pct.max(), band.gap_ci_high_pct.max())
    bottom = max(low, FLOOR)
    ax.set_ylim(bottom - 0.06 * (high - bottom), high + 0.06 * (high - bottom))
    ax.set_xscale("log")
    ax.set_xticks(TICKS)
    ax.set_xticklabels([f"{t:g}" for t in TICKS])
    ax.minorticks_off()
    ax.set_xlim(0.22, 115)
    ax.set_title(title, fontsize=11.5, color=INK)
    ax.tick_params(labelsize=10.5, colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#BDBDBD")
    ax.grid(axis="y", color="#EDEDED", linewidth=0.6, zorder=0)


def opaque_on_white(fig):
    def blend(c):
        r, g, b, a = c
        return (a * r + 1 - a, a * g + 1 - a, a * b + 1 - a, 1.0) if 0 < a < 1 else tuple(c)

    for artist in fig.findobj():
        if isinstance(artist, Patch):
            face, edge = artist.get_facecolor(), artist.get_edgecolor()
            artist.set_alpha(None)
            artist.set_facecolor(blend(face))
            artist.set_edgecolor(blend(edge))
        elif isinstance(artist, Collection):
            faces, edges = artist.get_facecolors(), artist.get_edgecolors()
            artist.set_alpha(None)
            if len(faces):
                artist.set_facecolor([blend(c) for c in faces])
            if len(edges):
                artist.set_edgecolor([blend(c) for c in edges])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=[
            Path("artifacts/paper_evidence/transductive_analyses/published_downstream/fill_grid_published_long.csv"),
            Path(
                "artifacts/paper_evidence/transductive_analyses/published_downstream_allcells/fill_grid_allcells_long.csv"
            ),
        ],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/paper_evidence/figures/fill_grid_main.png"),
    )
    args = parser.parse_args()
    data = pd.concat([pd.read_csv(path) for path in args.data], ignore_index=True)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6))
    for ax, (dataset, endpoint, title) in zip(axes[0], IMPROVE):
        panel(ax, data, dataset, endpoint, title)
    for ax, (dataset, endpoint, title) in zip(axes[1, :3], WORSEN):
        panel(ax, data, dataset, endpoint, title)
    for ax in [*axes[1, :3], axes[0, 3]]:
        ax.set_xlabel("Fill fraction (%)", fontsize=11, color=INK)
    for row in range(2):
        axes[row, 0].set_ylabel("Error reduction vs. no imputation (%)", fontsize=9, color=INK)
    legend_ax = axes[1, 3]
    legend_ax.axis("off")
    handles = [
        Line2D(
            [0],
            [0],
            color=c,
            linewidth=w,
            linestyle=style,
        )
        for _, _, c, w, _, style in METHODS
    ]
    handles.append(Line2D([0], [0], color="#9A9A9A", linestyle=":", linewidth=0.9))
    labels = [label for _, label, *_ in METHODS] + ["1% default fill"]
    legend_ax.legend(
        handles,
        labels,
        loc="center left",
        frameon=False,
        fontsize=11,
        handlelength=2.8,
        labelcolor=INK,
    )
    fig.text(
        0.012,
        0.965,
        "Marker recovery, developmental dynamics and response edges",
        fontsize=12.5,
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
    )
    fig.text(
        0.012,
        0.5,
        "Cell type mapping and stage prediction",
        fontsize=12.5,
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3.2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=240, facecolor="white")
    fig.savefig(args.output.with_suffix(".pdf"), facecolor="white")
    opaque_on_white(fig)
    fig.savefig(args.output.with_suffix(".eps"), facecolor="white")


if __name__ == "__main__":
    main()
