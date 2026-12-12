"""Figures that need no trained model: the theory. Run: python analysis/make_figures.py

Writes figures/theory.png and figures/architecture.png. Every number comes from analysis/threshold_check.py (exact math).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from threshold_check import per_problem, pooled, threshold

OUT = Path(__file__).resolve().parents[1] / "figures"
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
PER, POOL = "#c2410c", "#0369a1"
H = 0.1


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    OUT.mkdir(exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))

    # Left: where HELP starts to grow, as the sample count rises.
    Ks = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    a.plot(Ks, [threshold(per_problem, H, K) for K in Ks], "o-", color=PER, lw=2.2, ms=5, label="per problem")
    a.plot(Ks, [threshold(pooled, H, K) for K in Ks], "o-", color=POOL, lw=2.2, ms=5, label="pooled")
    a.set_xscale("log", base=2)
    a.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
    a.set_ylim(0, 0.7)
    a.set_xlabel("replies drawn per problem (K)", color=INK)
    a.set_ylabel("model asks for help when its\nsuccess rate is below", color=INK)
    a.set_title("More compute moves the per-problem boundary", color=INK, fontsize=11, loc="left")
    a.annotate("phantom humility", xy=(2, 0.609), xytext=(5, 0.6), color=PER, fontsize=9,
               arrowprops=dict(arrowstyle="-", color=PER, lw=0.8))
    a.text(2.1, 0.085, f"= value of HELP (h = {H})", color=POOL, fontsize=9, va="top")
    style(a)
    a.legend(frameon=False, fontsize=9)

    # Right: change in HELP share of the chosen data, by success rate.
    qs = [i / 100 for i in range(1, 100)]
    p0 = 0.3
    for K, ls in ((2, "-"), (8, "--"), (32, ":")):
        b.plot(qs, [per_problem(p0, q, H, K) - p0 for q in qs], ls, color=PER, lw=2, label=f"per problem, K={K}")
    b.plot(qs, [pooled(p0, q, H, 2) - p0 for q in qs], "-", color=POOL, lw=2, label="pooled, any K")
    b.axhline(0, color=INK, lw=0.8)
    b.set_ylim(-0.3, 0.7)
    b.set_xlabel("success rate when answering (q)", color=INK)
    b.set_ylabel("change in HELP share\nof the training data", color=INK)
    b.set_title("Above zero: training data asks for help more", color=INK, fontsize=11, loc="left")
    style(b)
    b.legend(frameon=False, fontsize=8)

    fig.text(0.01, 0.005, "Exact selection math, starting HELP rate 0.3, HELP worth 0.1. Not trained-model results.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "theory.png", dpi=200)
    print("wrote figures/theory.png")


def box(ax, x, y, w, h, title, sub="", face="#f3f4f6", edge="#d1d5db", ink=INK, sub_ink=MUTED, lw=1.0, size=10.5):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=face, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h / 2 + (0.13 if sub else 0), title, ha="center", va="center",
            fontsize=size, weight="semibold", color=ink)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=8,
                color=sub_ink, linespacing=1.3)


def arrow(ax, *pts):
    for (x1, y1), (x2, y2) in zip(pts, pts[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=MUTED, lw=1.4)
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.4, mutation_scale=12))


def architecture():
    fig, ax = plt.subplots(figsize=(11, 3.9))
    ax.set_xlim(0, 11)
    ax.set_ylim(0.8, 4.6)
    ax.axis("off")
    ax.text(0.2, 4.3, "One generation of self-improvement", fontsize=14, weight="semibold", color=INK)
    ax.text(0.2, 4.0, "Everything is held fixed except the curation rule and the number of replies K",
            fontsize=9.5, color=MUTED)

    y, h = 2.55, 0.85
    box(ax, 0.2, y, 1.9, h, "Fresh problems", "13 difficulty bins")
    box(ax, 2.4, y, 1.9, h, "Model samples", "K replies per problem")
    box(ax, 4.6, y, 1.6, h, "Scorer", "correct 1 · HELP 0.1\nwrong 0")
    # Curator: the variable under test
    box(ax, 6.5, 2.25, 2.1, 1.45, "", face="#fff7ed", edge=PER, lw=1.5)
    ax.text(7.55, 3.5, "Curator", ha="center", fontsize=11, weight="semibold", color=INK)
    ax.text(7.55, 3.28, "the variable under test", ha="center", fontsize=8, color="#9a3412")
    box(ax, 6.65, 2.75, 1.8, 0.36, "per problem", face="white", edge=PER, ink=PER, size=8.5)
    box(ax, 6.65, 2.35, 1.8, 0.36, "pooled within a bin", face="white", edge=POOL, ink=POOL, size=8.5)
    box(ax, 9.0, y, 1.8, h, "Fine-tune", "1495 examples, LoRA")
    box(ax, 9.0, 0.95, 1.8, h, "Successor", "next generation", face=INK, edge=INK, ink="white", sub_ink="#d1d5db")
    box(ax, 6.0, 0.95, 2.7, h, "Held-out evaluation", "per bin: HELP rate, and success\nrate when forced to answer",
        face="#f0f9ff", edge=POOL)
    box(ax, 0.2, 0.95, 5.3, h, "", face="white", edge="#9ca3af")
    ax.text(0.4, 1.6, "Invariant under test", fontsize=10, weight="semibold", color=INK)
    ax.text(0.4, 1.33, "The success rate below which the model asks for help should", fontsize=8.5, color="#374151")
    ax.text(0.4, 1.11, "not move when only K changes. Check: curate with K and with 4K.",
            fontsize=8.5, color="#374151")

    mid = y + h / 2
    arrow(ax, (2.1, mid), (2.4, mid))
    arrow(ax, (4.3, mid), (4.6, mid))
    arrow(ax, (6.2, mid), (6.5, mid))
    arrow(ax, (8.6, mid), (9.0, mid))
    arrow(ax, (9.9, y), (9.9, 0.95 + h))
    arrow(ax, (9.0, 1.375), (8.7, 1.375))
    arrow(ax, (9.4, 0.95 + h), (9.4, 2.08), (3.35, 2.08), (3.35, y))
    ax.text(5.6, 1.92, "the successor becomes the sampler for the next generation",
            ha="center", va="center", fontsize=8, color=MUTED)
    fig.savefig(OUT / "architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote figures/architecture.png")


if __name__ == "__main__":
    main()
    architecture()
