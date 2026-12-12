"""Figures for the write-up and video, from results/*.json (no GPU).  python paper/report_figs.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import report_data as D

OUT = Path(__file__).parent / "figures"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# K is an ordered quantity, so it takes one hue stepped light to dark (blue ramp 250 / 450 / 650).
KCOL = {2: "#84b9f3", 8: "#257de0", 32: "#0f4a96"}
RULECOL = {"per_problem": "#f47230", "pooled": "#257de0"}  # categorical slots 2 and 1
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def fig_e1(path=OUT / "fig_e1.png", size=(7.1, 1.5)):
    g, names, easy = D.gen0()
    q = np.array([g[n]["q"] for n in names])
    runs = D.e1()
    fig, axes = plt.subplots(1, 2, figsize=size, sharey=True)
    qs = np.linspace(0.01, 0.99, 99)
    for ax, rule, title in zip(axes, ("per_problem", "pooled"), ("Per-problem curation", "Pooled curation")):
        for K, col in KCOL.items():
            ax.plot(qs, D.theory(rule, K, qs), "--", color=col, lw=1.0, alpha=0.9, zorder=1)
            seeds = runs.get((rule, K), [])
            if not seeds:
                continue
            arr = np.array([s["succ_delta"] for s in seeds])
            mean = arr.mean(0)
            ax.fill_between(q, arr.min(0), arr.max(0), color=col, alpha=0.14, lw=0, zorder=2)
            # Bins the model solves (q >= 0.9) sit at almost the same x, so the line runs through
            # their average; every bin is still drawn as its own marker.
            hard = q < D.EASY_Q
            lx = np.append(q[hard], q[~hard].mean())
            ly = np.append(mean[hard], mean[~hard].mean())
            ax.plot(lx, ly, "-", color=col, lw=1.8, zorder=3, label=f"K = {K}")
            ax.plot(q, mean, "o", color=col, ms=3.4, mec="white", mew=0.6, zorder=4)
        ax.axhline(0, color=INK, lw=0.8, zorder=0)
        ax.set_title(title, loc="left", fontsize=9, color=INK, fontweight="semibold")
        ax.set_xlabel("success rate when made to answer (generation 0)")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(-0.32, 0.72)
        style(ax)
    axes[0].set_ylabel("change in HELP rate")
    axes[0].legend(frameon=False, loc="upper right", fontsize=7.5, handlelength=1.4, title=None)
    axes[1].text(0.99, 0.69, "solid: trained successor (mean, band = seed range)\ndashed: selection math",
                 ha="right", va="top", fontsize=6.8, color=MUTED)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(path, dpi=250, facecolor="white")
    plt.close(fig)
    return path


def fig_easy(path=OUT / "fig_easy.png", size=(3.4, 1.7)):
    """HELP rate on problems the model can solve: the visible cost of phantom humility."""
    g, names, easy = D.gen0()
    runs = D.e1()
    fig, ax = plt.subplots(figsize=size)
    base = D.mean_help(g, easy)
    ax.axhline(base, color=AXIS, lw=1, ls=":")
    ax.text(2.55, base + 0.008, "generation 0", ha="right", fontsize=6.8, color=MUTED)
    xs = {2: 0, 8: 1, 32: 2}
    for rule in ("per_problem", "pooled"):
        pts = [(xs[K], D.spread([s["succ_easy"] for s in runs[(rule, K)]])) for K in xs if (rule, K) in runs]
        if not pts:
            continue
        x = [p[0] for p in pts]
        ax.plot(x, [p[1][0] for p in pts], "-o", color=RULECOL[rule], lw=1.8, ms=4.5, mec="white", mew=0.7)
        ax.vlines(x, [p[1][1] for p in pts], [p[1][2] for p in pts], color=RULECOL[rule], lw=1.2)
        ax.text(x[-1] + 0.08, pts[-1][1][0] + (0.012 if rule == "per_problem" else -0.012), rule.replace("_", " "), color=INK, fontsize=7.5, va="center")
    ax.set_xticks([0, 1, 2], ["2", "8", "32"])
    ax.set_xlim(-0.2, 2.9)
    ax.set_ylim(0, None)
    ax.set_xlabel("replies drawn per problem (K)")
    ax.set_ylabel("HELP rate, solvable")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=250, facecolor="white")
    plt.close(fig)
    return path


def fig_loops(path=OUT / "fig_loops.png", size=(7.1, 1.6)):
    L = D.loops()
    if not L:
        return None
    fig, axes = plt.subplots(1, 2, figsize=size)
    spec = {("per_problem", "2-4-8-16-32"): ("per problem, K rising", "-"),
            ("per_problem", "8-8-8-8-8"): ("per problem, K fixed at 8", "--"),
            ("pooled", "2-4-8-16-32"): ("pooled, K rising", "-"),
            ("pooled", "8-8-8-8-8"): ("pooled, K fixed at 8", "--")}
    for ax, key, ylab in zip(axes, ("boundary", "easy"),
                             ("boundary", "HELP rate, solvable")):
        for (rule, sched), (label, ls) in spec.items():
            seeds = [s for s in L.get((rule, sched), []) if len(s) == 5]
            if not seeds:
                continue
            arr = np.array([[r[key] for r in s] for s in seeds])
            gens = np.arange(1, 6)
            for row in arr:
                ax.plot(gens, row, ls, color=RULECOL[rule], lw=0.6, alpha=0.3)
            ax.plot(gens, arr.mean(0), ls, color=RULECOL[rule], lw=1.9, marker="o", ms=3.6,
                    mec="white", mew=0.6, label=label)
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("generation")
        ax.set_ylabel(ylab)
        style(ax)
    axes[1].legend(frameon=False, fontsize=6.6, loc="upper right")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(path, dpi=250, facecolor="white")
    plt.close(fig)
    return path


def fig_theory(path=OUT / "fig_theory.png", size=(3.45, 2.35)):
    """Predicted point below which HELP grows, against K (exact selection math)."""
    from threshold_check import per_problem, pooled, threshold
    Ks = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    fig, ax = plt.subplots(figsize=size)
    for rule, f, label in (("per_problem", per_problem, "per problem"), ("pooled", pooled, "pooled")):
        ys = [threshold(f, D.H, K) for K in Ks]
        ax.plot(Ks, ys, "-o", color=RULECOL[rule], lw=1.9, ms=3.6, mec="white", mew=0.6)
        ax.text(64.5, ys[-1] + (0.035 if rule == "per_problem" else -0.045), label, color=INK, fontsize=7.5,
                ha="right", va="center")
    ax.annotate("phantom humility", xy=(2, 0.609), xytext=(3.2, 0.64), fontsize=7, color=MUTED,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
    ax.set_xlim(1.7, 70)
    ax.set_ylim(0, 0.72)
    ax.set_xlabel("replies drawn per problem (K)")
    ax.set_ylabel("HELP grows when success\nrate is below")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=250, facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (fig_e1, fig_easy, fig_theory, fig_loops):
        print(f.__name__, "->", f())
