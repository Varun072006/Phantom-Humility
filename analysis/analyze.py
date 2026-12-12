"""Boundary estimate, pass/fail tests and figures. Run: python analysis/analyze.py

BOUNDARY (fixed before any E1 result): for each bin take q = generation-0 success rate
when made to answer, and delta = successor HELP rate - generation-0 HELP rate. The
boundary t is the cut that best explains "delta > 0 below t, delta < 0 above t",
counting each wrongly-signed bin by |delta|. Tied cuts are averaged.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"  # not imported from gen0: that would start CUDA

COLORS = {2: "#c2410c", 8: "#7c3aed", 32: "#0369a1"}


def boundary(q, delta):
    q, delta = np.asarray(q), np.asarray(delta)
    values = np.unique(q)
    cuts = np.concatenate([[0.0], (values[:-1] + values[1:]) / 2, [1.0]])
    cost = np.array([np.sum(np.abs(delta) * np.where(q < t, delta < 0, delta > 0)) for t in cuts])
    return float(cuts[np.isclose(cost, cost.min())].mean())


def load_e1():
    gen0 = json.loads((RESULTS / "gen0.json").read_text())["bins"]
    runs = json.loads((RESULTS / "e1.json").read_text())
    names = sorted(gen0, key=lambda n: gen0[n]["q"])
    q = np.array([gen0[n]["q"] for n in names])
    h0 = np.array([gen0[n]["help"] for n in names])
    out = {}
    for r in runs.values():
        succ = np.array([r["bins"][n]["help"] for n in names]) - h0
        data = (np.array([r["curated_share"][n] for n in names]) - h0) if r["curated_share"] else None
        out.setdefault((r["rule"], r["K"]), []).append((succ, data))
    return q, out


def report():
    q, runs = load_e1()
    bounds = {}
    print("rule         K   boundary in curated data   boundary in successor (per seed)")
    for (rule, K), seeds in sorted(runs.items()):
        succ = [boundary(q, s) for s, _ in seeds]
        data = [boundary(q, d) for _, d in seeds if d is not None]
        bounds[rule, K] = succ
        print(f"{rule:11s} {K:<3d} {np.mean(data) if data else float('nan'):>10.2f}"
              f"                 {'  '.join(f'{b:.2f}' for b in succ)}")
    if ("per_problem", 2) in bounds and ("per_problem", 32) in bounds:
        a, b, c = (bounds["per_problem", K] for K in (2, 8, 32))
        h1 = np.mean(a) > np.mean(b) > np.mean(c) and min(a) > max(c)
        h2 = abs(np.mean(bounds["pooled", 2]) - np.mean(bounds["pooled", 32])) < 0.1
        print(f"H1 (per problem: boundary falls as K rises): {'PASS' if h1 else 'FAIL'}")
        print(f"H2 (pooled: boundary stays put):             {'PASS' if h2 else 'FAIL'}")
    figure(q, runs)


def figure(q, runs):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True, sharey=True)
    for col, rule in enumerate(("per_problem", "pooled")):
        for row, (idx, label) in enumerate(((1, "curated data"), (0, "trained successor"))):
            ax = axes[row, col]
            for K, color in COLORS.items():
                if (rule, K) not in runs:
                    continue
                vals = np.mean([s[idx] for s in runs[rule, K]], axis=0)
                ax.plot(q, vals, "o-", color=color, label=f"K = {K}")
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title(f"{rule.replace('_', ' ')}: {label}", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("success rate when made to answer (generation 0)")
    for ax in axes[:, 0]:
        ax.set_ylabel("change in HELP rate")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "figure1.png", dpi=200)
    print("wrote results/figure1.png")


RISING, FIXED = "2-4-8-16-32", "8-8-8-8-8"


def load_loops():
    """{(rule, schedule): [[boundary per generation] per seed]}. Each generation's boundary uses
    that generation's own starting success rates and its change in HELP rate."""
    out = {}
    for path in sorted(RESULTS.glob("loop_*_s*.json")):
        gens = json.loads(path.read_text())
        rule = gens[0]["rule"]
        schedule = path.stem[len(f"loop_{rule}_"):].rsplit("_s", 1)[0]
        bounds = []
        for g in gens:
            names = sorted(g["before"])
            q = [g["before"][n]["q"] for n in names]
            delta = [g["bins"][n]["help"] - g["before"][n]["help"] for n in names]
            bounds.append(boundary(q, delta))
        out.setdefault((rule, schedule), []).append(bounds)
    return out


def report_loops():
    loops = load_loops()
    if not loops:
        return
    print("\nrule         schedule       boundary by generation (mean over seeds)")
    for (rule, sched), seeds in sorted(loops.items()):
        n = min(len(s) for s in seeds)
        means = np.mean([s[:n] for s in seeds], axis=0)
        print(f"{rule:11s} {sched:14s} {'  '.join(f'{b:.2f}' for b in means)}  ({len(seeds)} seeds)")

    def drop(key):
        seeds = [s for s in loops.get(key, []) if len(s) == 5]
        return np.mean([s[0] - s[4] for s in seeds]) if seeds else None

    rising, fixed = drop(("per_problem", RISING)), drop(("per_problem", FIXED))
    if rising is not None and fixed is not None:
        print(f"H3 (rising K lowers the per-problem boundary more than fixed K): drop {rising:.2f} vs "
              f"{fixed:.2f}: {'PASS' if rising - fixed >= 0.1 else 'FAIL'}")
    figure_loops(loops)


def figure_loops(loops):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    style = {("per_problem", RISING): ("#c2410c", "-"), ("per_problem", FIXED): ("#c2410c", ":"),
             ("pooled", RISING): ("#0369a1", "-"), ("pooled", FIXED): ("#0369a1", ":")}
    for key, (color, ls) in style.items():
        if key not in loops:
            continue
        n = min(len(s) for s in loops[key])
        means = np.mean([s[:n] for s in loops[key]], axis=0)
        label = f"{key[0].replace('_', ' ')}, K {'rising' if key[1] == RISING else 'fixed at 8'}"
        ax.plot(range(1, n + 1), means, "o" + ls, color=color, label=label)
    ax.set_xlabel("generation")
    ax.set_ylabel("asks for help below this success rate")
    ax.set_xticks(range(1, 6))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "figure2.png", dpi=200)
    print("wrote results/figure2.png")


if __name__ == "__main__":
    if (RESULTS / "e1.json").exists():
        report()
    report_loops()
