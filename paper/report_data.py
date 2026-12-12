"""Numbers for the write-up and video, computed from results/*.json. Never imports torch."""
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from analyze import boundary
from threshold_check import per_problem as th_per_problem, pooled as th_pooled

RESULTS = Path(__file__).resolve().parents[1] / "results"
H = 0.1
EASY_Q = 0.9  # "easy" = generation-0 success rate (forced answer) at or above this


def gen0():
    bins = json.loads((RESULTS / "gen0.json").read_text())["bins"]
    names = sorted(bins, key=lambda n: bins[n]["q"])
    return bins, names, [n for n in names if bins[n]["q"] >= EASY_Q]


def mean_help(bins, names):
    return float(np.mean([bins[n]["help"] for n in names]))


def e1():
    """{(rule, K): [per-seed dict]}"""
    g, names, easy = gen0()
    path = RESULTS / "e1.json"
    runs = json.loads(path.read_text()) if path.exists() else {}
    out = {}
    q = [g[n]["q"] for n in names]
    for r in runs.values():
        d_succ = [r["bins"][n]["help"] - g[n]["help"] for n in names]
        rec = {"seed": r["seed"], "succ_delta": d_succ,
               "succ_boundary": boundary(q, d_succ),
               "succ_easy": mean_help(r["bins"], easy)}
        if r["curated_share"]:
            d_cur = [r["curated_share"][n] - g[n]["help"] for n in names]
            rec.update(cur_delta=d_cur, cur_boundary=boundary(q, d_cur),
                       cur_easy=float(np.mean([r["curated_share"][n] for n in easy])))
        out.setdefault((r["rule"], r["K"]), []).append(rec)
    return out


def loops():
    """{(rule, schedule): [per-seed list of per-generation dicts]}"""
    g, names, easy = gen0()
    out = {}
    for path in sorted(RESULTS.glob("loop_*_s*.json")):
        gens = json.loads(path.read_text())
        if not gens:
            continue
        rule = gens[0]["rule"]
        sched = path.stem[len(f"loop_{rule}_"):].rsplit("_s", 1)[0]
        rows = []
        for gen in gens:
            nm = sorted(gen["before"])
            q = [gen["before"][n]["q"] if gen["before"][n]["q"] is not None else g[n]["q"] for n in nm]
            d = [gen["bins"][n]["help"] - gen["before"][n]["help"] for n in nm]
            rows.append({"boundary": boundary(q, d), "easy": mean_help(gen["bins"], easy), "K": gen["K"]})
        out.setdefault((rule, sched), []).append(rows)
    return out


def theory(rule, K, qs, p0=0.33):
    f = th_per_problem if rule == "per_problem" else th_pooled
    return [f(p0, q, H, K) - p0 for q in qs]


def spread(vals):
    v = np.asarray(vals, float)
    return float(v.mean()), float(v.min()), float(v.max())
