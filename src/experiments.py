"""The experiments. Every finished unit is saved at once, and a rerun skips what exists.

  python experiments.py e1                    one generation: rules x K x seeds, plus controls
  python experiments.py loop --schedule 2,4,8,16,32     E2: rising sample budget
  python experiments.py loop --schedule 8,8,8,8,8       E3: fixed budget
"""
import argparse
import json
import random
import time

import torch

import engine
from curate import curate, curated_help_share
from gen0 import RESULTS, eval_problems
from tasks import BINS, make_set

H = 0.1                  # value of HELP (correct = 1, wrong = 0)
N_TRAIN = 1495           # curated examples per successor: 115 for each of the 13 bins
POOL_PER_BIN = 46        # about 600 fresh problems per generation
RULES = ("per_problem", "pooled")


def pool_problems(seed):
    return make_set(1000 + seed, POOL_PER_BIN, exclude={p["text"] for p in eval_problems()})


def draw(model, tok, problems, K, seed):
    engine.seed_all(seed)
    return engine.labelled(problems, engine.sample(model, tok, problems, K))


def shares_by_bin(problems, samples, rule):
    """HELP share of the curated data in each bin: what a perfect imitator would learn."""
    out = {}
    for name, *_ in BINS:
        rows = [s for p, s in zip(problems, samples) if p["bin"] == name]
        out[name] = curated_help_share(rows, H, rule)
    return out


def unfiltered(samples, groups, n, seed):
    """Control without selection: random replies, the same number per bin."""
    rng = random.Random(seed)
    names = sorted(set(groups))
    out = []
    for name in names:
        idx = [i for i, g in enumerate(groups) if g == name]
        for _ in range(n // len(names)):
            i = rng.choice(idx)
            out.append((i, rng.choice(samples[i])[1].strip()))
    rng.shuffle(out)
    return out


def fit_and_measure(model, tok, problems, picked, seed, need_q=True):
    pairs = [(problems[i]["text"], reply) for i, reply in picked]
    t = time.time()
    loss = engine.train(model, tok, pairs, seed=seed)
    # E1 compares HELP rates against generation-0 success rates, so successors there skip q.
    stats = engine.measure(model, tok, eval_problems(), seed=seed, M_forced=16 if need_q else 0)
    return {"loss": loss, "seconds": time.time() - t, "bins": stats,
            "train_help_share": sum(r == "HELP" for _, r in pairs) / len(pairs)}


def save(path, data):
    path.write_text(json.dumps(data, indent=1))


def e1(model, tok, gen0, seeds, Ks):
    path = RESULTS / "e1.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    for seed in seeds:
        conditions = [(rule, K) for K in Ks for rule in RULES] + [("unfiltered", max(Ks))]
        todo = [(r, K) for r, K in conditions if f"{r}|{K}|{seed}" not in done]
        if not todo:
            continue
        engine.restore(model, gen0)
        problems = pool_problems(seed)
        groups = [p["bin"] for p in problems]
        pool = draw(model, tok, problems, max(Ks), seed)   # drawn once; smaller K are prefixes
        for rule, K in todo:
            sub = [s[:K] for s in pool]
            engine.restore(model, gen0)
            if rule == "unfiltered":
                picked, curated = unfiltered(sub, groups, N_TRAIN, seed), None
            else:
                picked = curate(sub, H, rule, N_TRAIN, seed, groups)
                curated = shares_by_bin(problems, sub, rule)
            res = fit_and_measure(model, tok, problems, picked, seed, need_q=False)
            res.update(rule=rule, K=K, seed=seed, h=H, curated_share=curated)
            done[f"{rule}|{K}|{seed}"] = res
            save(path, done)
            print(f"e1 seed={seed} {rule:11s} K={K:<3d} train HELP share {res['train_help_share']:.3f} "
                  f"({res['seconds']:.0f}s)", flush=True)


def loop(model, tok, gen0, seeds, schedule):
    tag = "-".join(map(str, schedule))
    for seed in seeds:
        for rule in RULES:
            path = RESULTS / f"loop_{rule}_{tag}_s{seed}.json"
            ckpt = RESULTS / f"loop_{rule}_{tag}_s{seed}.pt"
            gens = json.loads(path.read_text()) if path.exists() else []
            if len(gens) == len(schedule):
                continue
            engine.restore(model, torch.load(ckpt) if gens else gen0)
            for g in range(len(gens), len(schedule)):
                K = schedule[g]
                problems = pool_problems(100 * (seed + 1) + g)
                groups = [p["bin"] for p in problems]
                # The model is unchanged since the last generation's final measurement.
                before = gens[-1]["bins"] if gens else engine.measure(model, tok, eval_problems(), seed=seed)
                pool = draw(model, tok, problems, K, 100 * (seed + 1) + g)
                picked = curate(pool, H, rule, N_TRAIN, seed + g, groups)
                res = fit_and_measure(model, tok, problems, picked, seed + g)
                res.update(rule=rule, K=K, seed=seed, h=H, generation=g + 1, before=before,
                           curated_share=shares_by_bin(problems, pool, rule))
                gens.append(res)
                torch.save(engine.snapshot(model), ckpt)
                save(path, gens)
                print(f"loop seed={seed} {rule:11s} gen={g + 1} K={K:<3d} "
                      f"train HELP share {res['train_help_share']:.3f} ({res['seconds']:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["e1", "loop"])
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--ks", default="2,8,32")
    ap.add_argument("--schedule", default="2,4,8,16,32")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    gen0 = torch.load(RESULTS / "gen0.pt")
    model, tok = engine.load()
    if args.which == "e1":
        e1(model, tok, gen0, seeds, [int(x) for x in args.ks.split(",")])
    else:
        loop(model, tok, gen0, seeds, [int(x) for x in args.schedule.split(",")])


if __name__ == "__main__":
    main()
