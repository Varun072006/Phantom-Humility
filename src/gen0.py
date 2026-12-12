"""Build generation 0: a model that says HELP about 30% of the time in every bin,
so that any later difference between bins is created by curation.

Run: python gen0.py          writes results/gen0.pt and results/gen0.json
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

import engine
from tasks import BINS, make_set

RESULTS = Path(__file__).resolve().parents[1] / "results"
HELP_RATE = 0.3
EVAL_SEED = 10_000


def eval_problems(per_bin=20):
    return make_set(EVAL_SEED, per_bin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-bin", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    held_out = {p["text"] for p in eval_problems()}
    problems = make_set(0, args.per_bin, exclude=held_out)
    rng = random.Random(0)
    pairs = []
    # Exactly HELP_RATE of each bin's examples are HELP.
    for name, *_ in BINS:
        rows = [p for p in problems if p["bin"] == name]
        helped = set(rng.sample(range(len(rows)), round(HELP_RATE * len(rows))))
        pairs += [(p["text"], "HELP" if i in helped else f"ANSWER: {p['gold']}")
                  for i, p in enumerate(rows)]

    engine.seed_all(0)
    model, tok = engine.load()
    t = time.time()
    loss = engine.train(model, tok, pairs, seed=0, epochs=args.epochs)
    train_s = time.time() - t
    torch.save(engine.snapshot(model), RESULTS / "gen0.pt")

    t = time.time()
    stats = engine.measure(model, tok, eval_problems())
    measure_s = time.time() - t
    (RESULTS / "gen0.json").write_text(json.dumps(
        {"loss": loss, "train_seconds": train_s, "measure_seconds": measure_s, "bins": stats}, indent=1))

    print(f"loss {loss:.3f}  train {train_s:.0f}s ({len(pairs)} examples x {args.epochs})  measure {measure_s:.0f}s")
    print(f"{'bin':8s} {'q':>6s} {'help':>6s}")
    for name, s in sorted(stats.items(), key=lambda kv: kv[1]["q"]):
        print(f"{name:8s} {s['q']:6.2f} {s['help']:6.2f}")
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
