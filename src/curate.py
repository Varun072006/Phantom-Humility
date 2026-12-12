"""The two ways of picking a successor's training data.

Input: for each problem, a list of K samples as (kind, reply) with kind in
{'help', 'correct', 'wrong'}. Score: correct 1, help h, wrong 0.

Both rules return exactly n (problem_index, reply) pairs, drawn with replacement.
They differ only in how a sample's weight is set:
  per_problem  weights are normalised inside each problem, so every problem that has
               any positive-score sample gets the same total weight
  pooled       weight is the score itself, pooled over problems

If `groups` (the difficulty bin of each problem) is given, every bin then gets the same
total weight under BOTH rules. Pooling is then within a bin, and the two rules differ
only in the HELP share inside a bin, not in how much training data each bin receives.
"""
import random


def score(kind, h):
    return 1.0 if kind == "correct" else h if kind == "help" else 0.0


def weights(samples, h, rule, groups=None):
    """List of (problem_index, kind, reply, weight)."""
    out = []
    for i, group in enumerate(samples):
        total = sum(score(k, h) for k, _ in group)
        if total <= 0:
            continue
        for kind, reply in group:
            s = score(kind, h)
            if s <= 0:
                continue
            if rule == "per_problem":
                w = s / total
            elif rule == "pooled":
                w = s
            else:
                raise ValueError(rule)
            out.append((i, kind, reply, w))
    if groups is not None:
        totals = {}
        for i, _, _, w in out:
            totals[groups[i]] = totals.get(groups[i], 0.0) + w
        out = [(i, k, r, w / totals[groups[i]]) for i, k, r, w in out]
    return out


def curate(samples, h, rule, n, seed, groups=None):
    """Systematic resampling: counts match the weights as closely as n allows."""
    items = weights(samples, h, rule, groups)
    if not items:
        raise ValueError("no sample has a positive score")
    rng = random.Random(seed)
    # Stratify: ordering by (kind, problem) keeps the HELP count of every region of the
    # problem list within one draw of its weight. Problems are listed bin by bin.
    rng.shuffle(items)
    items.sort(key=lambda it: (it[1], it[0]))
    total = sum(w for *_, w in items)
    step = total / n
    point = rng.random() * step
    out, running, j = [], 0.0, 0
    for i, kind, reply, w in items:
        running += w
        while j < n and point < running:
            out.append((i, "HELP" if kind == "help" else reply))
            point += step
            j += 1
    while len(out) < n:  # floating-point remainder
        out.append(out[-1])
    rng.shuffle(out)
    return out


def curated_help_share(samples, h, rule, groups=None):
    """Exact HELP share of the curated data, before resampling."""
    items = weights(samples, h, rule, groups)
    total = sum(w for *_, w in items)
    return sum(w for _, k, _, w in items if k == "help") / total if total else 0.0
