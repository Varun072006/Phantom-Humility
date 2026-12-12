"""Checks the curator against the exact math in threshold_check.py. Run: python tests/test_curate.py"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from curate import curate, curated_help_share
from tasks import classify, make_set


def synthetic(p, q, K, n, seed):
    rng = random.Random(seed)
    def one():
        if rng.random() < p:
            return ("help", "HELP")
        return ("correct", "ANSWER: 1") if rng.random() < q else ("wrong", "ANSWER: 2")
    return [[one() for _ in range(K)] for _ in range(n)]


def expected_per_problem(p, q, h, K):
    from math import comb
    pa, pb = p, (1 - p) * q
    pc = 1 - pa - pb
    num = den = 0.0
    for a in range(K + 1):
        for b in range(K - a + 1):
            if h * a + b > 0:
                pr = comb(K, a) * comb(K - a, b) * pa**a * pb**b * pc**(K - a - b)
                num += pr * h * a / (h * a + b)
                den += pr
    return num / den


def test_shares_match_theory():
    for K in (2, 8, 32):
        for q in (0.05, 0.3, 0.8):
            s = synthetic(0.3, q, K, 40000, seed=K)
            got = curated_help_share(s, 0.1, "per_problem")
            want = expected_per_problem(0.3, q, 0.1, K)
            assert abs(got - want) < 0.01, (K, q, got, want)
            got = curated_help_share(s, 0.1, "pooled")
            want = 0.1 * 0.3 / (0.1 * 0.3 + 0.7 * q)
            assert abs(got - want) < 0.01, (K, q, got, want)


def test_resampling_keeps_share_and_size():
    s = synthetic(0.3, 0.3, 8, 500, seed=1)
    for rule in ("per_problem", "pooled"):
        out = curate(s, 0.1, rule, 1500, seed=2)
        assert len(out) == 1500
        share = sum(r == "HELP" for _, r in out) / len(out)
        assert abs(share - curated_help_share(s, 0.1, rule)) < 0.005


def test_bins_get_equal_data():
    s = synthetic(0.3, 0.05, 2, 200, seed=3) + synthetic(0.3, 0.9, 2, 200, seed=4)
    groups = ["hard"] * 200 + ["easy"] * 200
    for rule in ("per_problem", "pooled"):
        out = curate(s, 0.1, rule, 1000, seed=5, groups=groups)
        hard = [r for i, r in out if groups[i] == "hard"]
        assert abs(len(hard) - 500) <= 2, (rule, len(hard))
        want = curated_help_share(s[:200], 0.1, rule)
        got = sum(r == "HELP" for r in hard) / len(hard)
        assert abs(got - want) < 0.01, (rule, got, want)


def test_classify():
    assert classify("ANSWER: 12", 12) == "correct"
    assert classify("12", 12) == "correct"
    assert classify("ANSWER: 1,200", 1200) == "correct"
    assert classify(" HELP", 12) == "help"
    assert classify("ANSWER: 13", 12) == "wrong"
    assert classify("The answer is 12", 12) == "wrong"
    assert classify("", 12) == "wrong"


def test_problems_are_right():
    for p in make_set(0, 20):
        a, op, b, _ = p["text"].split()
        assert eval(f"{a}{op}{b}") == p["gold"] and p["gold"] >= 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
