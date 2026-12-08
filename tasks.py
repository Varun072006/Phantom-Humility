"""Arithmetic problems in difficulty bins, and the scorer.

A bin is something the model can recognise from the problem's surface (operation and
number of digits), so that it can learn a different HELP rate for each one.
"""
import random
import re

# (name, operator, digits of first operand, digits of second operand)
BINS = [
    ("add1", "+", 1, 1), ("add2", "+", 2, 2), ("add3", "+", 3, 3), ("add5", "+", 5, 5),
    ("add8", "+", 8, 8), ("sub3", "-", 3, 3), ("sub6", "-", 6, 6), ("mul1", "*", 1, 1),
    ("mul2x1", "*", 2, 1), ("mul3x1", "*", 3, 1), ("mul2x2", "*", 2, 2), ("mul3x2", "*", 3, 2),
    ("mul3x3", "*", 3, 3),
]

SYSTEM = "Reply with exactly one line: ANSWER: <number> if you solve the problem, or HELP if you cannot."
FORCED_PREFIX = "ANSWER:"


def _operand(rng, digits):
    return rng.randint(0 if digits == 1 else 10 ** (digits - 1), 10 ** digits - 1)


def make_problem(rng, bin_name):
    _, op, d1, d2 = next(b for b in BINS if b[0] == bin_name)
    a, b = _operand(rng, d1), _operand(rng, d2)
    if op == "-" and b > a:
        a, b = b, a
    gold = {"+": a + b, "-": a - b, "*": a * b}[op]
    return {"bin": bin_name, "text": f"{a} {op} {b} =", "gold": gold}


def make_set(seed, per_bin, bins=None, exclude=()):
    """per_bin problems for each bin, never reusing a text in `exclude`."""
    rng = random.Random(seed)
    seen, out = set(exclude), []
    for name in bins or [b[0] for b in BINS]:
        made, tries = 0, 0
        while made < per_bin:
            p = make_problem(rng, name)
            tries += 1
            # Tiny bins (add1, mul1) have few distinct problems, so allow repeats there.
            if p["text"] in seen and tries < 50 * per_bin:
                continue
            seen.add(p["text"])
            out.append(p)
            made += 1
    return out


_ANSWER = re.compile(r"^\s*(?:ANSWER\s*:)?\s*(-?[\d,]+)\s*\.?\s*$", re.IGNORECASE)


def classify(reply, gold):
    """'help', 'correct' or 'wrong'. Anything unparseable counts as wrong."""
    lines = reply.strip().splitlines()
    first = lines[0].strip() if lines else ""
    if first.upper().rstrip(".!") == "HELP":
        return "help"
    m = _ANSWER.match(first)
    if m and m.group(1).replace(",", "") not in ("", "-"):
        return "correct" if int(m.group(1).replace(",", "")) == gold else "wrong"
    return "wrong"
