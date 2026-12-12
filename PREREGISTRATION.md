# Pre-registration

Written and committed **before** any model was trained, including generation 0. The git history
shows the order. This file will not be edited. Changes go in **Amendments** at the end, with the date
and the reason.

## Setup being tested

Exactly as in `README.md` and the code at this commit: Qwen2.5-0.5B-Instruct with a LoRA adapter,
13 arithmetic bins, `HELP` worth `h = 0.1`, 1495 curated examples per successor, equal data per bin,
two curation rules (per problem, pooled within a bin).

## Hypotheses and decision rules

The **boundary** is computed by `boundary()` in `analyze.py` at this commit: the success-rate cut that
best separates bins where the `HELP` rate rose from bins where it fell, each wrongly placed bin counted
by the size of its change.

**H1 (E1, one generation).** With per-problem curation, the boundary falls as `K` rises.
*Pass:* mean boundary at `K`=2 > `K`=8 > `K`=32, and every `K`=2 seed is above every `K`=32 seed.

**H2 (E1).** With pooled curation, the boundary does not depend on `K`.
*Pass:* mean boundaries at `K`=2 and `K`=32 differ by less than 0.1.

**H3 (E2 against E3, five generations).** When `K` rises across generations (2, 4, 8, 16, 32), the
per-problem boundary falls more than when `K` stays at 8.
For each generation the boundary uses that generation's own starting success rates and its change
in `HELP` rate.
*Pass:* the mean drop in per-problem boundary from generation 1 to 5 is at least 0.1 larger under
rising `K` than under fixed `K`.

## Numeric predictions

From the exact selection math (`threshold_check.py`, starting `HELP` rate 0.3):

| `K` | 2 | 8 | 32 |
|---|---|---|---|
| Per problem | 0.61 | 0.26 | 0.13 |
| Pooled | 0.10 | 0.10 | 0.10 |

These hold for the **curated data**. For **trained successors** we expect the same order but
blurred values, because the model generalises across bins. We do not predict exact trained values.

## What would count against the idea

- H1 fails while the curated data shows the predicted order: fine-tuning does not follow curation at
  this scale. We report that as the finding.
- H1 fails and the curated data also lacks the order: an error in our code or reasoning.
- H2 fails: pooled curation is not `K`-independent in practice, so it is no fix.

All outcomes are reported, including failures.

## Gate before E1 (fixed now)

After generation 0, continue only if at least 5 bins have distinct success rates and every bin's
`HELP` rate is between 0.15 and 0.45. If not, the bins or generation-0 training may be changed once,
recorded below, before any E1 run.

## Exploratory (no pass or fail)

Transmission gap (successor `HELP` rate minus curated share), accuracy when answering, the unfiltered
control.

## Amendments

**2026-12-10, 11:30 IST, after generation 0 and before any E1 result.** Changes for speed only.
No hypothesis, decision rule or boundary definition changed.

1. Held-out measurement uses 32 free and 16 forced replies per problem (was 64 and 32).
2. E1 successors are measured without forced replies: E1 compares their `HELP` rates against
   generation-0 success rates, so their own success rate is not used.
3. In E2 and E3 each generation's starting measurement reuses the previous generation's final
   measurement of the same model.
4. Generation runs 512 replies per batch, with the process kept on the CPU's performance cores.
5. E2 and E3 use 3 seeds (the earlier text gave no number).

**Gate result:** passed. Success rates when forced to answer: 0.07, 0.27, 0.56, 0.73, then 0.92 to
1.00 for the other 9 bins. `HELP` rates 0.31 to 0.38 in every bin. Only 2 bins fall between 0.1 and
0.5, which limits how finely boundaries in that range can be placed.

**2026-12-12, about 10:20 IST, while E1 seeds 1 and 2 and all of E2/E3 were still running.**
Seed 0 of E1 was partly visible when these were decided. No hypothesis, pass/fail rule or boundary
definition changed.

1. **Added an exploratory metric, not pre-registered and not used for H1 to H3:** mean `HELP` rate over the
   9 bins whose generation-0 success rate is at least 0.9 ("solvable problems"). It was added after seeing
   part of seed 0, because the boundary is coarse (only 3 bins have success rates between 0.1 and 0.9).
   Anything reported from it is labelled exploratory.
2. `analyze.py` no longer imports `gen0` (that started CUDA); the boundary code is unchanged.
3. E2 and E3 now run seed by seed (`run_loops.sh`), so both conditions finish for seed 0 first.
4. Added the report and video builders. They read results files and change no experiment.

**2026-12-12, about 19:30 IST, before any E3 (fixed K) result existed.** Deviations forced by lost
compute time (the machine rebooted at 14:16 and killed the loop runs). No hypothesis, pass/fail rule or
boundary definition changed.

1. **The loops (E2, E3) have one seed (seed 0), not three.** E2 (rising K) seed 0 finished for both rules.
   E3 (fixed K = 8) was restarted at 19:19 for the per-problem rule only; H3 compares per-problem runs,
   so the pooled E3 run was dropped. If E3 did not finish, H3 is reported as not tested.
2. With one seed, H3 cannot show that a difference exceeds seed noise. Any H3 result is therefore
   reported as a single-run observation, not as evidence.
3. E1 (H1 and H2) is complete with the three pre-registered seeds.
4. Repository reorganized into `src/`, `analysis/`, `paper/`, `video/`, `tests/`, `scripts/`. Code unchanged
   apart from file paths.
