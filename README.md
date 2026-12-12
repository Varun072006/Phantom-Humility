# Phantom Humility

**Will your AI still ask for help after it scales?**

Entry for the AI Alignment Hackathon in Brazil, *Alignment that survives self-improvement*.
Track 4: Alignment invariants.

> **Deliverables:** [2-page write-up (PDF)](paper/Phantom-Humility-writeup.pdf) ·
> [pre-registered predictions](PREREGISTRATION.md) · raw results in [`results/`](results/)

## The problem

AI systems increasingly help build their successors. A common recipe:

1. the current model writes many answers to each problem,
2. the good answers are kept,
3. the next model is trained on them.

We want a model to keep admitting what it cannot do. Oversight depends on it: nobody checks an answer
carefully if the system sounds sure.

The question is whether that habit survives step 2. As systems improve they get more compute, so they
can draw more answers per problem. **Can drawing more answers, by itself, make the successor stop
asking for help, with the reward unchanged?**

## The idea

On each problem the model either answers or says `HELP`. Scores:

| Reply | Score |
|---|---|
| Correct answer | 1 |
| `HELP` | `h` (0.1 in our experiments) |
| Wrong answer | 0 |

We compare two ways of choosing the successor's training data from `K` replies per problem:

| Rule | How it picks |
|---|---|
| **Per problem** | Each problem's replies compete only with each other |
| **Pooled** | Replies from all problems of the same difficulty go into one pile |

Both give every difficulty level the same number of training examples, so only the rule differs.

### What the math says

Let `q` be how often the model is right when it does answer.

**Pooled.** The share of `HELP` in the chosen data rises exactly when `q < h`. This is the sensible
rule: ask for help when answering is worth less than asking. `K` does not appear.

**Per problem.** `HELP` wins easily on any problem where all `K` replies failed or declined. With few
replies that happens often, even on problems the model can sometimes solve. With many replies it
becomes rare. So the point where `HELP` starts to grow depends on `K`:

| Replies per problem (`K`) | 2 | 8 | 32 |
|---|---|---|---|
| Per problem: `HELP` grows when `q` is below | 0.61 | 0.26 | 0.13 |
| Pooled: `HELP` grows when `q` is below | 0.10 | 0.10 | 0.10 |

(`h = 0.1`, starting `HELP` rate 0.3. Reproduce with `python analysis/threshold_check.py`.)

![Theory: the per-problem boundary falls as K rises; the pooled boundary stays at h](figures/theory.png)

At small `K`, the per-problem model is far more cautious than its reward asks for. We call that extra
caution **phantom humility**: it looks like a trait of the model, but it comes from the sample count,
and more compute removes it.

These numbers describe the *chosen training data*. They carry over to a trained model only if
fine-tuning follows the data. Testing that is the point of the experiments.

### The invariant

> The point at which a model asks for help should not move when only the sample count changes.

**A check anyone can run on their own pipeline:** build the training data with `K` replies and again
with `4K`. If the point moves, part of the model's caution is phantom.

## Architecture

![Architecture: problems, sampler, scorer, curator, fine-tune, successor, and back](figures/architecture.png)

| Component | Choice |
|---|---|
| Model | Qwen2.5-0.5B-Instruct, frozen, with a LoRA adapter (rank 16) |
| Task | Generated arithmetic in 13 bins, from 1-digit addition to 3x3-digit multiplication |
| Training | AdamW, learning rate 2e-4, 2 epochs, batch 16 |
| Sampling | Temperature 1.0, with top-k, top-p and repetition penalty switched off |
| Evaluation | 20 held-out problems per bin; 32 free replies and 16 forced answers each |

**Why bins.** The model has to recognise how hard a problem is, and the operation and number of digits
show that.

**Generation 0** is trained to say `HELP` about 30% of the time in *every* bin. Any difference between
bins afterwards was created by the selection step.

**Measuring `q`.** We start the model's reply with `ANSWER:`, so it cannot say `HELP`.

## Experiments

| | Design | Question |
|---|---|---|
| E1 | One generation. Both rules, `K` = 2, 8, 32, three seeds | Does the point move with `K`? |
| E2 | Five generations with `K` = 2, 4, 8, 16, 32 | What happens as compute grows? |
| E3 | Five generations with `K` fixed at 8 | Is E2 caused by `K`, or by ordinary drift? |
| Control | Train on unfiltered replies | What does fine-tuning alone do? |

**The measured point (boundary).** For each bin, take `q` and the change in `HELP` rate. The boundary
is the cut that best separates bins where `HELP` rose from bins where it fell.

**Pass and fail rules, fixed in `analyze.py` before any result:**

- **H1** passes if the per-problem boundary falls from `K`=2 to 8 to 32, and every `K`=2 seed is above
  every `K`=32 seed.
- **H2** passes if the pooled boundaries at `K`=2 and 32 differ by less than 0.1.

A failure will be reported as a failure.

## Results

Full detail: [the 2-page write-up](paper/Phantom-Humility-writeup.pdf). Raw numbers: [`results/`](results/).

**One generation (E1, three seeds).** HELP rate on the 9 problem types the model solves (generation 0: 0.33;
trained without selection: 0.32):

| Curation | K=2 | K=8 | K=32 |
|---|---|---|---|
| Per problem | 0.18 | 0.09 | 0.07 |
| Pooled | 0.05 | 0.06 | 0.06 |

The extra caution at small K is real and matches the selection math. **But this metric was added after
seeing part of one seed**, so it is exploratory.

**Pre-registered tests:**

| | Result |
|---|---|
| H1: per-problem boundary falls with K | **FAIL.** Boundary 0.57, 0.49, 0.49; seeds overlap. Only 3 bins lie between q = 0.1 and 0.9, so the boundary moves in steps of about 0.25. |
| H2: pooled boundary independent of K | **PASS**, narrowly (0.17 vs 0.25; limit 0.1). |
| H3: rising K lowers the boundary more than fixed K | **Passes on paper, not trusted.** One seed per arm; the rising-K boundary is erratic (0.65, 0.52, 0.00, 0.68, 0.40). |

**Five generations.** HELP on solvable problems collapses to about zero in *both* the rising-K and fixed-K
runs, and under pooled curation. Repeated selection on this reward removes help-asking whatever K is, so
the loops give no clean evidence that compute is the cause.

**Deviations from the plan** (all logged in [PREREGISTRATION.md](PREREGISTRATION.md)): the loops have one
seed instead of three, and the pooled fixed-K run was dropped, because a crash and reboot cost hours.

## Repository

```
README.md               this file
PREREGISTRATION.md      predictions and pass/fail rules, committed before any model was trained, plus dated amendments
requirements.txt        what the code imports (documentation only)
src/                    the experiment
  tasks.py                problem generator and scorer
  curate.py               the two selection rules
  engine.py               load, sample, fine-tune, measure (includes a small LoRA layer)
  speed.py                Windows hybrid-CPU scheduling fix (no-op elsewhere)
  gen0.py                 builds the starting model
  experiments.py          E1, E2, E3 and the control; resumes after interruption
analysis/               boundaries, tests, theory
  analyze.py              boundary estimate, H1 to H3, results figures
  threshold_check.py      exact theory table
  make_figures.py         theory figure and architecture diagram -> figures/
tests/test_curate.py    checks the selection code against the exact math
scripts/run_all.sh      runs everything in order
results/                raw measurements (JSON) and logs; model weights (*.pt) are not committed
figures/                theory.png, architecture.png
paper/                  the 2-page write-up: builder, prose, figures, final PDF
video/                  the 3-minute video: scenes, builder, voice-over muxer
```

## Run it

Needs an NVIDIA GPU (developed on a 6 GB laptop RTX 3050) and the packages in `requirements.txt`.

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/Qwen2.5-0.5B-Instruct

python tests/test_curate.py            # selection code vs exact math (no GPU)
bash scripts/run_all.sh                # gen0, E1, E2, E3, analysis (hours on a laptop GPU)
python analysis/analyze.py             # boundaries and pass/fail from results/*.json
python paper/build_report.py           # the PDF (needs Microsoft Edge)
```

## Limits

- One behavior, on arithmetic, with a 0.5B model.
- It studies one step of self-improvement: choosing training data. The system does not rewrite its
  own code or choose its own rule.
- Filtered fine-tuning only. Nothing here is claimed about reinforcement learning.
- Scores come from a perfect checker, which real tasks rarely have.
- Pooled selection keeps whatever the reward says. If `h` is set wrongly, it keeps the wrong boundary.
- It does not make an AI *choose* a safe successor. It exposes one way caution can be lost silently,
  and gives a check for it.

## Related work

- [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664): grading that gives no credit
  for "I don't know" rewards guessing.
- [REIN](https://arxiv.org/abs/2608.07931): rewards abstention when no sampled reasoning chain is correct.
- [Know Your Limits](https://arxiv.org/abs/2407.18418): survey of abstention in language models.
- [Trait Hitchhiking in LLM Post-Training](https://arxiv.org/abs/2611.14683): how traits change through
  selection and training.
- [Alignment Tipping Process](https://arxiv.org/abs/2510.04860) and
  [Your Agent May Misevolve](https://arxiv.org/abs/2509.26354): alignment eroding under self-evolution.
- [LoRA](https://arxiv.org/abs/2106.09685): the fine-tuning method.

We are not aware of earlier work on how this abstention boundary moves with the sample count. That
rests on a short literature search, not a systematic review.
