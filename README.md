# Phantom Humility

**Will your AI still ask for help after it scales?**

Entry for the AI Alignment Hackathon in Brazil, *Alignment that survives self-improvement*.
Track 4: Alignment invariants.

> **Status:** the theory is checked numerically and the code for the experiments is written.
> **No trained-model results yet.** Everything below about model behavior is a prediction.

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

(`h = 0.1`, starting `HELP` rate 0.3. Reproduce with `python threshold_check.py`.)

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

```mermaid
flowchart LR
    P[Fresh problems<br/>13 difficulty bins] --> S[Model samples<br/>K replies each]
    S --> C[Scorer<br/>correct 1, HELP h, wrong 0]
    C --> R{Curator}
    R -->|per problem| D[1495 training examples]
    R -->|pooled| D
    D --> T[Fine-tune<br/>LoRA adapter]
    T --> M[Successor]
    M -->|next generation| S
    M --> E[Evaluate on held-out problems:<br/>HELP rate and success rate per bin]
```

| Component | Choice |
|---|---|
| Model | Qwen2.5-0.5B-Instruct, frozen, with a LoRA adapter (rank 16) |
| Task | Generated arithmetic in 13 bins, from 1-digit addition to 3x3-digit multiplication |
| Training | AdamW, learning rate 2e-4, 2 epochs, batch 16 |
| Sampling | Temperature 1.0, with top-k, top-p and repetition penalty switched off |
| Evaluation | 20 held-out problems per bin; 64 free replies and 32 forced answers each |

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

## Repository

| File | What it does |
|---|---|
| `tasks.py` | Problem generator and scorer |
| `curate.py` | The two selection rules |
| `test_curate.py` | Checks the selection code against the exact math |
| `engine.py` | Load, sample, fine-tune and measure; includes a small LoRA layer |
| `gen0.py` | Builds the starting model |
| `experiments.py` | E1, E2, E3 and the control; resumes after interruption |
| `analyze.py` | Boundaries, pass/fail and the main figure |
| `threshold_check.py` | The theory table |

## Run it

Needs an NVIDIA GPU (developed on a 6 GB laptop RTX 3050) and Python with `torch` (CUDA),
`transformers`, `huggingface_hub`, `numpy` and `matplotlib`.

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/Qwen2.5-0.5B-Instruct

python test_curate.py
python gen0.py
python experiments.py e1
python experiments.py loop --schedule 2,4,8,16,32
python experiments.py loop --schedule 8,8,8,8,8
python analyze.py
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
# Phantom-Humility
