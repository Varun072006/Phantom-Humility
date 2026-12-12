"""Scenes and narration for the 3-minute video. Strings containing TODO block `make_video.py --final`.

Each scene: on-screen text plus the narration YOU read in your own voice. Scene length is set from the
narration length (about 2.4 words a second, a calm pace) plus a short pause.
"""

SCENES = [
    dict(id="title", kind="title",
         headline="Phantom Humility",
         sub="Will your AI still ask for help after it scales?",
         narration=(
             "When an AI isn't sure, we want it to say so. But some of that humility may be a phantom. "
             "It can come from how little compute was used to build the model, and it can disappear when "
             "the model scales, even though the reward never changed.")),
    dict(id="loop", kind="image", image="figures/architecture.png",
         headline="How a self-improving system builds its successor",
         caption="sample  →  score  →  keep the best  →  train the successor",
         narration=(
             "Here is how a self-improving system often builds its successor. The model samples several "
             "answers to each problem. Each answer is scored, the best are kept, and the next model is "
             "trained on them. In our version, the model either answers, or says HELP. A right answer "
             "scores one, HELP scores point one, and a wrong answer scores zero.")),
    dict(id="curators", kind="cards",
         headline="We change one thing: how the training data is picked",
         left=("Per problem", "each problem's answers compete only with each other"),
         right=("Pooled", "answers to problems of similar difficulty compete together"),
         caption="same model  ·  same samples  ·  same reward",
         narration=(
             "We change just one thing: how the training data is picked. Per problem, where each "
             "problem's answers compete only with each other. Or pooled, where answers to problems of "
             "similar difficulty compete together.")),
    dict(id="theory", kind="theory", image="report/fig_theory.png",
         headline="What the math predicts",
         stat1=("61% → 13%", "per problem, from 2 to 32 samples"),
         stat2=("10%", "pooled, whatever the compute"),
         narration=(
             "The math predicts something surprising. With per-problem picking and only two samples per "
             "problem, the successor learns to ask for help even on problems the model solves about sixty "
             "percent of the time. With thirty-two samples, that falls to thirteen percent. Pooled picking "
             "stays at the ten percent the reward asks for, whatever the compute.")),
    dict(id="prereg", kind="prereg",
         headline="Predictions on record before any training",
         line1="PREREGISTRATION.md",
         line2="committed 8 December 2026, 22:27 IST",
         line3="github.com/Varun072006/Phantom-Humility",
         narration=(
             "We wrote these predictions down and pushed them to GitHub on the eighth of December, "
             "before training any model.")),
    dict(id="e1", kind="image", image="report/fig_e1.png",
         headline="TODO: headline of the one-generation result",
         caption="TODO: one-line takeaway of the one-generation result",
         narration="TODO: narrate the one-generation result, including which of H1 and H2 passed or failed."),
    dict(id="loops", kind="image", image="report/fig_loops.png",
         headline="TODO: headline of the five-generation result",
         caption="TODO: one-line takeaway of the five-generation result",
         narration="TODO: narrate the five-generation result, including whether H3 passed or failed."),
    dict(id="takeaway", kind="takeaway",
         headline="Check your own pipeline at K and at 4K",
         bullets=["If the point where your model asks for help moves, part of its humility is a phantom.",
                  "Limits: a small model, arithmetic, one step of self-improvement.",
                  "This does not make an AI choose an aligned successor. It gives a check for one way "
                  "caution can be lost."],
         line3="github.com/Varun072006/Phantom-Humility",
         narration=(
             "What should a builder do? Check your own pipeline. Build the training data with K samples, "
             "then with four K. If the point where your model asks for help moves, part of its humility "
             "is a phantom. The limits: a small model, arithmetic, and one step of self-improvement. "
             "This does not make an AI choose an aligned successor. It gives a check for one way caution "
             "can be lost. Code, data and the pre-registration are on GitHub. Thank you.")),
]
