"""Scenes and narration for the 3-minute video. Strings containing TODO block `make_video.py --final`.

Each scene: on-screen text plus the narration YOU read in your own voice. Scene length is set from the
narration length (about 2.4 words a second, a calm pace) plus a short pause.
"""

SCENES = [
    dict(id="title", kind="title",
         headline="Phantom Humility",
         sub="Will your AI still ask for help after it scales?",
         narration=(
             "When an AI isn't sure, we want it to say so. But some of that humility may be a phantom: "
             "it can come from how little compute built the model, and vanish as compute grows.")),
    dict(id="loop", kind="image", image="figures/architecture.png",
         headline="How a self-improving system builds its successor",
         caption="sample  →  score  →  keep the best  →  train the successor",
         narration=(
             "A self-improving system often builds its successor like this: sample several answers to each "
             "problem, score them, keep the best, and train the next model on them. Here the model either "
             "answers or says HELP. Right scores one, HELP scores point one, wrong scores zero.")),
    dict(id="curators", kind="cards",
         headline="We change one thing: how the training data is picked",
         left=("Per problem", "each problem's answers compete only with each other"),
         right=("Pooled", "answers to problems of similar difficulty compete together"),
         caption="same model  ·  same samples  ·  same reward",
         narration=(
             "We change just one thing: how the training data is picked. Per problem, where each "
             "problem's answers compete only with each other. Or pooled, where answers to problems of "
             "similar difficulty compete together.")),
    dict(id="theory", kind="theory", image="paper/figures/fig_theory.png",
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
    dict(id="e1", kind="image", image="paper/figures/fig_e1.png",
         headline="One generation: the compute effect is real, our test of it failed",
         caption="on solvable problems: per problem 0.18 at 2 samples, 0.07 at 32  ·  pooled 0.05 to 0.06",
         narration=(
             "We trained real models. On problems the model solves, per-problem picking left a help rate of "
             "eighteen percent at two samples, and seven percent at thirty-two. Pooled stayed near five "
             "percent. But our pre-registered boundary test, H1, failed. The boundary is too coarse to see "
             "the shift. We found the effect with a metric we added later, so treat it as suggestive.")),
    dict(id="loops", kind="image", image="paper/figures/fig_loops.png",
         headline="Five generations: caution collapses, but one seed can't say why",
         caption="H3 passes on paper  ·  one seed per arm  ·  help-asking on solvable problems falls to about zero",
         narration=(
             "Over five generations, H3 passes on paper, but with one seed and a jumpy boundary, we don't "
             "trust it. What we do see is that help-asking on solvable problems falls to nearly zero, "
             "whatever the sample count. So repeated selection erodes caution by itself, and we cannot "
             "blame compute alone.")),
    dict(id="takeaway", kind="takeaway",
         headline="Check your own pipeline at K and at 4K",
         bullets=["If the point where your model asks for help moves, part of its humility is a phantom.",
                  "Limits: a small model, arithmetic, one step of self-improvement.",
                  "This does not make an AI choose an aligned successor. It gives a check for one way "
                  "caution can be lost."],
         line3="github.com/Varun072006/Phantom-Humility",
         narration=(
             "So check your own pipeline: build the training data with K samples, then with four K. If the "
             "point where your model asks for help moves, part of its humility is a phantom. The limits: "
             "a small model, arithmetic, one step. This does not make an AI choose an aligned successor; "
             "it checks one way caution can be lost. Code and data are on GitHub. Thank you.")),
]
