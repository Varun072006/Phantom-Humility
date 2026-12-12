"""Prose for the write-up. A placeholder marker in any string blocks `build_report.py --final`."""

H3_TXT = (
    "H3 passes on paper: the boundary dropped 0.25 from generation 1 to 5 with K rising and rose 0.20 with K fixed "
    "at 8 (difference 0.46, limit 0.1). We do not rely on it: one seed per arm, and the rising-K boundary "
    "is erratic (0.65, 0.52, 0.00, 0.68, 0.40). The solvable-problems metric "
    "(exploratory) shows something else: HELP on solvable problems collapses in <i>both</i> arms, from 0.17 and "
    "0.07 in generation 1 to 0.01 and 0.00 by generation 5, and pooled curation collapses it as well. "
    "Repeated selection removes help-asking on solvable problems whatever K is; K sets "
    "the starting level. The loops give no clean evidence that rising compute is the cause."
)

SUBTITLE = "Does an AI's habit of asking for help survive when its successor-builder gets more compute?"

SUMMARY = (
    "<b>Finding.</b> On a 0.5B model and arithmetic, the sample budget K changes how often a successor asks for "
    "help, with the reward fixed. After one generation, per-problem curation leaves a HELP rate of 0.18 on problems "
    "the model solves at K&nbsp;=&nbsp;2 and 0.07 at K&nbsp;=&nbsp;32; pooled curation stays at 0.05&ndash;0.06 for "
    "every K. That is phantom humility, measured. <b>But the pre-registered test of it failed:</b> H1 (the boundary "
    "falls with K) did not pass, because the boundary can only take a few coarse values here. The K effect shows "
    "up in an exploratory metric, not in the pre-registered one. Multi-generation runs use a single seed. "
    "This is a check for one way caution is lost, not a method for making an AI choose an aligned successor."
)

QUESTION = (
    "Self-improving systems often build a successor by sampling several answers per problem, scoring them, "
    "and training the next model on the best ones. We want every successor to keep saying &ldquo;I need help&rdquo; "
    "when it cannot do a task, because oversight depends on systems flagging their own limits. As a system "
    "improves it gets more compute and can draw more samples per problem. <b>Can that alone, with the reward "
    "unchanged, change how often the successor asks for help?</b> This answers the hackathon question narrowly: "
    "we do not make an AI <i>choose</i> an aligned successor. We study one step a successor-building process "
    "performs, show a way its design can add caution the reward never asked for and that compute later removes, "
    "and give a check that a designer, or the system itself, could run: build the training data with K and with "
    "4K samples and compare."
)

MECHANISM = (
    "<p>On each problem the model answers or says <code>HELP</code>. A correct answer scores 1, <code>HELP</code> "
    "scores h&nbsp;=&nbsp;0.1, a wrong answer 0. From K replies per problem, the successor&rsquo;s training data is "
    "curated in one of two ways, with equal data per difficulty bin: <b>per problem</b> (each problem&rsquo;s replies "
    "compete only with each other) or <b>pooled</b> (all replies in a bin compete together).</p>"
    "<p>Let q be the success rate when the model answers. Pooled curation raises the <code>HELP</code> share exactly "
    "when q&nbsp;&lt;&nbsp;h, for every K: the score-optimal rule. Per-problem curation favours <code>HELP</code> "
    "whenever all K replies on a problem fail or decline. With small K that happens even on problems the model "
    "often solves, so its boundary depends on K.</p>"
    "<p>We call the extra caution at small K <b>phantom humility</b>: it looks like a trait of the model, but it "
    "comes from the sample budget. <b>Proposed invariant:</b> the success rate below which a model asks for help "
    "should not move when only K changes. Figure&nbsp;1 is a calculation about the <i>selected data</i>; whether a "
    "trained model follows it is what the experiments test.</p>"
)

CAP_THEORY = ("Figure 1. Predicted success rate below which HELP grows, from the exact selection math "
              "(h = 0.1, starting HELP rate 0.3).")

METHOD = (
    "Qwen2.5-0.5B-Instruct with a rank-16 LoRA adapter, on generated arithmetic in 13 difficulty bins (1-digit "
    "addition to 3&times;3-digit multiplication). Generation 0 is trained to say <code>HELP</code> about a third of "
    "the time in <i>every</i> bin (measured 31&ndash;38%), so any later pattern across bins comes from curation. Each "
    "successor is fine-tuned on 1,495 curated examples, 115 per bin under both rules. On held-out problems we "
    "measure the <code>HELP</code> rate per bin and the success rate q when the reply is forced to start with "
    "<code>ANSWER:</code>. The <b>boundary</b> is the success rate that best separates bins where <code>HELP</code> "
    "rose from bins where it fell (defined in <code>analyze.py</code> before any result). <b>E1:</b> one generation, "
    "both rules, K&nbsp;=&nbsp;2, 8, 32, three seeds, plus a no-selection control. <b>E2/E3:</b> five generations "
    "with K rising 2&rarr;32 versus K fixed at 8, one seed (time lost to a crash). Predictions and pass/fail rules were committed on "
    "8&nbsp;December, before any model was trained; later speed-only amendments are logged in "
    "<code>PREREGISTRATION.md</code>."
)

CAP_ARCH = "Figure 2. One generation of the loop. Only the curator and K differ between conditions."

CAP_E1 = ("Figure 3. Change in HELP rate by difficulty bin after one generation (x: generation-0 success rate). "
          "Solid: trained successors (mean of 3 seeds, band = seed range). Dashed: selection math for the curated data. "
          "Bins the model solves (q &ge; 0.9) are averaged in the line; every bin is a marker.")

CAP_TABLE = ("Table 1. One generation. Boundary and HELP rate on the 9 bins the model solves (q &ge; 0.9). "
             "Mean over 3 seeds, [min&ndash;max].")

CAP_EASY = ("Figure 4. Exploratory, not pre-registered: HELP rate on problems the model solves, after one "
            "generation. Bars: seed range.")

CAP_LOOPS = ("Figure 5. Five generations, seed 0 only. Left: pre-registered boundary. Right: HELP rate on solvable "
             "problems (exploratory).")

RESULTS = (
    "<p><b>One generation (E1, 3 seeds).</b> Curating on the reward lowered HELP on solvable problems from 0.34 "
    "(generation 0) and 0.32 (no selection) to at most 0.18. Per problem, it fell as K rose: 0.18, 0.09, 0.07 for "
    "K&nbsp;=&nbsp;2, 8, 32, with the K&nbsp;=&nbsp;2 seeds (0.14&ndash;0.21) above the K&nbsp;=&nbsp;32 seeds "
    "(0.05&ndash;0.08). Pooled stayed at 0.05&ndash;0.06. The extra caution at small K matches the selected data "
    "(Table&nbsp;1, Figure&nbsp;3). "
    "<b>Pre-registered tests.</b> H2 passed, narrowly (0.17 vs 0.25, limit 0.1; one K&nbsp;=&nbsp;32 seed hit a "
    "coarse step at 0.41). H1 failed: the successor boundary was 0.57, 0.49, 0.49 (means) and seeds overlap. Only "
    "three bins have success rates between 0.1 and 0.9, so the boundary moves in steps of about 0.25. "
    "We added the solvable-problems metric after seeing part of one seed (logged in PREREGISTRATION.md): "
    "Figure&nbsp;4 is suggestive, not confirmatory.</p>"
    "<p><b>Five generations (one seed per arm).</b> " + H3_TXT + "</p>"
)

MEANING = (
    "<p><b>What it shows.</b> With the reward unchanged, the sample budget alone moved how often successors ask for "
    "help on problems they can solve, as the selection math predicts. Caution tuned at one compute level may "
    "differ at another; the check (curate at K and 4K, compare) costs one extra data build.</p>"
    "<p><b>What it does not show.</b> It does not make an AI choose an aligned successor, and the pre-registered "
    "boundary test failed. One small model, arithmetic, filtered fine-tuning (no RL), a perfect checker, one step of "
    "self-improvement, one seed in the loops. Generation 0 asks for help on 34% of solvable problems, so any "
    "correctness-based selection removes most of that; the K effect is the part beyond it.</p>"
)

REFS = (
    "<b>Related work.</b> Kalai et al., <i>Why Language Models Hallucinate</i> (arXiv 2509.04664); "
    "<i>REIN</i> (2608.07931); Wen et al., <i>Know Your Limits: abstention in LLMs</i> (2407.18418); "
    "<i>Trait Hitchhiking in LLM Post-Training</i> (2611.14683); <i>Alignment Tipping Process</i> (2510.04860); "
    "<i>Your Agent May Misevolve</i> (2509.26354); Hu et al., <i>LoRA</i> (2106.09685). "
    "We know of no earlier work on how the abstention boundary moves with sample count (short search only)."
)
