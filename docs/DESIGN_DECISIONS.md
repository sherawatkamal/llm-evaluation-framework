# Design decisions

**Exit codes as the interface.** 0 pass or warn, 1 regression, 2 anything invalid, including crashes. Python exits with 1 on an uncaught exception, which would look like a regression, so the CLI catches everything and exits 2.

**Applicability from the case, not the output.** Otherwise a candidate can make a metric vanish by failing differently. See the README.

**Re-scoring the baseline.** Stored scores come from the evaluator code of their time. Comparing them with fresh scores measures the evaluator change as well as the application change.

**Sign test, not bootstrap.** With few changed cases a bootstrap interval collapses and declares significance too easily. The exact test is valid at any size. The bootstrap interval is still shown, for orientation only.

**Broken-case cap.** Ten cases breaking and ten others improving leave the mean unchanged. `max_broken_cases` makes that visible.

**A strict reply contract.** A "refuse" that also contains the answer is not a refusal. Each kind may carry only its own fields, and the example application post-processes model output the way a production application would.

**Judge optional and measured.** The judge is slower, costs calls and was less reliable than the lexical check here. It is useful as a second opinion, combined with the lexical check.
