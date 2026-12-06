# Specification

**Target user.** An engineer who changes prompts, retrieval or models in an LLM application and needs CI to say whether behaviour got worse.

**Problem.** LLM regressions do not fail unit tests, aggregate scores hide broken cases, and sampled outputs vary between identical runs.

## Functional requirements

1. Load a frozen dataset and record its hash in every run.
2. Run a baseline and a candidate application (Python factory or HTTP).
3. Score outputs with deterministic evaluators, and optionally with a model judge.
4. Aggregate per metric and compare with per-metric rules and significance.
5. Report in Markdown and JSON, track in MLflow, and exit 0, 1 or 2.

## Non-functional requirements

- Deterministic CI path with no model calls. Model ids only from configuration.
- At least 50 cases (60 are used). Every crash exits 2.

## Acceptance criteria

- A controlled degradation produces exit 1 in CI, and an unchanged application passes.
- Evaluators and the judge are measured against labelled outputs, and judge mistakes are read.
- The default branch is green.

## Risks

| Risk | Mitigation |
|---|---|
| Evaluators wrong | Calibrated on labelled outputs and graded phrasings; errors reported |
| Judge unreliable | Agreement and κ reported; every judgement read; combined with lexical check |
| Noise looks like regression | Sign test, hard limits, measured false-alarm rate |
| Stale baseline scores | Baseline re-scored with current evaluators before comparing |
