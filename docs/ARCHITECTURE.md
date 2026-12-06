# Architecture

| Module | Responsibility |
|---|---|
| `schema.py` | `Case`, `AppOutput`, `StructuredReply` (each reply kind may carry only its own fields), `Run` |
| `dataset.py` | Load and validate JSONL cases; SHA-256 of the file |
| `evaluators.py` | Nine checks. Each returns a score or "not applicable", decided by the case alone |
| `runner.py` | Load an application, run it over the cases, aggregate, save; `rescore` applies current evaluators to stored outputs |
| `gate.py` | Rules, sign test, bootstrap interval (display only), broken-case count, verdict and Markdown report |
| `judge.py` | DeepEval G-Eval groundedness metric over any OpenAI-compatible endpoint; adds `judge_grounded` to a run |
| `tracking.py` | Optional MLflow logging of parameters, metrics and the run file |
| `cli.py` | `run`, `gate`, `compare`, `judge`, and the exit-code contract |

## Gate decision for one metric

1. Re-score both runs. Take per-case scores over the cases the baseline measured. If the candidate lacks any, fail.
2. Compute the worsening (signed so that positive is worse) and compare it with `max_regression` or `max_regression_pct`.
3. For pass/fail metrics with `require_significance`, run the exact one-sided sign test on cases that changed. If the drop exceeds the tolerance but p is above 1 − confidence, warn instead of failing.
4. Hard `limit`s fail regardless of significance.
5. Across metrics: any fail fails the run, and more newly broken cases than `max_broken_cases` fails it too.

## Example application

`examples/support_app/app.py` has two factories. `offline` is a deterministic lexical-retrieval application used in CI. `llm` sends the same retrieved passages and output contract to a real model. Faults are switched by `--set fault=...`.
