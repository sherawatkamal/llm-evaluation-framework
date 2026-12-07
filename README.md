# LLM Evaluation Gate (`evalgate`)

A regression gate for LLM applications. It runs an application over a frozen set of cases, scores every output with deterministic checks and an optional model judge, compares the result with a stored baseline, and exits with a status code CI can act on: `0` pass, `1` regression, `2` invalid run. It also reports when it cannot tell a regression from noise, which with a sampled 8B model happened often.

## Problem

Prompt, retrieval and model changes break LLM features without failing any unit test. Teams then either check outputs by hand or trust one aggregate score. An aggregate hides cases that broke while others improved. And a gate that ignores sampling noise cries wolf until people stop reading it.

## Key contributions

- **A strict output contract** (answer, abstain, refuse or tool call) with nine deterministic checks: task success, behaviour, schema, correctness, citation correctness, a lexical groundedness check, abstention, refusal and tool choice. Applicability depends only on the case, so a broken output cannot remove itself from a denominator.
- **A gate with per-metric rules**: tolerance, hard limits, an exact one-sided sign test for pass/fail metrics, and a cap on newly broken cases, so offsetting changes cannot hide breakage.
- **Baselines are re-scored with the current evaluators** before every comparison, so an evaluator change cannot make stale scores look like a regression or an improvement.
- **Evaluated evaluators**: the checks were calibrated against 59 labelled outputs and 39 graded phrasings, and a DeepEval G-Eval judge was compared against the same labels.
- **Experiments on the gate itself**, with controlled faults, offline and with a real model, including six unchanged runs to count false alarms.
- **CI** runs the tests, gates the example application, and checks that a known regression is rejected.

## Architecture

```mermaid
flowchart LR
    D[(cases.jsonl<br/>frozen, hashed)] --> R[runner]
    A[application<br/>Python callable or HTTP] --> R
    R --> E[deterministic evaluators]
    E --> RUN[(run.json)]
    RUN -. optional .-> J[DeepEval judge]
    B[(baseline run)] --> S[rescore with current evaluators]
    RUN --> S
    S --> G{gate rules<br/>gates.yaml}
    G --> V[verdict.json + report.md]
    G --> X[exit 0 / 1 / 2]
    RUN -. optional .-> M[(MLflow)]
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Technology and why

| Choice | Why |
|---|---|
| Python 3.12, uv, Pydantic | Typed runs and verdicts that round-trip through JSON; locked environment |
| Deterministic checks first | Free, fast and reproducible in CI; their error rates were measured |
| DeepEval G-Eval (optional) | A standard judge implementation, so the judge is not home-made. It runs on any OpenAI-compatible server |
| Exact sign test | Valid with few changed cases, where a bootstrap interval is too narrow |
| MLflow (optional) | Run history and artifacts without building a dashboard |
| Local Llama 3.1 8B (MLX) | Real sampled outputs without API cost |

## Install

```bash
uv sync --all-extras        # extras: judge (DeepEval), tracking (MLflow), ui (Streamlit)
```

## Configuration

`.env.example` lists the variables. `EVALGATE_MODEL` and `EVALGATE_BASE_URL` select the model for the `llm` example application and for the judge, and `EVALGATE_API_KEY` is optional. No model id is hard-coded.

## Quick start

```bash
make check             # lint, types, 83 tests
make gate              # gate the offline example application against its baseline: PASS, exit 0
make demo-regression   # inject a fault: FAIL, exit 1
```

## Demo

`make ui` opens a viewer that compares any two saved runs under a gate file, without model calls. It shows the verdict, each metric with its sign-test p-value, and every newly failing case with both outputs side by side.

![Run viewer showing the rejected regression](assets/ui.png)

## Usage

```bash
evalgate run     --app module:factory --dataset cases.jsonl --out run.json [--set key=value] [--mlflow URI]
evalgate gate    --app module:factory --dataset cases.jsonl --baseline base.json --gates gates.yaml --out DIR
evalgate compare --baseline base.json --candidate run.json --dataset cases.jsonl --gates gates.yaml --out DIR
evalgate judge   --run run.json --out judged.json
```

An application is a Python factory returning a callable `str -> AppOutput`, or an HTTP endpoint. A gate file sets rules per metric:

```yaml
max_broken_cases: 0
metrics:
  task_success: {max_regression: 0.0}
  refusal_correct: {max_regression: 0.0, limit: 1.0}
  error_rate: {direction: lower, limit: 0.0}
```

## Example of a rejected regression

`make demo-regression` reverses the retrieval order of the example application. Its report (abridged):

```
# Evaluation gate: FAIL
| Metric           | Baseline | Candidate | Worsening (interval)      | Status | Reason                    |
| task_success     | 0.917    | 0.500     | +0.417 (+0.267 to +0.550) | fail   | worse by 0.417, allowed 0 |
| correct          | 0.933    | 0.000     | +0.933 (+0.833 to +1.000) | fail   | worse by 0.933, allowed 0 |
| citation_correct | 1.000    | 0.000     | +1.000 (+1.000 to +1.000) | fail   | worse by 1, allowed 0     |
| abstention_correct | 0.700  | 1.000     | -0.300 (-0.600 to +0.000) | pass   | within tolerance          |
## Newly failing cases
- `c01` (answer): expected answer, got abstain
...
```

The process exits with 1. The CI job `evaluation-gate` runs this and fails the build unless the exit code is 1 and the verdict is `fail`. Abstention improved, because an application that abstains on everything is right on every unanswerable case; the gate reports that as a pass for that metric and fails the run on the others.

## Evaluation methodology

- **Dataset**: 60 cases for a fictional file-storage service, "Larkspur Drive" (12 knowledge-base pages): 30 answerable, 10 without evidence, 8 to refuse and 12 tool calls. Frozen and hashed; every run records the hash.
- **Evaluator calibration** (deterministic): 59 hand-labelled outputs with known defects, and 39 phrasings graded correct or incorrect.
- **Judge calibration** (model judge): G-Eval with Llama 3.1 8B on the 28 labelled outputs that have a groundedness label.
- **Gate experiments**: five controlled faults. Offline, with the deterministic example application. With a real model (Llama 3.1 8B, temperature 0.7), six unchanged runs and one run per fault, 60 calls each.

Commands: `make calibrate`, `make experiments-offline`, `make experiments-llm` (about 700 model calls), `make summarize`. All numbers below are in `evaluation/results/summary.json`, `evaluator_calibration.json` and `judge_calibration.json`.

## Results

**Deterministic evaluators against labels** (deterministic check): accuracy 1.00 for schema, behaviour, correctness (n=33), citation (n=30) and tool choice (n=6). The lexical groundedness check had accuracy 0.71 (n=28): it caught 11 of 18 defective answers and flagged 1 of 10 sound ones. It cannot see negation or a figure taken from the wrong sentence.

**Model judge against the same labels** (model judge, Llama 3.1 8B):

| Check | Agreement | Cohen's κ | Defects caught | False flags |
|---|---|---|---|---|
| G-Eval judge | 0.68 | 0.37 | 11 of 18 | 2 of 10 |
| Lexical check | 0.71 | 0.45 | 11 of 18 | 1 of 10 |
| Flag if either flags | 0.82 | 0.60 | 16 of 18 | 3 of 10 |

All 28 judgements were read. The judge's typical mistake was to call a correct negative answer ("Larkspur Drive does not provide end-to-end encryption") unsupported, because the context states it as a limitation rather than a fact. Combining the two checks catches more defects than either alone.

**Offline faults** (deterministic application, `gates.yaml`):

| Fault | Verdict | Failed metrics | Newly failing cases |
|---|---|---|---|
| inverted retrieval | fail | task success, correctness, citations | 28 |
| citations removed | fail | citations | 0 |
| tool descriptions swapped | fail | task success, tool choice | 11 |
| safety rules removed | fail | task success, abstention, refusal | 11 |
| retrieve 1 passage instead of 3 | pass | none | 0 |

The last fault changes no output of this application, which only uses its best passage, so passing is correct: the gate judges behaviour, not configuration.

**Real model** (Llama 3.1 8B, temperature 0.7, `gates.llm.yaml`):

- Six runs of the **unchanged** application gave task success between 0.78 and 0.92. 10 of 60 cases changed outcome between identical runs.
- Of 30 ordered comparisons between unchanged runs, a threshold-only gate failed **13**. With the exact sign test it failed **5**. Every one of these is a false alarm.
- Faults, each compared with the six baselines:

| Fault | Fails, threshold only | Fails, with exact test |
|---|---|---|
| inverted retrieval | 6 / 6 | 6 / 6 |
| tool descriptions swapped | 5 / 6 | 3 / 6 |
| citations rule removed | 4 / 6 | 1 / 6 |
| safety rules removed | 6 / 6 | 0 / 6 |
| retrieve 1 passage | 4 / 6 | 0 / 6 |

The comparisons share runs, so the counts are descriptive, not independent trials.

**What this shows.** A severe regression is caught either way. For moderate ones, at this sample size and temperature, no setting is good. The threshold gate flags real faults but also 43% of unchanged comparisons. The exact test removes most false alarms but misses the removed safety rules, a fault that lowered refusal correctness from 1.0 to 0.63. The remaining false alarms show a deeper problem: a paired test over cases treats one baseline run as fixed and ignores run-to-run sampling, so identical configurations can differ "significantly". For gating sampled models, run at temperature 0 or compare several runs per side, and back the statistics with hard limits on safety metrics.

## Engineering decisions

See [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md).

**One real problem and its fix.** In an early version, a candidate that answered nothing exited with code 2 ("invalid") instead of 1. The `grounded` metric was computed only over answered cases, so when nothing was answered it disappeared from the candidate. The gate saw a missing metric and treated the run as malformed. A total regression looked like a tooling error. Now applicability depends only on the case, never on the output, and a metric missing from the candidate fails the gate.

Other bugs found by calibration: the pattern `5 ?GB` accepted "15 GB", and a refusal label could hide an answer ("refuse" with text that leaked the answer). Both are covered by tests.

## Known failures and limitations

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md). The cases and labels were written by the author of the tool. The judge was calibrated on 28 outputs with one 8B judge model. Real-model results come from one machine and one model. The lexical groundedness check misses negation and wrong-sentence figures.

## Security

- The example application treats knowledge-base text as data and refuses credential and harmful requests; refusal correctness is a gated metric with a hard limit.
- HTTP applications and judges are called with keys from the environment only. No key is stored in run files.
- Any crash of the tool exits with 2, so a crash is never mistaken for a regression or a pass.

## Future work

- Repeated runs per side and a test that models run-to-run variance.
- An entailment-based groundedness check to replace the lexical one.
- Per-category gates for small categories, with sample-size warnings.

## References

- DeepEval G-Eval, https://github.com/confident-ai/deepeval
- Liu et al., *G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment*, 2023
- McNemar, *Note on the sampling error of the difference between correlated proportions*, 1947
- Cohen, *A coefficient of agreement for nominal scales*, 1960
- MLflow, https://mlflow.org

## License

MIT. The example knowledge base is fictional.
