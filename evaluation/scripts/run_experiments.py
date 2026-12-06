"""Experiments on the gate itself.

offline    inject each fault into the deterministic application
llm        the same faults with a real model at temperature 0
noise      identical configurations sampled with different seeds: every alarm is false
judge      compare the model judge with labelled outputs
summarize  recompute every table and plot from saved runs, without model calls
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import httpx
from calibrate_evaluators import labelled

from evalgate import runner
from evalgate.evaluators import grounded, parse_reply
from evalgate.gate import GateConfig, compare, load_config
from evalgate.judge import build_judge
from evalgate.schema import AppOutput, Run

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evaluation/datasets/support_cases.jsonl"
RUNS = ROOT / "evaluation/results/runs"
RESULTS = ROOT / "evaluation/results"
FAULTS = ("none", "reduced_retrieval", "no_citations", "wrong_tool", "degraded_prompt")
SEEDS = range(1, 7)
APP = "examples.support_app.app"


def record(name: str, factory: str, **config: object) -> None:
    run = runner.run(name, f"{APP}:{factory}", config, DATASET)
    if factory == "llm":
        run.environment["model"] = os.environ["EVALGATE_MODEL"]
    runner.save(run, RUNS / f"{name}.json")
    print(name, {k: round(v, 3) for k, v in run.metrics.items()}, flush=True)


def complete(prompt: str) -> str:
    response = httpx.post(
        os.environ.get("EVALGATE_BASE_URL", "http://127.0.0.1:8080/v1") + "/chat/completions",
        json={
            "model": os.environ["EVALGATE_MODEL"],
            "temperature": 0,
            "max_tokens": 400,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=180,
    )
    response.raise_for_status()
    return str(response.json()["choices"][0]["message"]["content"])


def run_judge() -> None:
    judge = build_judge(complete, os.environ["EVALGATE_MODEL"])
    rows = []
    for row in labelled():
        if "grounded" not in row["verdicts"]:
            continue
        reply = parse_reply(row["raw_output"])
        assert reply is not None  # noqa: S101
        lexical = grounded(
            row["case"], AppOutput(raw=row["raw_output"], contexts=row["contexts"]), reply
        )
        try:
            verdict = judge(reply.answer, list(row["contexts"].values()))
            score, reason = verdict.score, verdict.reason
        except Exception as exc:
            score, reason = None, f"{type(exc).__name__}: {exc}"[:300]
        rows.append(
            {
                "id": row["id"],
                "defect": row["defect"],
                "answer": reply.answer,
                "label": row["verdicts"]["grounded"],
                "lexical": bool(lexical and lexical[0]),
                "judge_score": score,
                "judge_reason": reason,
            }
        )
        print(rows[-1]["id"], rows[-1]["label"], score, flush=True)
    payload = {"model": os.environ["EVALGATE_MODEL"], "rows": rows}
    (RESULTS / "judge_calibration.json").write_text(json.dumps(payload, indent=2) + "\n")


def relax(config: GateConfig) -> GateConfig:
    """The same thresholds without the significance requirement."""
    rules = {
        m: r.model_copy(update={"require_significance": False}) for m, r in config.metrics.items()
    }
    return config.model_copy(update={"metrics": rules})


def quality_only(config: GateConfig) -> GateConfig:
    """Drops latency, which depends on what else the machine was doing."""
    rules = {m: r for m, r in config.metrics.items() if m != "latency_p50_s"}
    return config.model_copy(update={"metrics": rules})


def kappa(pairs: list[tuple[bool, bool]]) -> float:
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    p, q = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    chance = p * q + (1 - p) * (1 - q)
    return (observed - chance) / (1 - chance) if chance < 1 else 1.0


def summarize() -> None:
    def load(name: str) -> Run:
        return runner.load_run(RUNS / f"{name}.json")

    out: dict[str, object] = {}
    for kind, gates in (("offline", "gates.yaml"), ("llm", "gates.llm.yaml")):
        config = quality_only(load_config(ROOT / gates))
        baseline = load(f"{kind}-none")
        table = []
        for fault in FAULTS[1:]:
            candidate = load(f"{kind}-{fault}")
            verdict = compare(baseline, candidate, config)
            table.append(
                {
                    "fault": fault,
                    "status": verdict.status,
                    "task_success": candidate.metrics["task_success"],
                    "failed_metrics": [f.metric for f in verdict.findings if f.status == "fail"],
                    "warned_metrics": [f.metric for f in verdict.findings if f.status == "warn"],
                    "newly_failing": len(verdict.broken),
                }
            )
        out[kind] = {"baseline": baseline.metrics, "faults": table}

    strict = quality_only(load_config(ROOT / "gates.llm.yaml"))
    samples = [load(f"noise-seed{s}") for s in SEEDS]
    pairs = list(itertools.permutations(samples, 2))
    out["noise"] = {
        "runs": len(samples),
        "ordered_pairs": len(pairs),
        "task_success": [r.metrics["task_success"] for r in samples],
        "false_alarms_threshold_only": sum(
            compare(a, b, relax(strict)).status == "fail" for a, b in pairs
        ),
        "false_alarms_with_significance": sum(
            compare(a, b, strict).status == "fail" for a, b in pairs
        ),
        "cases_that_flip": sum(
            len({r.results[i].scores["task_success"] for r in samples}) > 1
            for i in range(len(samples[0].results))
        ),
    }
    judged = json.loads((RESULTS / "judge_calibration.json").read_text())
    usable = [r for r in judged["rows"] if r["judge_score"] is not None]
    judge_pairs = [(r["label"], r["judge_score"] >= 0.5) for r in usable]
    lexical_pairs = [(r["label"], r["lexical"]) for r in judged["rows"]]
    either = [(r["label"], r["lexical"] and r["judge_score"] >= 0.5) for r in usable]

    def describe(p: list[tuple[bool, bool]]) -> dict[str, float | int]:
        bad = [x for x in p if not x[0]]
        good = [x for x in p if x[0]]
        return {
            "n": len(p),
            "agreement": sum(a == b for a, b in p) / len(p),
            "kappa": kappa(p),
            "defects_caught": sum(not b for _, b in bad),
            "defects": len(bad),
            "false_flags": sum(not b for _, b in good),
            "sound": len(good),
        }

    out["judge"] = {
        "model": judged["model"],
        "unparseable": len(judged["rows"]) - len(usable),
        "judge": describe(judge_pairs),
        "lexical": describe(lexical_pairs),
        "flag_if_either_flags": describe(either),
        "judge_mistakes": [r for r in usable if r["label"] != (r["judge_score"] >= 0.5)],
    }
    (RESULTS / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "steps", nargs="+", choices=["offline", "llm", "noise", "judge", "summarize"]
    )
    steps = parser.parse_args().steps
    if {"llm", "noise", "judge"} & set(steps) and "EVALGATE_MODEL" not in os.environ:
        sys.exit("set EVALGATE_MODEL (and EVALGATE_BASE_URL) to a real model first")
    RUNS.mkdir(parents=True, exist_ok=True)
    for step in steps:
        if step in ("offline", "llm"):
            for fault in FAULTS:
                record(f"{step}-{fault}", step, fault=fault)
        elif step == "noise":
            for seed in SEEDS:
                record(f"noise-seed{seed}", "llm", temperature=0.7, seed=seed)
        elif step == "judge":
            run_judge()
        else:
            summarize()


if __name__ == "__main__":
    main()
