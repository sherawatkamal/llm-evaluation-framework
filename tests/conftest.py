from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evalgate.runner import aggregate
from evalgate.schema import AppOutput, Case, CaseResult, Run

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation/datasets/support_cases.jsonl"
DOC = "The limit is 600 requests per minute. Renewals are not refundable."


def raw(kind: str = "answer", answer: str = "", citations: Any = (), tool: Any = None) -> str:
    cited = [{"doc_id": d, "quote": q} for d, q in citations]
    return json.dumps({"kind": kind, "answer": answer, "citations": cited, "tool": tool})


def out(*args: Any, **kwargs: Any) -> AppOutput:
    return AppOutput(raw=raw(*args, **kwargs), contexts={"api": DOC})


def case(behavior: str = "answer", **expected: Any) -> Case:
    if behavior == "answer":
        expected = {"facts": [[r"\b600\b"]], "citations": ["api"], **expected}
    return Case(id="c", category="t", input="q", expected={"behavior": behavior, **expected})


def make_run(successes: list[int], name: str = "r", **overrides: Any) -> Run:
    results = [
        CaseResult(
            case_id=f"c{i:03}",
            category="t",
            output=AppOutput(raw="", input_tokens=100),
            latency_s=1.0,
            scores={"task_success": float(s)},
            reasons={"task_success": "because"},
        )
        for i, s in enumerate(successes)
    ]
    metrics, counts = aggregate(results)
    fields: dict[str, Any] = {
        "name": name, "app": "a", "dataset_sha256": "x", "created": "now", "environment": {},
        "results": results, "metrics": metrics, "counts": counts,
    }  # fmt: skip
    return Run(**{**fields, **overrides})


@pytest.fixture
def in_repo(monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(ROOT)
    return ROOT
