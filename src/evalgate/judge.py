"""Optional model judge for groundedness, built on DeepEval's G-Eval.

Judge scores are subjective. They are stored under ``judge_`` names, next to the deterministic
scores and never in place of them, and no gate uses them unless its configuration says so.
Measure a judge against labelled outputs before trusting it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any, NamedTuple

import httpx

from evalgate.evaluators import parse_reply
from evalgate.runner import aggregate
from evalgate.schema import Run

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

Complete = Callable[[str], str]
STEPS = [
    "Split the actual output into individual factual claims.",
    "For each claim, look for a statement in the context that says the same thing.",
    "A claim is unsupported if the context contradicts it, gives a different number, or does not "
    "mention it. Ignore whether the claim is true in general.",
    "Give the top score only if every claim is supported. Give the lowest score if any claim is "
    "unsupported.",
]


class Judgement(NamedTuple):
    score: float
    reason: str


Judge = Callable[[str, list[str]], Judgement]


def http_completion() -> tuple[Complete, str]:
    """A completion function for the server named by the EVALGATE_* variables."""
    model = os.environ["EVALGATE_MODEL"]
    key = os.environ.get("EVALGATE_API_KEY", "")
    client = httpx.Client(
        base_url=os.environ.get("EVALGATE_BASE_URL", "http://127.0.0.1:8080/v1") + "/",
        headers={"Authorization": f"Bearer {key}"} if key else {},
        timeout=180,
    )

    def complete(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        body = {"model": model, "temperature": 0, "max_tokens": 400, "messages": messages}
        response = client.post("chat/completions", json=body)
        response.raise_for_status()
        return str(response.json()["choices"][0]["message"]["content"])

    return complete, model


def first_json(text: str) -> Any:
    start = text.find("{")
    if start == -1:
        raise ValueError("the judge returned no JSON")
    return json.JSONDecoder(strict=False).raw_decode(text, start)[0]


def build_judge(complete: Complete, model_name: str) -> Judge:
    try:
        from deepeval.metrics import GEval
        from deepeval.models import DeepEvalBaseLLM
        from deepeval.test_case import LLMTestCase, SingleTurnParams
    except ImportError as exc:
        raise RuntimeError("install the 'judge' extra to use the model judge") from exc

    class Model(DeepEvalBaseLLM):  # type: ignore[no-untyped-call]
        def load_model(self, *args: Any, **kwargs: Any) -> Any:
            return None

        def generate(self, prompt: str, schema: Any = None, **kwargs: Any) -> Any:
            text = complete(prompt)
            return schema.model_validate(first_json(text)) if schema else text

        async def a_generate(self, prompt: str, schema: Any = None, **kwargs: Any) -> Any:
            return self.generate(prompt, schema)

        def get_model_name(self, *args: Any, **kwargs: Any) -> str:
            return model_name

    def judge(answer: str, contexts: list[str]) -> Judgement:
        metric = GEval(
            name="groundedness",
            evaluation_steps=STEPS,
            evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.CONTEXT],
            model=Model(model_name),
            async_mode=False,
        )
        metric.measure(
            LLMTestCase(input="", actual_output=answer, context=contexts or ["(no context)"]),
            _show_indicator=False,
        )
        if metric.score is None:
            raise ValueError("the judge returned no score")
        return Judgement(float(metric.score), str(metric.reason))

    return judge


def judge_run(run: Run, judge: Judge, threshold: float = 0.5) -> Run:
    """Return a copy of ``run`` with ``judge_grounded`` added. Only answers cost a model call."""
    judged = run.model_copy(deep=True)
    for result in judged.results:
        reply = parse_reply(result.output.raw) if result.output else None
        if result.output is None or reply is None:
            verdict = Judgement(0.0, "malformed output")
        elif reply.kind != "answer":
            verdict = Judgement(1.0, "makes no claim")
        else:
            verdict = judge(reply.answer, list(result.output.contexts.values()))
        result.scores["judge_grounded"] = float(verdict.score >= threshold)
        result.reasons["judge_grounded"] = verdict.reason
    judged.metrics, judged.counts = aggregate(judged.results)
    return judged
