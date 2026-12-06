"""Runs an application over a dataset and aggregates scores."""

from __future__ import annotations

import datetime as dt
import importlib
import json
import platform
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import httpx

from evalgate.dataset import DatasetError, load_cases
from evalgate.evaluators import EVALUATORS, evaluate
from evalgate.schema import AppOutput, Case, CaseResult, Run


class Application(Protocol):
    """Anything that answers one input. Implement this to evaluate your own system."""

    def __call__(self, text: str) -> AppOutput: ...


class AppLoadError(ValueError):
    """The application reference is wrong."""


class HTTPApplication:
    """Adapter for a deployed service: POST ``{"input": ...}``, receive an ``AppOutput``."""

    def __init__(
        self, url: str, timeout_s: float = 60, transport: httpx.BaseTransport | None = None
    ) -> None:
        self.url = url
        self.client = httpx.Client(timeout=timeout_s, transport=transport)

    def __call__(self, text: str) -> AppOutput:
        response = self.client.post(self.url, json={"input": text})
        response.raise_for_status()
        return AppOutput.model_validate(response.json())


def load_app(reference: str, config: dict[str, Any]) -> Application:
    """``http(s)://...`` or ``package.module:factory``. The factory receives ``config``."""
    if reference.startswith(("http://", "https://")):
        return HTTPApplication(reference, **config)
    module, _, name = reference.partition(":")
    try:
        factory: Callable[..., Application] = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError, ValueError) as exc:
        raise AppLoadError(f"cannot load {reference!r}: {exc}") from exc
    try:
        return factory(**config)
    except TypeError as exc:
        raise AppLoadError(f"{reference} rejected config {config}: {exc}") from exc


def aggregate(results: list[CaseResult]) -> tuple[dict[str, float], dict[str, int]]:
    metrics: dict[str, float] = {}
    counts: dict[str, int] = {}

    def put(name: str, values: list[float], reduce: Callable[[list[float]], float]) -> None:
        if values:
            metrics[name], counts[name] = reduce(values), len(values)

    # dict.fromkeys keeps a stable order: built-in metrics first, then any added by a judge.
    for name in dict.fromkeys([*EVALUATORS, *(n for r in results for n in r.scores)]):
        put(name, [s for r in results if (s := r.scores.get(name)) is not None], statistics.fmean)
    outputs = [r.output for r in results if r.output]
    put("error_rate", [float(r.error is not None) for r in results], statistics.fmean)
    put("latency_p50_s", [r.latency_s for r in results], statistics.median)
    for field in ("input_tokens", "output_tokens", "cost_usd"):
        values = [float(v) for o in outputs if (v := getattr(o, field)) is not None]
        put(f"mean_{field}", values, statistics.fmean)
    return metrics, counts


def run_cases(app: Application, cases: list[Case]) -> list[CaseResult]:
    results = []
    for case in cases:
        started = time.perf_counter()
        output, error = None, None
        try:
            output = app(case.input)
        except Exception as exc:
            # Any failure of the system under test is a result, not a crash of the evaluation.
            error = f"{type(exc).__name__}: {exc}"[:300]
        latency = time.perf_counter() - started
        scores, reasons = evaluate(case, output)
        results.append(
            CaseResult(
                case_id=case.id,
                category=case.category,
                output=output,
                error=error,
                latency_s=latency,
                scores=scores,
                reasons=reasons,
            )
        )
    return results


def rescore(run_: Run, cases: list[Case]) -> Run:
    """Apply the current evaluators to stored outputs. Scores added by a judge are kept.

    Stored scores go stale when an evaluator changes, and would then be compared with scores
    from different code.
    """
    by_id = {c.id: c for c in cases}
    updated = run_.model_copy(deep=True)
    for result in updated.results:
        if result.case_id not in by_id:
            raise DatasetError(f"run {run_.name!r} has an unknown case {result.case_id!r}")
        scores, reasons = evaluate(by_id[result.case_id], result.output)
        result.scores |= scores
        result.reasons |= reasons
    updated.metrics, updated.counts = aggregate(updated.results)
    return updated


def run(name: str, app_ref: str, config: dict[str, Any], dataset: Path) -> Run:
    cases, digest = load_cases(dataset)
    results = run_cases(load_app(app_ref, config), cases)
    metrics, counts = aggregate(results)
    return Run(
        name=name,
        app=app_ref,
        app_config=config,
        dataset_sha256=digest,
        created=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        environment={"python": platform.python_version(), "platform": platform.platform()},
        results=results,
        metrics=metrics,
        counts=counts,
    )


def save(run_: Run, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run_.model_dump(), indent=1) + "\n", encoding="utf-8")


def load_run(path: Path) -> Run:
    return Run.model_validate_json(path.read_text(encoding="utf-8"))
