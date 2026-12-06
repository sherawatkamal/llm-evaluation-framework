"""Regression detection: compares a candidate run with a baseline on the same cases."""

from __future__ import annotations

import math
import random
import statistics
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from evalgate.schema import Run, Strict

Status = Literal["pass", "warn", "fail"]


class GateError(ValueError):
    """The comparison would be meaningless. Never reported as a pass."""


class Rule(Strict):
    """``max_regression`` is absolute; ``max_regression_pct`` is relative to the baseline."""

    direction: Literal["higher", "lower"] = "higher"
    max_regression: float | None = Field(None, ge=0)
    max_regression_pct: float | None = Field(None, ge=0)
    limit: float | None = Field(None, description="hard bound on the candidate value")
    require_significance: bool = Field(
        False, description="warn instead of failing when an exact test cannot exclude noise"
    )

    @model_validator(mode="after")
    def _has_check(self) -> Rule:
        if self.max_regression is None and self.max_regression_pct is None and self.limit is None:
            raise ValueError("a rule needs max_regression, max_regression_pct or limit")
        return self


class GateConfig(Strict):
    confidence: float = Field(0.95, gt=0.5, lt=1)
    bootstrap_samples: int = Field(2000, ge=100)
    seed: int = 0
    max_broken_cases: int | None = Field(
        None, ge=0, description="cases that passed before and fail now; averages can hide them"
    )
    metrics: dict[str, Rule] = Field(min_length=1)


class Finding(BaseModel):
    metric: str
    status: Status
    baseline: float
    candidate: float | None
    worsening: float | None = Field(description="positive means the candidate is worse")
    interval: tuple[float, float] | None
    p_value: float | None
    reason: str


class CaseChange(BaseModel):
    case_id: str
    category: str
    reason: str


class Verdict(BaseModel):
    status: Status
    baseline: str
    candidate: str
    findings: list[Finding]
    broken: list[CaseChange]
    fixed: list[str]


def load_config(path: Path) -> GateConfig:
    try:
        return GateConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, ValueError) as exc:
        raise GateError(f"invalid gate configuration {path}: {exc}") from exc


def _per_case(run: Run, metric: str) -> dict[str, float]:
    """Per-case values for metrics that are means; empty for others."""
    values: dict[str, float] = {}
    for r in run.results:
        value: float | int | None
        if metric == "error_rate":
            value = float(r.error is not None)
        elif metric.startswith("mean_"):
            value = getattr(r.output, metric.removeprefix("mean_"), None) if r.output else None
        else:
            value = r.scores.get(metric)
        if value is not None:
            values[r.case_id] = float(value)
    return values


def paired_interval(differences: list[float], config: GateConfig) -> tuple[float, float]:
    """Percentile bootstrap over cases. Shown for orientation; it decides nothing."""
    rng = random.Random(config.seed)  # noqa: S311
    n = len(differences)
    means = sorted(
        statistics.fmean(rng.choices(differences, k=n)) for _ in range(config.bootstrap_samples)
    )
    tail = (1 - config.confidence) / 2
    last = len(means) - 1
    return means[round(tail * last)], means[round((1 - tail) * last)]


def sign_test(worse: int, better: int) -> float:
    """Exact one-sided p-value: the chance of at least ``worse`` losses among the changed cases.

    Equivalent to a one-sided exact McNemar test. It stays valid when few cases change, where a
    bootstrap interval is too narrow.
    """
    n = worse + better
    return float(sum(math.comb(n, k) for k in range(worse, n + 1)) / 2**n)


def _check(metric: str, rule: Rule, baseline: Run, candidate: Run, config: GateConfig) -> Finding:
    if metric not in baseline.metrics:
        raise GateError(f"run {baseline.name!r} has no metric {metric!r}")
    sign = 1 if rule.direction == "higher" else -1
    old, new = _per_case(baseline, metric), _per_case(candidate, metric)
    if metric not in candidate.metrics or old.keys() - new.keys():
        # Averages over different cases are not comparable, and losing data must not look good.
        return Finding(
            metric=metric,
            status="fail",
            baseline=baseline.metrics[metric],
            candidate=candidate.metrics.get(metric),
            worsening=None,
            interval=None,
            p_value=None,
            reason=f"no value for {len(old.keys() - new.keys())} cases that the baseline measured",
        )
    if old:
        before = statistics.fmean(old.values())
        after = statistics.fmean(new[i] for i in old)
    else:
        before, after = baseline.metrics[metric], candidate.metrics[metric]
    worsening = sign * (before - after)
    differences = [sign * (old[i] - new[i]) for i in sorted(old)]
    interval = paired_interval(differences, config) if differences else None
    p_value = None
    if set(old.values()) | set(new.values()) <= {0.0, 1.0} and differences:
        p_value = sign_test(sum(d > 0 for d in differences), sum(d < 0 for d in differences))
    if rule.require_significance and p_value is None:
        raise GateError(f"require_significance needs pass/fail scores, which {metric!r} is not")

    status: Status = "pass"
    reasons = []
    allowed = [a for a in (rule.max_regression,) if a is not None]
    if rule.max_regression_pct is not None:
        allowed.append(abs(before) * rule.max_regression_pct / 100)
    # The tolerance for floating point keeps a drop of exactly the allowed size a pass.
    if allowed and worsening > min(allowed) + 1e-9:
        reasons.append(f"worse by {worsening:.3g}, allowed {min(allowed):.3g}")
        noise = (
            rule.require_significance and p_value is not None and p_value > 1 - config.confidence
        )
        status = "warn" if noise else "fail"
        if noise:
            reasons.append(f"could be noise (p={p_value:.2f})")
    if rule.limit is not None and sign * (rule.limit - after) > 1e-9:
        reasons.append(f"violates the limit of {rule.limit:g}")
        status = "fail"
    return Finding(
        metric=metric,
        status=status,
        baseline=before,
        candidate=after,
        worsening=worsening,
        interval=interval,
        p_value=p_value,
        reason="; ".join(reasons) or "within tolerance",
    )


def compare(baseline: Run, candidate: Run, config: GateConfig) -> Verdict:
    if baseline.dataset_sha256 != candidate.dataset_sha256:
        raise GateError("the runs used different datasets; record a new baseline")
    old = {r.case_id: r for r in baseline.results}
    new = {r.case_id: r for r in candidate.results}
    if old.keys() != new.keys():
        raise GateError("the runs cover different cases")
    findings = [_check(m, r, baseline, candidate, config) for m, r in config.metrics.items()]
    broken, fixed = [], []
    for case_id in sorted(old):
        before, after = old[case_id].scores["task_success"], new[case_id].scores["task_success"]
        if before == 1 and after == 0:
            reason = new[case_id].error or new[case_id].reasons["task_success"]
            broken.append(
                CaseChange(case_id=case_id, category=new[case_id].category, reason=reason)
            )
        elif before == 0 and after == 1:
            fixed.append(case_id)
    order: list[Status] = ["pass", "warn", "fail"]
    status = max((f.status for f in findings), key=order.index)
    too_many = config.max_broken_cases is not None and len(broken) > config.max_broken_cases
    return Verdict(
        status="fail" if too_many else status,
        baseline=baseline.name,
        candidate=candidate.name,
        findings=findings,
        broken=broken,
        fixed=fixed,
    )


def to_markdown(verdict: Verdict) -> str:
    lines = [
        f"# Evaluation gate: {verdict.status.upper()}",
        "",
        f"Baseline `{verdict.baseline}`, candidate `{verdict.candidate}`.",
        "",
        "| Metric | Baseline | Candidate | Worsening (interval) | Status | Reason |",
        "|---|---|---|---|---|---|",
    ]
    for f in verdict.findings:
        interval = f" ({f.interval[0]:+.3f} to {f.interval[1]:+.3f})" if f.interval else ""
        change = "n/a" if f.worsening is None else f"{f.worsening:+.3f}{interval}"
        after = "n/a" if f.candidate is None else f"{f.candidate:.3f}"
        lines.append(
            f"| {f.metric} | {f.baseline:.3f} | {after} | {change} | {f.status} | {f.reason} |"
        )
    if verdict.broken:
        lines += ["", "## Newly failing cases", ""]
        lines += [f"- `{c.case_id}` ({c.category}): {c.reason}" for c in verdict.broken]
    if verdict.fixed:
        lines += ["", f"Newly passing: {', '.join(f'`{i}`' for i in verdict.fixed)}"]
    return "\n".join(lines) + "\n"
