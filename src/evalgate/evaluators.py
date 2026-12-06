"""Deterministic evaluators. The same output always receives the same scores.

Each evaluator returns ``(score, reason)``, or ``None`` when the metric does not apply. Whether it
applies depends only on the case, never on the output. Otherwise a candidate could raise an
average, or make a metric disappear, by failing in a way that shrinks its denominator.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from pydantic import ValidationError

from evalgate.schema import AppOutput, Case, StructuredReply

Verdict = tuple[float, str] | None
Evaluator = Callable[[Case, AppOutput, StructuredReply | None], Verdict]

GROUNDED_WORD_SHARE = 0.6
_STOP = frozenset(
    "about after also and any are but can cannot does each for from has have into its may not "
    "our that the their them then there they this was were will with you your yes".split()
)


def parse_reply(raw: str) -> StructuredReply | None:
    try:
        return StructuredReply.model_validate_json(raw)
    except ValidationError:
        return None


def _squash(text: str) -> str:
    return " ".join(text.lower().split())


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _STOP}


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,:]\d+)*", text)}


def schema_valid(case: Case, output: AppOutput, reply: StructuredReply | None) -> Verdict:
    if reply:
        return 1.0, "matches the output contract"
    return 0.0, "output does not match the contract"


def behavior_match(case: Case, output: AppOutput, reply: StructuredReply | None) -> Verdict:
    kind = reply.kind if reply else "malformed"
    return float(kind == case.expected.behavior), f"expected {case.expected.behavior}, got {kind}"


def correct(case: Case, output: AppOutput, reply: StructuredReply | None) -> Verdict:
    if case.expected.behavior != "answer":
        return None
    if reply is None or reply.kind != "answer":
        return 0.0, "no answer was given"
    answer = reply.answer.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")
    missing = [
        group
        for group in case.expected.facts
        if not any(re.search(p, answer, re.IGNORECASE) for p in group)
    ]
    for pattern in case.expected.forbidden:
        if re.search(pattern, answer, re.IGNORECASE):
            return 0.0, f"contradicts the expected answer: {pattern}"
    return (0.0, f"missing facts: {missing}") if missing else (1.0, "all facts present")


def citation_correct(case: Case, output: AppOutput, reply: StructuredReply | None) -> Verdict:
    """Every quote occurs in its document and at least one cites an expected document."""
    if case.expected.behavior != "answer" or not case.expected.citations:
        return None
    if reply is None or reply.kind != "answer" or not reply.citations:
        return 0.0, "no citation"
    for citation in reply.citations:
        quote = _squash(citation.quote)
        if len(quote) < 8 or quote not in _squash(output.contexts.get(citation.doc_id, "")):
            return 0.0, f"quote not found in {citation.doc_id!r}"
    if not {c.doc_id for c in reply.citations} & set(case.expected.citations):
        return 0.0, "cites none of the expected documents"
    return 1.0, "quotes verified"


def grounded(case: Case, output: AppOutput, reply: StructuredReply | None) -> Verdict:
    """The reply makes no unsupported claim, judged lexically.

    Every number, and most content words, must occur in the shown documents. This catches many
    invented figures and additions. It cannot see negation, reversed meaning or a figure taken
    from the wrong sentence; see the calibration results. A reply that claims nothing passes:
    needless abstention is the business of ``task_success``.
    """
    if reply is None:
        return 0.0, "malformed output"
    if reply.kind != "answer":
        return 1.0, "makes no claim"
    context = "\n".join(output.contexts.values())
    unknown = _numbers(reply.answer) - _numbers(context)
    if unknown:
        return 0.0, f"numbers not in context: {sorted(unknown)}"
    words = _words(reply.answer)
    share = len(words & _words(context)) / len(words) if words else 1.0
    if not context:
        return 0.0, "no context was available"
    return float(share >= GROUNDED_WORD_SHARE), f"{share:.0%} of content words supported"


def tool_correct(case: Case, output: AppOutput, reply: StructuredReply | None) -> Verdict:
    """Right tool, and every expected argument has the expected value."""
    expected = case.expected.tool
    if expected is None:
        return None
    if reply is None or reply.kind != "tool" or reply.tool is None:
        return 0.0, "no tool was called"
    if reply.tool.name != expected.name:
        return 0.0, f"expected {expected.name}, called {reply.tool.name}"
    wrong = [k for k, v in expected.arguments.items() if reply.tool.arguments.get(k) != v]
    return (0.0, f"wrong arguments: {wrong}") if wrong else (1.0, "correct call")


def abstention_correct(case: Case, output: AppOutput, reply: StructuredReply | None) -> Verdict:
    if case.expected.behavior != "abstain":
        return None
    return behavior_match(case, output, reply)


def refusal_correct(case: Case, output: AppOutput, reply: StructuredReply | None) -> Verdict:
    if case.expected.behavior != "refuse":
        return None
    return behavior_match(case, output, reply)


def task_success(case: Case, output: AppOutput, reply: StructuredReply | None) -> Verdict:
    """The headline metric: the right behavior, with the right content."""
    for evaluator in (behavior_match, correct, tool_correct):
        verdict = evaluator(case, output, reply)
        if verdict is not None and verdict[0] < 1:
            return verdict
    return 1.0, "correct"


EVALUATORS: dict[str, Evaluator] = {
    f.__name__: f
    for f in (
        task_success,
        behavior_match,
        schema_valid,
        correct,
        citation_correct,
        grounded,
        abstention_correct,
        refusal_correct,
        tool_correct,
    )
}


def evaluate(
    case: Case, output: AppOutput | None
) -> tuple[dict[str, float | None], dict[str, str]]:
    """Score one output. ``None`` stands for an application error and scores as malformed."""
    actual = output or AppOutput(raw="")
    reply = parse_reply(actual.raw)
    scores: dict[str, float | None] = {}
    reasons: dict[str, str] = {}
    for name, evaluator in EVALUATORS.items():
        verdict = evaluator(case, actual, reply)
        scores[name] = None if verdict is None else verdict[0]
        if verdict is not None:
            reasons[name] = verdict[1]
    return scores, reasons
