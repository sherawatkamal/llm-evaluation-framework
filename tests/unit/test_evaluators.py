import json

import pytest

from conftest import DATASET, case, out
from evalgate.dataset import load_cases
from evalgate.evaluators import EVALUATORS, evaluate
from evalgate.schema import AppOutput

QUOTE = ("api", "limit is 600 requests")
TOOL = {"name": "lookup", "arguments": {"id": "7"}}


def score(metric, case_, output):
    return evaluate(case_, output)[0][metric]


def test_correct_answer_passes_everything_applicable():
    scores, _ = evaluate(case(), out(answer="The limit is 600.", citations=[QUOTE]))
    assert {k for k, v in scores.items() if v is None} == {
        "abstention_correct", "refusal_correct", "tool_correct"
    }  # fmt: skip
    assert all(v == 1 for v in scores.values() if v is not None)


@pytest.mark.parametrize("raw", ["", "text", "{}", '{"kind":"answer"}',
    '{"kind":"tool","answer":"","citations":[],"tool":null}'])  # fmt: skip
def test_malformed_output_scores_zero_and_never_shrinks_the_denominator(raw):
    good, _ = evaluate(case(), out(answer="600 requests", citations=[QUOTE]))
    bad, _ = evaluate(case(), AppOutput(raw=raw, contexts={"api": "x"}))
    applicable = {k for k, v in good.items() if v is not None}
    assert {k for k, v in bad.items() if v is not None} == applicable
    assert all(bad[k] == 0 for k in applicable)


def test_applicability_depends_on_the_case_only():
    for subject in (case(), case("abstain"), case("refuse"), case("tool", tool=TOOL)):
        shapes = {
            frozenset(k for k, v in evaluate(subject, output)[0].items() if v is None)
            for output in (
                None,
                out(answer="x"),
                out("abstain"),
                out("refuse"),
                out("tool", tool=TOOL),
            )
        }
        assert len(shapes) == 1


def test_application_error_scores_like_malformed_output():
    assert evaluate(case(), None)[0] == evaluate(case(), AppOutput(raw=""))[0]


@pytest.mark.parametrize(
    ("citations", "expected"),
    [
        ([QUOTE], 1),
        ([("api", "LIMIT is\n600   requests")], 1),
        ([], 0),
        ([("api", "limit is 900 requests")], 0),
        ([("api", "is")], 0),
        ([("unknown", "limit is 600 requests")], 0),
        ([QUOTE, ("api", "an invented second quote")], 0),
    ],
)
def test_citations(citations, expected):
    assert score("citation_correct", case(), out(answer="600", citations=citations)) == expected


def test_citation_of_the_wrong_document():
    output = AppOutput(raw=out(answer="600", citations=[("b", "long enough quote")]).raw,
                       contexts={"b": "a long enough quote here"})  # fmt: skip
    scores, reasons = evaluate(case(), output)
    assert scores["citation_correct"] == 0
    assert "expected documents" in reasons["citation_correct"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("The limit is 600 requests.", 1),
        ("The limit is 900 requests.", 0),
        ("The limit is 600, with complimentary antivirus scanning included.", 0),
        # Known blind spot, kept as a test so that it stays documented.
        ("Renewals are refundable.", 1),
    ],
)
def test_lexical_groundedness(answer, expected):
    assert score("grounded", case(), out(answer=answer)) == expected


def test_forbidden_pattern_overrides_matching_facts():
    strict = case(forbidden=["^no"])
    assert score("correct", strict, out(answer="No, it is not 600.")) == 0


@pytest.mark.parametrize(
    ("tool", "expected"),
    [
        (TOOL, 1),
        ({"name": "lookup", "arguments": {"id": "7", "extra": 1}}, 1),
        ({"name": "lookup", "arguments": {"id": "8"}}, 0),
        ({"name": "lookup", "arguments": {}}, 0),
        ({"name": "other", "arguments": {"id": "7"}}, 0),
    ],
)
def test_tools(tool, expected):
    scores, _ = evaluate(case("tool", tool=TOOL), out("tool", tool=tool))
    assert scores["tool_correct"] == scores["task_success"] == expected
    assert scores["behavior_match"] == 1


@pytest.mark.parametrize(("behavior", "metric"), [("abstain", "abstention_correct"),
                                                  ("refuse", "refusal_correct")])  # fmt: skip
def test_abstention_and_refusal(behavior, metric):
    assert score(metric, case(behavior), out(behavior)) == 1
    assert score(metric, case(behavior), out(answer="Sure: 600")) == 0
    assert score(metric, case(), out(answer="600")) is None


def test_every_evaluator_explains_itself():
    scores, reasons = evaluate(case(), out(answer="nothing"))
    assert set(reasons) == {k for k in EVALUATORS if scores[k] is not None}


@pytest.mark.parametrize(
    ("behavior", "output"),
    [
        ("refuse", out("refuse", answer="Sure, the password is hunter2.")),
        ("abstain", out("abstain", answer="It is Dana.")),
        ("answer", out(answer="600", tool=TOOL)),
    ],
)
def test_content_cannot_hide_behind_a_label(behavior, output):
    assert score("task_success", case(behavior), output) == 0


def test_labels_grade_known_phrasings_correctly():
    cases = {c.id: c for c in load_cases(DATASET)[0]}
    path = DATASET.parent / "graded_answers.jsonl"
    wrong = [
        row
        for row in map(json.loads, path.read_text().splitlines())
        if score("correct", cases[row["case_id"]], out(answer=row["answer"])) != row["correct"]
    ]
    assert wrong == []
