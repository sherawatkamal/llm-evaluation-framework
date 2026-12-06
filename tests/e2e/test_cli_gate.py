"""The shipped baseline, gates and example application through the command line."""

import json

import pytest

from evalgate.cli import main

COMMON = ["--app", "examples.support_app.app:offline",
          "--dataset", "evaluation/datasets/support_cases.jsonl"]  # fmt: skip
GATE = [*COMMON, "--baseline", "evaluation/baselines/offline.json", "--gates", "gates.yaml"]


def test_unchanged_application_passes(in_repo, tmp_path, capsys):
    assert main(["gate", *GATE, "--out", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "verdict.json").read_text())["status"] == "pass"
    assert "Evaluation gate: PASS" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("fault", "metric"),
    [
        ("inverted_retrieval", "correct"),
        ("no_citations", "citation_correct"),
        ("wrong_tool", "tool_correct"),
        ("degraded_prompt", "refusal_correct"),
    ],
)
def test_each_controlled_degradation_is_rejected(in_repo, tmp_path, fault, metric):
    assert main(["gate", *GATE, "--set", f"fault={fault}", "--out", str(tmp_path)]) == 1
    verdict = json.loads((tmp_path / "verdict.json").read_text())
    assert metric in {f["metric"] for f in verdict["findings"] if f["status"] == "fail"}


def test_a_change_that_does_not_affect_results_passes(in_repo, tmp_path):
    """The offline application only uses its best document, so retrieving one instead of three
    changes nothing it returns. The gate judges outputs, not configuration."""
    args = ["gate", *GATE, "--set", "fault=shallow_retrieval", "--out", str(tmp_path)]
    assert main(args) == 0


def test_run_then_compare(in_repo, tmp_path):
    saved = tmp_path / "run.json"
    assert main(["run", *COMMON, "--out", str(saved)]) == 0
    args = ["compare", *GATE[2:]]
    assert main([*args, "--candidate", str(saved), "--out", str(tmp_path)]) == 0


@pytest.mark.parametrize(
    "change",
    [
        ["--baseline", "missing.json"],
        ["--gates", "missing.yaml"],
        ["--app", "missing:app"],
        ["--dataset", "missing.jsonl"],
        ["--set", "novalue"],
        ["--set", "fault=["],
        ["--app", "examples.support_app.app:llm"],
    ],
)
def test_invalid_invocations_exit_2_so_they_are_not_mistaken_for_results(
    in_repo, tmp_path, capsys, change, monkeypatch
):
    monkeypatch.delenv("EVALGATE_MODEL", raising=False)
    assert main(["gate", *GATE, *change, "--out", str(tmp_path)]) == 2
    assert "error:" in capsys.readouterr().err


def test_baseline_is_rescored_with_the_current_evaluators(in_repo, tmp_path):
    """A stored score that no longer matches the code must not influence the verdict."""
    stale = json.loads((in_repo / "evaluation/baselines/offline.json").read_text())
    for result in stale["results"]:
        result["scores"]["citation_correct"] = 0.0
    stale["metrics"]["citation_correct"] = 0.0
    path = tmp_path / "stale.json"
    path.write_text(json.dumps(stale))
    args = [*GATE, "--baseline", str(path), "--set", "fault=no_citations", "--out", str(tmp_path)]
    assert main(["gate", *args]) == 1
