"""Exercise DeepEval and MLflow for real where the extras are installed."""

import json

import pytest

from conftest import make_run


def test_deepeval_judge_runs_with_a_scripted_model():
    pytest.importorskip("deepeval")
    from evalgate.judge import build_judge

    prompts = []

    def complete(prompt):
        prompts.append(prompt)
        return "Here: " + json.dumps({"reason": "different number", "score": 0})

    verdict = build_judge(complete, "scripted")("The limit is 900.", ["The limit is 600."])
    assert verdict.score == 0
    assert "different number" in verdict.reason
    assert "The limit is 900." in prompts[-1]
    assert "The limit is 600." in prompts[-1]


def test_mlflow_tracking(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from evalgate.tracking import log_run

    monkeypatch.chdir(tmp_path)
    artifact = tmp_path / "run.json"
    artifact.write_text("{}")
    run = make_run([1, 0], app_config={"fault": "none"})
    run_id = log_run(run, [artifact], f"sqlite:///{tmp_path / 'm.db'}", "t")
    stored = mlflow.get_run(run_id)
    assert stored.data.metrics["task_success"] == 0.5
    assert stored.data.params["app.fault"] == "none"
    assert stored.data.tags["dataset_sha256"] == "x"
