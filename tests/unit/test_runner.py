import json

import httpx
import pytest

from conftest import DATASET, case, out
from evalgate.dataset import DatasetError, load_cases
from evalgate.judge import Judgement, first_json, judge_run
from evalgate.runner import AppLoadError, HTTPApplication, aggregate, load_app, run, run_cases


def test_crashing_application_is_recorded():
    def app(text):
        raise RuntimeError("boom")

    (result,) = run_cases(app, [case()])
    assert result.error == "RuntimeError: boom"
    assert result.scores["task_success"] == 0
    assert aggregate([result])[0]["error_rate"] == 1


def test_http_adapter():
    def handler(request):
        assert json.loads(request.content) == {"input": "hello"}
        return httpx.Response(200, json={"raw": "r", "input_tokens": 3})

    app = HTTPApplication("https://app.test/eval", transport=httpx.MockTransport(handler))
    assert app("hello").input_tokens == 3
    broken = HTTPApplication(
        "https://app.test", transport=httpx.MockTransport(lambda _: httpx.Response(500))
    )
    with pytest.raises(httpx.HTTPStatusError):
        broken("x")


def test_load_app_errors():
    assert isinstance(load_app("https://app.test", {}), HTTPApplication)
    for reference in ("nope:x", "json:nope", "json"):
        with pytest.raises(AppLoadError):
            load_app(reference, {})
    with pytest.raises(AppLoadError, match="rejected config"):
        load_app("examples.support_app.app:offline", {"fault": "unknown"})


def test_dataset_hash_ignores_order_but_not_content(tmp_path):
    lines = DATASET.read_text().splitlines()
    shuffled, edited = tmp_path / "s.jsonl", tmp_path / "e.jsonl"
    shuffled.write_text("\n\n".join(reversed(lines)))
    edited.write_text("\n".join(lines).replace("Free plan", "free plan", 1))
    original = load_cases(DATASET)[1]
    assert load_cases(shuffled)[1] == original
    assert load_cases(edited)[1] != original


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{",
        '{"id":"a","category":"x","input":"q","expected":{"behavior":"answer"}}',
        '{"id":"a","category":"x","input":"q","expected":{"behavior":"tool"}}',
        '{"id":"a","category":"x","input":"q","expected":{"behavior":"answer","facts":[["("]]}}',
        '{"id":"a","category":"x","input":"q","expected":{"behavior":"abstain"}}\n' * 2,
    ],
)
def test_invalid_datasets(tmp_path, text):
    path = tmp_path / "d.jsonl"
    path.write_text(text)
    with pytest.raises(DatasetError):
        load_cases(path)


def test_missing_dataset(tmp_path):
    with pytest.raises(DatasetError, match="cannot read"):
        load_cases(tmp_path / "none")


def test_judge_scores_are_separate_and_only_answers_are_judged():
    results = run_cases(lambda _: out(answer="600"), [case()])
    results += run_cases(lambda _: out("abstain"), [case("abstain")])
    base = run("r", "examples.support_app.app:offline", {}, DATASET)
    base.results = results
    seen = []
    judged = judge_run(base, lambda a, c: seen.append(a) or Judgement(0.2, "weak"))
    assert seen == ["600"]
    assert judged.metrics["judge_grounded"] == 0.5
    assert judged.results[0].scores["grounded"] == 1
    assert "judge_grounded" not in base.results[0].scores


def test_first_json():
    assert first_json('Result: {"a": 1} done') == {"a": 1}
    with pytest.raises(ValueError, match="no JSON"):
        first_json("none")
