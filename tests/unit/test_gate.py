import pytest

from conftest import make_run
from evalgate.gate import GateConfig, GateError, compare, load_config, paired_interval, to_markdown


def gate(metric="task_success", **rule) -> GateConfig:
    return GateConfig(metrics={metric: rule})


def test_identical_runs_pass():
    run = make_run([1, 0, 1, 1])
    verdict = compare(run, run, gate(max_regression=0.0))
    assert verdict.status == "pass"
    assert verdict.findings[0].interval == (0, 0)


def test_drop_of_exactly_the_tolerance_passes_and_more_fails():
    baseline = make_run([1] * 10)
    config = gate(max_regression=0.1)
    assert compare(baseline, make_run([1] * 9 + [0]), config).status == "pass"
    verdict = compare(baseline, make_run([1] * 8 + [0, 0]), config)
    assert verdict.status == "fail"
    assert [c.case_id for c in verdict.broken] == ["c008", "c009"]


def test_improvement_never_fails():
    verdict = compare(make_run([0, 0, 1]), make_run([1, 1, 1]), gate(max_regression=0.0))
    assert (verdict.status, verdict.fixed) == ("pass", ["c000", "c001"])


def test_small_drop_is_a_warning_when_significance_is_required():
    baseline, candidate = make_run([1] * 20), make_run([1] * 18 + [0] * 2)
    assert compare(baseline, candidate, gate(max_regression=0.05)).status == "fail"
    config = gate(max_regression=0.05, require_significance=True)
    assert compare(baseline, candidate, config).status == "warn"
    assert compare(baseline, make_run([1] * 8 + [0] * 12), config).status == "fail"


def test_limit_applies_even_without_a_regression():
    run = make_run([1, 0])
    config = gate(limit=0.8, max_regression=0.1, require_significance=True)
    assert compare(run, run, config).status == "fail"


def test_lower_is_better_and_relative_tolerance():
    baseline, slower = make_run([1, 1]), make_run([1, 1])
    slower.metrics["latency_p50_s"] = 1.4
    rule = {"metric": "latency_p50_s", "direction": "lower"}
    assert compare(baseline, slower, gate(**rule, max_regression_pct=50)).status == "pass"
    assert compare(baseline, slower, gate(**rule, max_regression_pct=30)).status == "fail"


def test_token_growth_uses_paired_values():
    baseline, candidate = make_run([1, 1]), make_run([1, 1])
    for r in candidate.results:
        r.output.input_tokens = 200
    candidate.metrics["mean_input_tokens"] = 200
    config = gate("mean_input_tokens", direction="lower", max_regression_pct=25)
    finding = compare(baseline, candidate, config).findings[0]
    assert (finding.status, finding.interval) == ("fail", (100, 100))


def test_incomparable_runs_are_errors_not_passes():
    run = make_run([1, 1])
    config = gate(max_regression=0.1)
    with pytest.raises(GateError, match="different datasets"):
        compare(run, make_run([1, 1], dataset_sha256="y"), config)
    with pytest.raises(GateError, match="different cases"):
        compare(run, make_run([1]), config)
    with pytest.raises(GateError, match="no metric"):
        compare(run, run, gate("unknown", max_regression=0.1))


@pytest.mark.parametrize("text", ["metrics: {}", "metrics: {a: {}}", "a: [",
    "metrics: {a: {max: 1}}", "metrics: {a: {max_regression: -1}}"])  # fmt: skip
def test_bad_configuration(tmp_path, text):
    path = tmp_path / "g.yaml"
    path.write_text(text)
    with pytest.raises(GateError, match="invalid gate"):
        load_config(path)


def test_interval_is_reproducible_and_brackets_the_mean():
    config = gate(max_regression=0)
    values = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    low, high = paired_interval(values, config)
    assert (low, high) == paired_interval(values, config)
    assert low < sum(values) / 8 < high


def test_markdown_lists_broken_cases():
    text = to_markdown(compare(make_run([1]), make_run([0]), gate(max_regression=0)))
    assert "FAIL" in text
    assert "`c000` (t): because" in text
