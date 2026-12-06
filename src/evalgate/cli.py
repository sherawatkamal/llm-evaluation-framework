"""Command line. Exit codes: 0 pass or warn, 1 regression, 2 the comparison is invalid."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from evalgate import runner
from evalgate.dataset import load_cases
from evalgate.gate import GateError, Verdict, compare, load_config, to_markdown
from evalgate.schema import Run


def _settings(pairs: list[str]) -> dict[str, object]:
    config: dict[str, object] = {}
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if not separator:
            raise GateError(f"--set expects key=value, got {pair!r}")
        config[key] = yaml.safe_load(value)
    return config


def _execute(args: argparse.Namespace, out: Path) -> Run:
    result = runner.run(args.name, args.app, _settings(args.set), args.dataset)
    runner.save(result, out)
    if args.mlflow:
        from evalgate.tracking import log_run

        print(f"MLflow run {log_run(result, [out], args.mlflow, 'evalgate')}")
    for metric, value in result.metrics.items():
        print(f"{metric:22} {value:.3f}  (n={result.counts[metric]})")
    return result


def _gate(args: argparse.Namespace, candidate: Run) -> Verdict:
    cases, digest = load_cases(args.dataset)
    baseline = runner.load_run(args.baseline)
    for run in (baseline, candidate):
        if run.dataset_sha256 != digest:
            raise GateError(f"run {run.name!r} used another version of {args.dataset}")
    verdict = compare(
        runner.rescore(baseline, cases), runner.rescore(candidate, cases), load_config(args.gates)
    )
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict.json").write_text(verdict.model_dump_json(indent=2) + "\n")
    (out / "verdict.md").write_text(to_markdown(verdict))
    print(to_markdown(verdict))
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalgate")
    commands = parser.add_subparsers(dest="command", required=True)

    def app_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--app", required=True, help="module:factory or a URL")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--name", default="candidate")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        p.add_argument("--mlflow", metavar="URI", help="for example sqlite:///mlflow.db")

    run = commands.add_parser("run", help="evaluate an application and save the run")
    app_options(run)
    run.add_argument("--out", type=Path, required=True)
    gate = commands.add_parser("gate", help="evaluate an application and compare with a baseline")
    app_options(gate)
    check = commands.add_parser("compare", help="compare two saved runs")
    check.add_argument("--candidate", type=Path, required=True)
    check.add_argument("--dataset", type=Path, required=True)
    judge = commands.add_parser("judge", help="add model-judge scores to a saved run")
    judge.add_argument("--run", type=Path, required=True)
    judge.add_argument("--out", type=Path, required=True)
    for p in (gate, check):
        p.add_argument("--baseline", type=Path, required=True)
        p.add_argument("--gates", type=Path, required=True)
        p.add_argument("--out", type=Path, default=Path("evalgate-report"))
    args = parser.parse_args(argv)

    sys.path.insert(0, str(Path.cwd()))  # lets --app refer to modules in the working directory
    try:
        if args.command == "run":
            _execute(args, args.out)
            return 0
        if args.command == "judge":
            from evalgate.judge import build_judge, http_completion, judge_run

            judged = judge_run(runner.load_run(args.run), build_judge(*http_completion()))
            runner.save(judged, args.out)
            print(f"judge_grounded {judged.metrics['judge_grounded']:.3f}")
            return 0
        if args.command == "gate":
            candidate = _execute(args, args.out / "candidate.json")
        else:
            candidate = runner.load_run(args.candidate)
        verdict = _gate(args, candidate)
    except Exception as exc:
        # Python exits with 1 on a traceback, which would be mistaken for a regression.
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 1 if verdict.status == "fail" else 0
