"""Evaluate the evaluators: compare deterministic verdicts with known labels.

``labelled_outputs.jsonl`` holds recorded outputs whose defects were introduced on purpose, so
each verdict can be checked by reading one short document.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from evalgate.dataset import load_cases
from evalgate.evaluators import evaluate
from evalgate.schema import AppOutput
from examples.support_app.app import KB, retrieve

ROOT = Path(__file__).resolve().parents[2]


def labelled() -> list[dict]:
    cases = {c.id: c for c in load_cases(ROOT / "evaluation/datasets/support_cases.jsonl")[0]}
    rows = []
    path = ROOT / "evaluation/datasets/labelled_outputs.jsonl"
    for line in path.read_text().splitlines():
        row = json.loads(line)
        row["case"] = cases[row["case_id"]]
        # The same three documents the application would have shown.
        row["contexts"] = {d: KB[d] for d in retrieve(row["case"].input, 3)}
        rows.append(row)
    return rows


def main() -> int:
    table: dict[str, dict[str, int]] = {}
    disagreements = []
    for row in labelled():
        # Citations may point at other real documents, so the citation check sees all of them.
        for contexts in (row["contexts"], KB):
            output = AppOutput(raw=row["raw_output"], contexts=contexts)
            scores, reasons = evaluate(row["case"], output)
            for metric, label in row["verdicts"].items():
                if (metric == "citation_correct") != (contexts is KB):
                    continue
                predicted = bool(scores[metric])
                cell = table.setdefault(metric, {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
                # "Positive" means a defect was flagged.
                key = {(False, False): "tp", (True, False): "fp", (True, True): "tn",
                       (False, True): "fn"}[(label, predicted)]  # fmt: skip
                cell[key] += 1
                if predicted != label:
                    disagreements.append(
                        {"id": row["id"], "metric": metric, "defect": row["defect"],
                         "label": label, "predicted": predicted,
                         "reason": reasons.get(metric, ""), "output": row["raw_output"]}
                    )  # fmt: skip
    for metric, c in table.items():
        n = sum(c.values())
        print(f"{metric:18} n={n:3} accuracy={(c['tp'] + c['tn']) / n:.2f} {c}")
    for d in disagreements:
        print(f"- {d['id']} {d['metric']} ({d['defect']}): {d['reason']} | {d['output'][:120]}")
    out = ROOT / "evaluation/results/evaluator_calibration.json"
    out.write_text(
        json.dumps({"confusion": table, "disagreements": disagreements}, indent=2) + "\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
