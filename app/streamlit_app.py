"""Run viewer: ``streamlit run app/streamlit_app.py``. Reads saved runs; calls no model."""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from evalgate import runner
from evalgate.dataset import load_cases
from evalgate.gate import compare, load_config

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation/datasets/support_cases.jsonl"
RUNS = sorted((ROOT / "evaluation/results/runs").glob("*.json"))
BASELINES = sorted((ROOT / "evaluation/baselines").glob("*.json"))

st.set_page_config(page_title="Evaluation gate", layout="wide")


def plain(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+!|<>~$:-])", r"\\\1", " ".join(str(text).split()))


files = BASELINES + RUNS
names = [str(p.relative_to(ROOT)) for p in files]
with st.sidebar:
    st.header("Compare two saved runs")
    base = st.selectbox("Baseline", names, 0)
    fault = "evaluation/results/runs/offline-inverted_retrieval.json"
    cand = st.selectbox("Candidate", names, names.index(fault) if fault in names else 0)
    gates = st.selectbox("Gate rules", ["gates.yaml", "gates.llm.yaml"])
    st.caption("Both runs are re-scored with the current evaluators before comparing.")

cases, _ = load_cases(DATASET)
baseline = runner.rescore(runner.load_run(ROOT / base), cases)
candidate = runner.rescore(runner.load_run(ROOT / cand), cases)
verdict = compare(baseline, candidate, load_config(ROOT / gates))

st.title(f"Evaluation gate: {verdict.status.upper()}")
st.caption(f"Baseline `{baseline.name}` · candidate `{candidate.name}` · "
           f"model {candidate.environment.get('model', 'offline application')}")  # fmt: skip
st.dataframe(
    [
        {
            "metric": f.metric,
            "baseline": round(f.baseline, 3),
            "candidate": None if f.candidate is None else round(f.candidate, 3),
            "worsening": None if f.worsening is None else round(f.worsening, 3),
            "p (sign test)": None if f.p_value is None else round(f.p_value, 3),
            "status": f.status,
            "reason": f.reason,
        }
        for f in verdict.findings
    ],
    hide_index=True,
)
st.subheader(f"Newly failing cases ({len(verdict.broken)})")
by_id = {r.case_id: r for r in candidate.results}
old = {r.case_id: r for r in baseline.results}
for change in verdict.broken:
    with st.expander(f"{change.case_id}: {plain(change.reason)}"):
        case = next(c for c in cases if c.id == change.case_id)
        st.markdown(f"**Input:** {plain(case.input)}")
        left, right = st.columns(2)
        for column, label, run in (
            (left, "Baseline output", old),
            (right, "Candidate output", by_id),
        ):
            output = run[change.case_id].output
            column.caption(label)
            column.code(output.raw if output else run[change.case_id].error or "", language="json")
if verdict.fixed:
    st.caption("Newly passing: " + ", ".join(verdict.fixed))
