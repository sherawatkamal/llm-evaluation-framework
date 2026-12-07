UV ?= uv
EVAL = --app examples.support_app.app:offline --dataset evaluation/datasets/support_cases.jsonl
EXPERIMENT = PYTHONPATH=. $(UV) run python evaluation/scripts/run_experiments.py

.PHONY: install check baseline gate demo-regression calibrate experiments-offline experiments-llm summarize ui

install:
	$(UV) sync --all-extras

check:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run mypy
	$(UV) run pytest --cov --cov-fail-under=85

baseline: # only after reviewing why the numbers changed
	$(UV) run evalgate run $(EVAL) --name offline-baseline --out evaluation/baselines/offline.json

gate:
	$(UV) run evalgate gate $(EVAL) --baseline evaluation/baselines/offline.json --gates gates.yaml

demo-regression: # exits with an error on purpose
	$(UV) run evalgate gate $(EVAL) --baseline evaluation/baselines/offline.json --gates gates.yaml \
		--set fault=inverted_retrieval

calibrate:
	PYTHONPATH=. $(UV) run python evaluation/scripts/calibrate_evaluators.py

experiments-offline:
	$(EXPERIMENT) offline

experiments-llm: # about 700 model calls; needs EVALGATE_MODEL and EVALGATE_BASE_URL
	$(EXPERIMENT) llm judge

summarize:
	$(EXPERIMENT) summarize

ui: # compare saved runs in the browser; no model calls
	$(UV) run streamlit run app/streamlit_app.py
