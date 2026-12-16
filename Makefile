# HandoffBench. Recipes use the project venv (.venv) created by `uv venv --python 3.11`.
PY := $(firstword $(wildcard .venv/Scripts/python.exe .venv/bin/python) python)
HB := $(PY) -m handoffbench.cli

.PHONY: install download data episodes eval-local eval-api eval-baselines report figures test

install:
	uv pip install --python $(PY) -e ".[dev]"

download:
	bash scripts/download.sh

data:
	$(HB) data build

episodes:
	$(HB) episodes build

eval-local:
	$(HB) eval --provider ollama --split test

eval-api:
	$(HB) eval --provider api --split test

eval-baselines:
	$(HB) eval-baselines --split test

report:
	$(HB) report

figures:
	$(HB) figures

test:
	$(PY) -m pytest -q
