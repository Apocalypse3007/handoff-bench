# HandoffBench. Recipes use the project venv (.venv) created by `uv venv --python 3.11`.
PY := $(firstword $(wildcard .venv/Scripts/python.exe .venv/bin/python) python)
HB := $(PY) -m handoffbench.cli

MODEL ?= local-qwen8b
RUN   ?= runs/test-$(MODEL)-asis

.PHONY: install download data episodes single-turn eval-dev eval-local eval-api baselines report test

install:
	uv pip install --python $(PY) -e ".[dev]"

download:
	bash scripts/download.sh

data:
	$(HB) data build

episodes:
	$(HB) episodes build

single-turn:
	$(HB) episodes single-turn

# A quick smoke run: ten dev episodes, never reported.
eval-dev:
	$(HB) eval --model $(MODEL) --split dev --limit 10

# The real thing. Batched and resumable: re-run the same command to carry on where it stopped.
eval-local:
	$(HB) eval --model $(MODEL) --split test --batch-size 25

# Needs a provider key in the environment; see `hb llm status`.
eval-api:
	$(HB) eval --model groq-oss-20b --split test --batch-size 25

baselines:
	$(HB) baselines --split test

report:
	$(HB) report --run $(MODEL)=$(RUN) --split test

test:
	$(PY) -m pytest -q
