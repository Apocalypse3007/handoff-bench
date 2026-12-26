# HandoffBench. Recipes use the project venv (.venv) created by `uv venv --python 3.11`.
PY := $(firstword $(wildcard .venv/Scripts/python.exe .venv/bin/python) python)
HB := $(PY) -m handoffbench.cli

MODEL ?= local-qwen8b
KAGGLE_USER ?= ananysingh3007
RUN   ?= runs/test-$(MODEL)-asis

.PHONY: install install-rl download data episodes single-turn eval-dev eval-local eval-api \
        baselines report figures grpo-debug grpo-dataset grpo-push grpo-pull grpo-eval test

install:
	uv pip install --python $(PY) -e ".[dev]"

# Only for the GRPO phase: ~3 GB of torch. The training itself runs on a hosted T4, not here.
install-rl:
	uv pip install --python $(PY) -e ".[dev,rl]"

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

# The README's figures. Figure 7 needs a finished GRPO run and is skipped with a warning without one.
figures:
	$(HB) figures --run $(MODEL)=$(RUN) --split test

# 20 steps on the 0.5B model: proves the loop runs end to end before spending a hosted GPU session.
grpo-debug:
	$(HB) grpo train --debug --out runs/grpo-debug --limit 60

# Kaggle is the primary runner: a published 30 h/week quota you can actually see, where Colab's free
# cap is undocumented and cut us off mid-project. The Colab launcher stays as the no-phone-number
# fallback. `python -m kaggle`, not the kaggle.exe shim: uv hardcodes an absolute path into the shim,
# so it breaks whenever the repo folder is renamed.

# Stage and publish a new version of the private episode Dataset. Re-run after ANY prompt change:
# the rendered prompt is baked into the JSONL, so a stale Dataset trains on the old schema silently.
grpo-dataset:
	cp data/single_turn/train_single.jsonl data/single_turn/probe_single.jsonl \
	   data/single_turn/test_single.jsonl kaggle_upload/episodes/
	$(PY) -m kaggle datasets version -p kaggle_upload/episodes -m "episodes" --dir-mode skip

grpo-push:
	$(PY) -m kaggle kernels push -p notebooks/kaggle

grpo-pull:
	$(PY) -m kaggle kernels output $(KAGGLE_USER)/handoffbench-grpo -p runs/grpo

grpo-eval:
	$(HB) grpo report --result base=runs/grpo/eval_base.json --result grpo=runs/grpo/eval_grpo.json

test:
	$(PY) -m pytest -q
