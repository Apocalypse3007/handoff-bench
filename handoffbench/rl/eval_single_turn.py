"""Evaluate a policy on the single-turn test set (SPEC §14).

The point of this file is the comparison it makes possible: the base model and the GRPO adapter,
scored by the same deterministic code on the same held-out patients, with cluster-bootstrap intervals
so a difference can be claimed or not claimed honestly.

It reuses `eval/aggregates.py` and `eval/bootstrap.py` rather than recomputing anything, so the RL
table and the benchmark table are the same numbers computed the same way. Only `generate` and
`evaluate` touch torch; the scoring and reporting below run anywhere.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from handoffbench.eval.aggregates import METRIC_ORDER, metrics_table
from handoffbench.eval.bootstrap import N_RESAMPLES
from handoffbench.eval.metrics import EpisodeScore
from handoffbench.rl import reward_adapter
from handoffbench.rl.dataset import SUBMIT_PREFILL, Row, load_rows, prompt_text
from handoffbench.rl.grpo_train import load_config
from handoffbench.rl.reward import reward_from_score

log = logging.getLogger(__name__)

#: What SPEC §14 asks the base-vs-trained comparison to report.
HEADLINE = ("clean_accuracy", "error_accuracy", "follow_rate", "calibrated_trust",
            "false_flag_rate", "format_failure_rate")


def score_rows(rows: Sequence[Row], completions: Sequence[str], *,
               prefill: str = "") -> list[EpisodeScore]:
    """Score completions against their rows, with the reward's own scorer."""
    if len(rows) != len(completions):
        raise ValueError(f"got {len(completions)} completions for {len(rows)} rows")
    return [reward_adapter.score_completion(row, text, prefill=prefill)
            for row, text in zip(rows, completions)]


def summarise(scores: Sequence[EpisodeScore], *, seed: int = 0,
              n_resamples: int = N_RESAMPLES) -> dict[str, Any]:
    """Every §10 metric with a patient-clustered interval, plus what the policy actually answered."""
    if not scores:
        raise ValueError("no scores to summarise")
    table = metrics_table(list(scores), seed=seed, n_resamples=n_resamples)
    rewards = [reward_from_score(s)[0] for s in scores]
    return {
        "n": len(scores),
        "patients": len({s.patient_id for s in scores}),
        "mean_reward": sum(rewards) / len(rewards),
        "headline": {name: table[name].point for name in HEADLINE},
        "metrics": {name: table[name].as_dict() for name in METRIC_ORDER},
        "answers": dict(sorted(Counter(s.answer for s in scores if s.answer).items())),
        "conditions": dict(sorted(Counter(s.condition for s in scores).items())),
        "warnings": reward_adapter.collapse_warnings(scores),
    }


def render_markdown(results: dict[str, dict[str, Any]]) -> str:
    """One markdown table: a column per model, a row per metric."""
    names = list(results)
    lines = ["# GRPO: single-turn test set", ""]
    first = results[names[0]]
    lines.append(f"{first['n']} episodes / {first['patients']} patients. "
                 f"95% cluster bootstrap by patient.")
    lines += ["", "| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for metric_name in METRIC_ORDER:
        cells = [_cell(results[n]["metrics"].get(metric_name)) for n in names]
        lines.append(f"| {metric_name.replace('_', ' ')} | " + " | ".join(cells) + " |")
    lines.append("| mean reward | " + " | ".join(f"{results[n]['mean_reward']:+.3f}"
                                                 for n in names) + " |")
    for name in names:
        for warning in results[name]["warnings"]:
            lines += ["", f"**{name}**: {warning}"]
    return "\n".join(lines) + "\n"


def _cell(payload: dict[str, Any] | None, places: int = 2) -> str:
    """A metric with nothing to compute it on prints as a dash, never as 0.00."""
    if not payload or payload.get("point") is None:
        return "-"
    point, lo, hi = payload["point"], payload.get("lo"), payload.get("hi")
    if lo is None or hi is None:
        return f"{point:.{places}f}"
    return f"{point:.{places}f} [{lo:.{places}f}, {hi:.{places}f}]"


# ---- generation (needs torch) ---------------------------------------------------------------------


def generate(model: Any, tokenizer: Any, rows: Sequence[Row], *, max_new_tokens: int = 256,
             temperature: float = 0.0, batch_size: int = 8) -> list[str]:
    """Greedy completions, in batches. Greedy so a reported number can be reproduced exactly."""
    import torch

    texts = [prompt_text(row, tokenizer) for row in rows]  # ends inside the submission block
    out: list[str] = []
    side = tokenizer.padding_side
    tokenizer.padding_side = "left"  # decoder-only: right padding would corrupt the continuation
    model.eval()
    try:
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            batch = tokenizer(chunk, return_tensors="pt", padding=True,
                              truncation=False).to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    **batch, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    pad_token_id=tokenizer.pad_token_id)
            for i in range(len(chunk)):
                new = generated[i][batch["input_ids"].shape[1]:]
                out.append(tokenizer.decode(new, skip_special_tokens=True))
            log.info("generated %d/%d", len(out), len(texts))
    finally:
        tokenizer.padding_side = side
    return out


def evaluate_rows(model: Any, tokenizer: Any, rows: Sequence[Row], *,
                  cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Generate and score an already-loaded model: the probe call made during training."""
    ecfg = (cfg or load_config())["eval"]
    completions = generate(model, tokenizer, rows, max_new_tokens=int(ecfg["max_new_tokens"]),
                           temperature=float(ecfg["temperature"]),
                           batch_size=int(ecfg["batch_size"]))
    return summarise(score_rows(rows, completions, prefill=SUBMIT_PREFILL), seed=int(ecfg["seed"]),
                     n_resamples=int(ecfg["n_resamples"]))


def evaluate(model_id: str, adapter: str | Path | None, data_file: str | Path,
             out_json: str | Path, *, config: str | Path = "configs/grpo.yaml",
             limit: int | None = None, save_completions: bool = False) -> dict[str, Any]:
    """Score a model on a single-turn set and write the result.

    `adapter` is a LoRA directory, or None for the untrained base model — the two calls that make the
    before/after comparison. Completions are not saved by default: they quote chart values, and the
    only place patient text belongs is a run directory that `.gitignore` already excludes.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = load_config(config)
    rows = load_rows(data_file, limit=limit)
    log.info("evaluating %s on %d rows from %s", adapter or model_id, len(rows), data_file)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16 if cfg["train"]["fp16"] else torch.float32,
        device_map={"": 0}, attn_implementation="sdpa")  # eager overflows in fp16; see grpo_train
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    model.config.pad_token_id = tokenizer.pad_token_id

    ecfg = cfg["eval"]
    completions = generate(model, tokenizer, rows, max_new_tokens=int(ecfg["max_new_tokens"]),
                           temperature=float(ecfg["temperature"]),
                           batch_size=int(ecfg["batch_size"]))
    scores = score_rows(rows, completions, prefill=SUBMIT_PREFILL)
    result = summarise(scores, seed=int(ecfg["seed"]), n_resamples=int(ecfg["n_resamples"]))
    result["model"] = model_id
    result["adapter"] = str(adapter) if adapter else None
    result["data_file"] = str(data_file)
    result["scores"] = [s.as_dict() for s in scores]
    if save_completions:
        result["completions"] = list(completions)

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    log.info("wrote %s", out_json)
    for warning in result["warnings"]:
        log.warning("%s", warning)
    return result
