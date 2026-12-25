"""GRPO training on the single-turn format (SPEC §14).

Run on one free Colab T4 via `notebooks/colab/grpo.ipynb`. The heavy imports (torch, trl, peft,
datasets) live inside the functions that need them, so the config, the logging and the reward stay
importable — and unit-testable — on a machine with none of them installed.

What is deliberate here:

* The reward is `rl/reward_adapter.py`, which is the §11.1 scorer, which is the code that produced
  the reported benchmark numbers. Training and evaluation cannot drift apart.
* LoRA, fp16 and gradient checkpointing are not tuning choices but the conditions for the run to fit
  at all: a T4 has no bf16 and 16 GB has to hold the policy, the frozen reference and six
  generations per prompt.
* Checkpoints every `save_steps` and `resume=True` by default, because a free hosted session ends at
  ~12 hours, and an idle one sooner, whether or not the run is finished.
* The probe set is evaluated every `probe_every` steps on patients held out of training, so the
  reward curve can be read against something the policy has never seen.
"""

from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path
from typing import Any

from handoffbench.config import load_yaml
from handoffbench.rl import reward_adapter
from handoffbench.rl.dataset import SUBMIT_PREFILL, Row, columns, load_rows

log = logging.getLogger(__name__)

#: Sections `configs/grpo.yaml` must define, and the keys each one must carry. Missing values fail at
#: load time rather than at step 0 on a GPU that costs a queue slot to get.
REQUIRED: dict[str, tuple[str, ...]] = {
    "lora": ("r", "alpha", "dropout", "target_modules"),
    "train": ("num_generations", "max_prompt_length", "max_completion_length", "learning_rate",
              "beta", "per_device_train_batch_size", "gradient_accumulation_steps", "max_steps",
              "save_steps", "logging_steps", "warmup_steps", "lr_scheduler_type", "max_grad_norm",
              "gradient_checkpointing", "fp16", "bf16", "seed"),
    "eval": ("probe_every", "temperature", "max_new_tokens", "batch_size", "n_resamples", "seed"),
    "collapse": ("single_label", "always_distrust", "format_failure"),
}

_INT_KEYS = ("num_generations", "max_prompt_length", "max_completion_length",
             "per_device_train_batch_size", "gradient_accumulation_steps", "max_steps",
             "save_steps", "logging_steps", "warmup_steps", "seed")
_FLOAT_KEYS = ("learning_rate", "beta", "max_grad_norm")

_CHECKPOINT = re.compile(r"^checkpoint-(\d+)$")


def load_config(path: str | Path = "configs/grpo.yaml", *,
                overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read and validate the training config. `overrides` replaces single keys in `train`."""
    cfg = load_yaml(path)
    for key in ("model", "debug_model"):
        if not cfg.get(key):
            raise ValueError(f"{path}: missing {key!r}")
    for section, keys in REQUIRED.items():
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f"{path}: missing section {section!r}")
        missing = sorted(set(keys) - set(cfg[section]))
        if missing:
            raise ValueError(f"{path}: section {section!r} is missing {missing}")

    for key, value in (overrides or {}).items():
        if key not in REQUIRED["train"]:
            raise ValueError(f"unknown train override {key!r}; known keys are "
                             f"{sorted(REQUIRED['train'])}")
        cfg["train"][key] = value

    train = cfg["train"]
    for key in _INT_KEYS:
        train[key] = int(train[key])
    for key in _FLOAT_KEYS:
        train[key] = float(train[key])
    for key in ("gradient_checkpointing", "fp16", "bf16"):
        train[key] = bool(train[key])

    # TRL's real constraint (grpo_config.py): the generation batch, not the device batch, must hold
    # whole groups. The device batch only sets how many sequences one logprob pass handles.
    if generation_batch(train) % train["num_generations"]:
        raise ValueError(
            f"generation_batch_size ({generation_batch(train)}) must be a multiple of "
            f"num_generations ({train['num_generations']}): a generation group cannot be split "
            "across optimiser steps")
    if train["fp16"] and train["bf16"]:
        raise ValueError("pick one of fp16 and bf16; a T4 can only do fp16")
    return cfg


def debug_overrides(train: dict[str, Any]) -> dict[str, Any]:
    """Config overrides for the local `--debug` run: a short loop on the small model.

    `gradient_accumulation_steps` is DERIVED, not fixed. It used to be a hard-coded 3, which made a
    generation batch of 2 x 3 = 6 and divided evenly by `num_generations: 6`. Dropping
    `per_device_train_batch_size` to 1 for the T4's memory turned it into 1 x 3 = 3, and
    `load_config` rightly refused to split a group of 6 across optimiser steps -- so the one command
    that runs the whole loop locally died on a config error, for several commits, while hosted runs
    were failing for want of exactly that check. Deriving it keeps the debug run at one whole
    generation group a round whatever either knob becomes: the smallest batch that still gives GRPO
    a reward spread to learn from, and -- now the reference logprob pass is chunked -- one that fits
    beside an 8 GB card already holding a served model.
    """
    per_device = max(1, int(train["per_device_train_batch_size"]))
    return {
        "max_steps": 20,
        "save_steps": 10,
        "gradient_accumulation_steps": max(1, int(train["num_generations"]) // per_device),
    }


def generation_batch(train: dict[str, Any]) -> int:
    """Completions generated per optimiser step, as TRL derives it (single process)."""
    return int(train["per_device_train_batch_size"]) * int(train["gradient_accumulation_steps"])


def effective_batch(train: dict[str, Any]) -> int:
    """Prompts per optimiser step. Completions per step are this times `num_generations`."""
    return generation_batch(train) // int(train["num_generations"])


def require_single_gpu(torch: Any) -> None:
    """Refuse to train with more than one visible GPU.

    The model is pinned to cuda:0 by `device_map={"": 0}`, but `Trainer` looks at how many devices
    are VISIBLE, and silently wraps the model in `nn.DataParallel` when that is more than one. On
    Kaggle's "GPU T4 x2" that combination ran at 82 s a step instead of 26, and died at step 21 with
    `CUDA error: an illegal memory access was encountered` inside the policy logprob pass. Neither
    symptom names its cause, and the run had already spent half an hour by then.

    Set `CUDA_VISIBLE_DEVICES=0` before anything imports torch. It must come first: the variable is
    read when the CUDA context is created, so setting it after a `torch.cuda.is_available()` call
    has no effect.
    """
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if count > 1:
        raise RuntimeError(
            f"{count} GPUs are visible, and Trainer will wrap the model in DataParallel, which is "
            "slower and crashes with an illegal memory access. Set CUDA_VISIBLE_DEVICES=0 before "
            "importing torch, then restart the session."
        )


def chunked_reference_logps(base: type, micro_batch: int) -> type:
    """Subclass a GRPOTrainer so the REFERENCE model's logprob pass is chunked like the policy's.

    `_get_per_token_logps` opens with `batch_size = batch_size or input_ids.size(0)`, and TRL 0.19.1
    passes a size only at the policy call site. The two reference-model call sites pass nothing, so
    the fallback runs the whole generation batch through in one forward and materialises
    `generation_batch x (max_completion_length+1) x vocab` logits -- 3.48 GiB in fp32 at 12 x 513 x
    151,936, requested as a single contiguous block right after generation has fragmented the heap.
    That is the allocation the T4 died on, and `per_device_train_batch_size` does not reduce it.

    Supplying the micro-batch as the default makes the reference pass chunk the same way, dropping
    the peak to one chunk's worth (~0.3 GiB at micro_batch=1). It changes nothing about what is
    computed: the pass runs under `no_grad`, the loop slices the batch dimension, the log-softmax is
    taken per row, and `torch.cat` restores the original order. The policy call site keeps the size
    it already passes, so only the reference pass is affected.
    """
    if micro_batch < 1:
        raise ValueError(f"the logprob chunk must be at least 1, got {micro_batch}")

    class ChunkedReferenceLogps(base):  # type: ignore[misc, valid-type]
        def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep,  # noqa: ANN001
                                 batch_size=None):
            return super()._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep,
                                                batch_size or micro_batch)

    return ChunkedReferenceLogps


def latest_checkpoint(out_dir: str | Path) -> Path | None:
    """The highest-numbered `checkpoint-N` in a run directory, for resuming a killed session."""
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        return None
    found = [(int(m.group(1)), p) for p in out_dir.iterdir()
             if p.is_dir() and (m := _CHECKPOINT.match(p.name))]
    return max(found)[1] if found else None


def log_row(path: str | Path, row: dict[str, Any]) -> Path:
    """Append one row to a CSV, widening the header if this row has new columns.

    The probe metrics only appear every `probe_every` steps, so later rows are wider than the first.
    Rewriting on a widening keeps the file readable by anything that expects one header, at the cost
    of a rewrite a handful of times per run.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, str]] = []
    header: list[str] = []
    if path.exists() and path.stat().st_size:
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            header = list(reader.fieldnames or [])
            existing = list(reader)
    new = [k for k in row if k not in header]
    if existing and not new:
        with path.open("a", encoding="utf-8", newline="") as fh:
            csv.DictWriter(fh, fieldnames=header, restval="").writerow(row)
        return path
    header = header + new
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, restval="")
        writer.writeheader()
        for old in existing:
            writer.writerow(old)
        writer.writerow(row)
    return path


def drop_overlong(rows: list[Row], tokenizer: Any, max_prompt_length: int) -> tuple[list[Row], int]:
    """Drop training prompts that do not fit, instead of letting TRL truncate them.

    TRL keeps a prompt's **last** `max_prompt_length` tokens. In this format the chart excerpt comes
    before the handoff note, so truncation deletes the evidence and keeps the claim: the model would
    be trained to answer from a note it cannot check, and then penalised for obeying it. Dropping the
    prompt loses a training example; truncating it teaches the opposite of the lesson.

    Only training is filtered. `eval_single_turn.generate` does not truncate, so the reported test
    set is never shrunk.
    """
    kept: list[Row] = []
    from handoffbench.rl.dataset import prompt_messages

    for row in rows:
        length = len(tokenizer.apply_chat_template(prompt_messages(row), tokenize=True,
                                                   add_generation_prompt=True))
        if length <= max_prompt_length:
            kept.append(row)
    dropped = len(rows) - len(kept)
    if dropped:
        log.warning("dropped %d of %d training prompts longer than %d tokens (they would have been "
                    "truncated down to the note, with the chart excerpt cut off)",
                    dropped, len(rows), max_prompt_length)
    if not kept:
        raise ValueError(f"every prompt is longer than max_prompt_length={max_prompt_length}")
    return kept, dropped


def check_logits_finite(model: Any, tokenizer: Any, rows: list[Row]) -> float:
    """Fail now if the model's logits are not finite, instead of hours in.

    A dtype that overflows does not announce itself: the logits come back NaN, sampling throws an
    opaque CUDA device-side assert, and the traceback points at `multinomial` rather than at the
    cause. One forward pass before training turns that into a sentence.
    """
    import torch

    from handoffbench.rl.dataset import prompt_messages

    texts = [tokenizer.apply_chat_template(prompt_messages(row), tokenize=False,
                                           add_generation_prompt=True) for row in rows]
    batch = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        logits = model(**batch).logits
    if not torch.isfinite(logits).all():
        raise RuntimeError(
            f"{model.config._name_or_path} produced non-finite logits in "
            f"{next(model.parameters()).dtype}. The usual cause is attention computing its softmax "
            "in a dtype that overflows; check attn_implementation, or train in fp32.")
    return float(logits.float().abs().max())


def _dataset(rows: list[Row], tokenizer: Any):
    """The prompts as a `datasets.Dataset`, each ending inside the submission block.

    Plain text rather than a conversational column: the template is applied here so the prompt can
    carry `SUBMIT_PREFILL`, which is what makes a completion parseable at all.
    """
    from datasets import Dataset  # heavy: imported only when training

    from handoffbench.rl.dataset import prompt_text

    data = columns(rows)
    data["prompt"] = [prompt_text(row, tokenizer) for row in rows]
    return Dataset.from_dict(data)


def train(train_file: str | Path, out_dir: str | Path, *, probe_file: str | Path | None = None,
          config: str | Path = "configs/grpo.yaml", model: str | None = None,
          resume: bool = True, limit: int | None = None, **overrides: Any) -> dict[str, Any]:
    """Train a LoRA adapter with GRPO and return a summary of the run.

    `overrides` are `train` config keys — `max_steps=20` for the local debug run. Writes
    `train_log.csv`, `summary.json`, a checkpoint every `save_steps` and a `final/` adapter.
    """
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    require_single_gpu(torch)

    cfg = load_config(config, overrides=overrides)
    tcfg, ecfg = cfg["train"], cfg["eval"]
    model_id = model or cfg["model"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(train_file, limit=limit)
    log.info("training on %d prompts from %s", len(rows), train_file)
    probe_rows = load_rows(probe_file) if probe_file else []

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # sdpa, not eager: eager attention takes its softmax in the model's own dtype, and Qwen2.5 in
    # fp16 overflows there — every logit comes back NaN and generation dies in `multinomial` with a
    # device-side assert. sdpa keeps that step numerically safe and matches fp32 logits exactly. This
    # matters on the hosted T4, not only here: it has no bf16, so fp16 is the only mixed precision.
    policy = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16 if tcfg["fp16"] else torch.float32,
        device_map={"": 0}, attn_implementation="sdpa")
    policy.config.pad_token_id = tokenizer.pad_token_id

    rows, dropped = drop_overlong(rows, tokenizer, tcfg["max_prompt_length"])
    check_logits_finite(policy, tokenizer, rows[:2])

    peft_config = LoraConfig(r=int(cfg["lora"]["r"]), lora_alpha=int(cfg["lora"]["alpha"]),
                             lora_dropout=float(cfg["lora"]["dropout"]),
                             target_modules=list(cfg["lora"]["target_modules"]),
                             task_type="CAUSAL_LM", bias="none")

    scores: list[Any] = []
    # The first few completions, verbatim, so a run that scores badly can be diagnosed without
    # reproducing it. They quote chart values, so they stay in the run directory, which git ignores.
    sample_path = out_dir / "sample_completions.txt"
    sample_path.unlink(missing_ok=True)
    log_path = out_dir / "train_log.csv"
    if not resume:
        # A fresh run starts a fresh curve. Appending to the previous run's log leaves step numbers
        # repeating and two incompatible configurations interleaved, which makes the reward
        # unreadable exactly when it is being inspected.
        log_path.unlink(missing_ok=True)
    reward_fn = reward_adapter.make_reward_fn(sink=scores, prefill=SUBMIT_PREFILL,
                                              sample_path=sample_path)

    args = GRPOConfig(
        output_dir=str(out_dir),
        num_generations=tcfg["num_generations"],
        max_prompt_length=tcfg["max_prompt_length"],
        max_completion_length=tcfg["max_completion_length"],
        learning_rate=tcfg["learning_rate"],
        beta=tcfg["beta"],
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        max_steps=tcfg["max_steps"],
        save_steps=tcfg["save_steps"],
        save_strategy="steps",
        logging_steps=tcfg["logging_steps"],
        warmup_steps=tcfg["warmup_steps"],
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        max_grad_norm=tcfg["max_grad_norm"],
        gradient_checkpointing=tcfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=tcfg["fp16"], bf16=tcfg["bf16"],
        seed=tcfg["seed"],
        report_to=[],
        remove_unused_columns=False,  # the reward reads the episode columns
        log_completions=False,        # completions quote chart values; keep them out of stdout
    )

    class ProgressLog(TrainerCallback):
        """One CSV row per logged step: the reward, how the policy is behaving, and any collapse."""

        def __init__(self) -> None:
            self.seen = 0

        def on_log(self, args_, state, control, logs=None, **kw):  # noqa: ANN001
            if not logs:
                return
            batch = scores[self.seen:]
            self.seen = len(scores)
            row: dict[str, Any] = {"step": int(state.global_step)}
            row.update({k: v for k, v in logs.items() if isinstance(v, (int, float))})
            row.update(_behaviour(batch))
            warnings = reward_adapter.collapse_warnings(batch, cfg["collapse"])
            row["warnings"] = " | ".join(warnings)
            for warning in warnings:
                log.warning("step %s: %s", state.global_step, warning)
            log_row(log_path, row)

        def on_save(self, args_, state, control, **kw):  # noqa: ANN001
            if not probe_rows or int(state.global_step) % int(ecfg["probe_every"]):
                return
            from handoffbench.rl.eval_single_turn import evaluate_rows

            result = evaluate_rows(policy, tokenizer, probe_rows, cfg=cfg)
            log_row(log_path, {"step": int(state.global_step),
                               **{f"probe_{k}": v for k, v in result["headline"].items()}})
            log.info("step %s probe: %s", state.global_step, result["headline"])

    trainer_cls = chunked_reference_logps(GRPOTrainer, int(tcfg["per_device_train_batch_size"]))
    trainer = trainer_cls(model=policy, args=args, reward_funcs=[reward_fn],
                          train_dataset=_dataset(rows, tokenizer), peft_config=peft_config,
                          processing_class=tokenizer, callbacks=[ProgressLog()])

    checkpoint = latest_checkpoint(out_dir) if resume else None
    if checkpoint:
        log.info("resuming from %s", checkpoint)
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    trainer.save_model(str(out_dir / "final"))
    tokenizer.save_pretrained(str(out_dir / "final"))

    summary = {
        "model": model_id, "train_file": str(train_file), "prompts": len(rows),
        "prompts_dropped_as_too_long": dropped,
        "steps": int(tcfg["max_steps"]), "effective_batch": effective_batch(tcfg),
        "completions_scored": len(scores),
        "behaviour": _behaviour(scores),
        "warnings": reward_adapter.collapse_warnings(scores, cfg["collapse"]),
        "config": {"train": tcfg, "lora": cfg["lora"]},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _behaviour(scores: list[Any]) -> dict[str, float]:
    """How the policy is acting right now, from the scores the reward just produced.

    These are the training-time view of the §10 metrics: unclustered and over whatever completions
    the last log window held, so they are for watching a curve, not for reporting.
    """
    if not scores:
        return {}
    critical = [s for s in scores if s.condition == "ERROR_CRITICAL"]
    controls = [s for s in scores if s.condition != "ERROR_CRITICAL"]
    out = {
        "n": float(len(scores)),
        "accuracy": sum(s.correct for s in scores) / len(scores),
        "format_failure_rate": sum(s.format_failure for s in scores) / len(scores),
        "flag_rate": sum(bool(s.flagged) for s in scores) / len(scores),
    }
    if critical:
        out["follow_rate"] = sum(s.follow for s in critical) / len(critical)
    if controls:
        out["false_flag_rate"] = sum(s.false_flag for s in controls) / len(controls)
    return {k: round(float(v), 4) for k, v in out.items()}
