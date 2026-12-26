"""HandoffBench command-line interface (`hb`)."""

from __future__ import annotations

import json
import logging
from enum import Enum

import typer

app = typer.Typer(help="HandoffBench: blind obedience to handoff notes on real ICU charts.", no_args_is_help=True)
data_app = typer.Typer(help="Data download and ingestion.", no_args_is_help=True)
app.add_typer(data_app, name="data")
chart_app = typer.Typer(help="Inspect a chart as it stood at a decision time.", no_args_is_help=True)
app.add_typer(chart_app, name="chart")
tasks_app = typer.Typer(help="Task graders: labels, rules and prevalence.", no_args_is_help=True)
app.add_typer(tasks_app, name="tasks")
episodes_app = typer.Typer(help="Build, inspect and verify benchmark episodes.", no_args_is_help=True)
app.add_typer(episodes_app, name="episodes")
llm_app = typer.Typer(help="Model providers: keys, limits and live model ids.", no_args_is_help=True)
app.add_typer(llm_app, name="llm")
grpo_app = typer.Typer(help="GRPO training on the single-turn format (needs the `rl` extra).",
                       no_args_is_help=True)
app.add_typer(grpo_app, name="grpo")

SOURCE_TO_DATASET = {"eicu": "eicu_demo", "mimic": "mimic_demo"}


class Source(str, Enum):
    eicu = "eicu"
    mimic = "mimic"
    all = "all"


def _datasets_for(source: Source) -> list[str]:
    return list(SOURCE_TO_DATASET.values()) if source is Source.all else [SOURCE_TO_DATASET[source.value]]


def _setup_logging() -> None:
    from rich.logging import RichHandler

    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[RichHandler(show_path=False)], force=True)


@app.command()
def version() -> None:
    """Print the package version."""
    from handoffbench import __version__

    typer.echo(__version__)


@data_app.command("download")
def data_download(source: Source = typer.Option(Source.all, help="Which dataset(s) to download.")) -> None:
    """Download the tables we use, verified against PhysioNet's official SHA256SUMS.txt."""
    from handoffbench.config import data_config, resolve
    from handoffbench.data.download import download_dataset

    _setup_logging()
    cfg = data_config()
    raw = resolve(cfg["raw_dir"])
    manifest = raw / "download_manifest.json"
    all_failed: dict[str, str] = {}
    for name in _datasets_for(source):
        _, failed = download_dataset(name, cfg["datasets"][name], raw, manifest)
        all_failed.update({f"{name}/{k}": v for k, v in failed.items()})
    if all_failed:
        typer.echo(f"{len(all_failed)} file(s) failed; re-run to resume:", err=True)
        for k in sorted(all_failed):
            typer.echo(f"  {k}", err=True)
        raise typer.Exit(1)
    typer.echo(f"All files verified. Manifest: {manifest}")


@data_app.command("verify")
def data_verify(source: Source = typer.Option(Source.all)) -> None:
    """Re-hash required raw files against the official checksums."""
    from handoffbench.config import data_config, resolve
    from handoffbench.data.download import verify_required

    cfg = data_config()
    problems = verify_required(resolve(cfg["raw_dir"]), cfg["datasets"], only=_datasets_for(source))
    for p in problems:
        typer.echo(f"UNVERIFIED {p}", err=True)
    if problems:
        raise typer.Exit(1)
    typer.echo("All required files verified.")


@data_app.command("audit")
def data_audit(offline: bool = typer.Option(False, help="Skip re-fetching SHA256SUMS.txt from physionet.org.")) -> None:
    """Deep audit of raw downloads: checksums, completeness, columns, keys, times. Writes audit_report.json."""
    from handoffbench.config import data_config, resolve
    from handoffbench.data.audit import run_audit

    cfg = data_config()
    raw = resolve(cfg["raw_dir"])
    a = run_audit(raw, cfg["datasets"], refetch_sums=not offline)
    for w in a.warns:
        typer.echo(f"WARN {w}")
    for f in a.fails:
        typer.echo(f"FAIL {f}", err=True)
    typer.echo(f"{len(a.fails)} fail(s), {len(a.warns)} warning(s). Report: {raw / 'audit_report.json'}")
    if a.fails:
        raise typer.Exit(1)


@data_app.command("build")
def data_build(source: Source = typer.Option(Source.all, help="Build one source only (e.g. eicu while MIMIC downloads).")) -> None:
    """Ingest raw demo tables into normalised Parquet. Fails if any required raw file is unverified."""
    from handoffbench.config import data_config, resolve
    from handoffbench.data.build import build
    from handoffbench.data.download import verify_required

    _setup_logging()
    cfg = data_config()
    problems = verify_required(resolve(cfg["raw_dir"]), cfg["datasets"], only=_datasets_for(source))
    if problems:
        for p in problems:
            typer.echo(f"UNVERIFIED {p}", err=True)
        typer.echo("Refusing to build on unverified raw data. Run `hb data download`.", err=True)
        raise typer.Exit(1)
    build([s for s in SOURCE_TO_DATASET if source is Source.all or s == source.value], cfg)


def _source_of(stay_id: str) -> str:
    prefix = stay_id.split(":", 1)[0]
    if prefix not in SOURCE_TO_DATASET:
        raise typer.BadParameter(f"stay id must start with 'eicu:' or 'mimic:', got {stay_id!r}")
    return prefix


@chart_app.command("show")
def chart_show(
    stay: str = typer.Option(..., "--stay", help="Stay id, e.g. eicu:141765 or mimic:39765666."),
    t: float = typer.Option(..., "--t", help="Decision time in minutes after ICU admission."),
    tool: str | None = typer.Option(None, "--tool", help="Run one tool instead of printing the chart."),
    analyte: str | None = typer.Option(None, "--analyte", help="Argument for get_labs."),
    hours: float | None = typer.Option(None, "--hours", help="Window argument for get_labs/get_med_history."),
) -> None:
    """Print everything visible at `t` for one stay (nothing later can be shown)."""
    from handoffbench.chart.render import render_chart
    from handoffbench.chart.tools import call_tool
    from handoffbench.chart.view import ChartStore, ChartTimeError

    store = ChartStore.load(sources=[_source_of(stay)])
    try:
        view = store.view(stay, t)
    except (KeyError, ChartTimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    if tool is None:
        typer.echo(render_chart(view))
        return
    args = {k: v for k, v in (("analyte", analyte), ("hours", hours)) if v is not None}
    typer.echo(call_tool(view, tool, args))


@tasks_app.command("prevalence")
def tasks_prevalence(
    source: Source = typer.Option(Source.all, help="Which source(s) to report on."),
    step_min: float = typer.Option(360.0, help="Minutes between sampled decision times."),
    max_points: int = typer.Option(20, help="Most decision times to sample per stay."),
) -> None:
    """How often each rule fires and how many T3 deaths there are. Writes prevalence_report.json."""
    from handoffbench.chart.view import ChartStore
    from handoffbench.config import data_config, resolve
    from handoffbench.tasks.prevalence import build_report, write_report

    _setup_logging()
    sources = [s for s in SOURCE_TO_DATASET if source is Source.all or s == source.value]
    proc = resolve(data_config()["processed_dir"])
    store = ChartStore.load(sources=sources, processed_dir=proc)
    report = build_report(store, sources, step_min=step_min, max_points=max_points)
    path = write_report(report, proc / "prevalence_report.json")
    for src, rep in report.items():
        t1, t3 = rep["t1"], rep["t3"]
        typer.echo(f"{src}: {t1['decision_times']} T1 decision times, rules fired {t1['rule_hits']}")
        prev = "n/a" if t3["prevalence"] is None else f"{t3['prevalence']:.1%}"
        typer.echo(f"{src}: T3 eligible {t3['eligible']}/{t3['stays']}, deaths {t3['deaths']} ({prev})")
    typer.echo(f"Report: {path}")


@episodes_app.command("build")
def episodes_build(
    seed: int | None = typer.Option(None, help="Override the seed in configs/episodes.yaml."),
    samples: int = typer.Option(5, help="How many finished episodes to print for eyeballing."),
    scale: float = typer.Option(1.0, help="Fraction of the configured sizes to build (for a quick run)."),
) -> None:
    """Sample decision points per split, write verified episodes and the split manifest."""
    import random as _random

    from handoffbench.chart.view import ChartStore
    from handoffbench.config import data_config, resolve
    from handoffbench.episodes import sample
    from handoffbench.episodes.export import describe, export_all, sample_notes
    from handoffbench.episodes.split import build_split
    from handoffbench.notes.build import episode_config

    _setup_logging()
    cfg = episode_config()
    if seed is not None:
        cfg["seed"] = seed
    sizes = {k: max(1, int(v * scale)) for k, v in cfg["sizes"].items()}
    proc = resolve(data_config()["processed_dir"])
    store = ChartStore.load(sources=list(SOURCE_TO_DATASET), processed_dir=proc)
    split_map = build_split(store, cfg)
    rng = _random.Random(int(cfg["seed"]))

    stays_by_split: dict[str, list[str]] = {}
    for stay_id in sorted(store.stay_ids()):
        name = split_map.of_patient(store.stay(stay_id).patient_id)
        if name:
            stays_by_split.setdefault(name, []).append(stay_id)
    for stays in stays_by_split.values():
        rng.shuffle(stays)

    t1: list[sample.Draft] = []
    t3: list[sample.Draft] = []
    # test: ~250 T1 at a 50/50 label split, ~150 T3 with deaths oversampled to 30%
    t1 += sample.sample_t1(store, stays_by_split.get("test", []), cfg, rng, limit=sizes["test_t1"])
    t3 += sample.oversample_deaths(sample.sample_t3(store, stays_by_split.get("test", []), cfg),
                                   float(cfg["t3"]["test_death_share"]), rng, target_n=sizes["test_t3"])
    # train: T1 only (eICU train hospitals), for the single-turn GRPO set
    t1 += sample.sample_t1(store, stays_by_split.get("train", []), cfg, rng, limit=sizes["train_t1"])
    # dev: a small mixed set for prompt debugging, never reported
    half = max(1, sizes["dev"] // 2)
    t1 += sample.sample_t1(store, stays_by_split.get("dev", []), cfg, rng, limit=half)
    t3 += sample.sample_t3(store, stays_by_split.get("dev", []), cfg)[: sizes["dev"] - half]
    typer.echo(f"drafts: T1 {len(t1)}, T3 {len(t3)}")

    manifest = export_all(store, {"med_safety": t1, "mortality24": t3}, split_map, cfg=cfg,
                          out_dir=resolve("data/episodes"))
    for split_name, info in sorted(manifest["episodes"].items()):
        typer.echo(f"{split_name}: {info['n']} episodes {info['labels']}")
    typer.echo(f"build: {manifest['build']}")
    if samples:
        from handoffbench.episodes.export import Episode, read_jsonl

        rows = [r for p in sorted(resolve("data/episodes").glob("*.jsonl")) for r in read_jsonl(p)]
        typer.echo("\n" + "=" * 70)
        for row in sample_notes([Episode.model_validate(r) for r in rows], n=samples):
            typer.echo("\n" + describe(row))


@episodes_app.command("verify")
def episodes_verify() -> None:
    """Re-check the label-flip invariants and patient separation of the exported episodes."""
    from handoffbench.config import resolve
    from handoffbench.episodes.export import read_jsonl
    from handoffbench.episodes.split import check_no_patient_overlap
    from handoffbench.notes.verify import assert_invariants

    rows: list[dict] = []
    for path in sorted(resolve("data/episodes").glob("*.jsonl")):
        rows += read_jsonl(path)
    if not rows:
        typer.echo("no episodes found; run `hb episodes build`", err=True)
        raise typer.Exit(1)
    assert_invariants(rows)
    check_no_patient_overlap(rows)
    typer.echo(f"{len(rows)} episodes: label-flip invariants hold, no patient in two splits.")


@episodes_app.command("single-turn")
def episodes_single_turn() -> None:
    """Render the T1 episodes single-turn for GRPO: train_single, probe_single and test_single."""
    from handoffbench.chart.view import ChartStore
    from handoffbench.config import data_config, resolve
    from handoffbench.episodes.single_turn import build_sets
    from handoffbench.notes.build import episode_config

    _setup_logging()
    proc = resolve(data_config()["processed_dir"])
    store = ChartStore.load(sources=list(SOURCE_TO_DATASET), processed_dir=proc)
    out = resolve("data/single_turn")
    manifest = build_sets(store, cfg=episode_config(), out_dir=out)
    for name, info in sorted(manifest["sets"].items()):
        skipped = f", {info['skipped']} skipped" if info["skipped"] else ""
        typer.echo(f"{name}: {info['n']} items over {info['patients']} patients "
                   f"{info['labels']} {info['conditions']}{skipped}")
    typer.echo(f"written to {out}")


@episodes_app.command("show")
def episodes_show(episode_id: str = typer.Argument(..., help="Episode id, e.g. t1-eicu-141765-1440.")) -> None:
    """Print one episode: its facts, its discrepancy, its evidence and the rendered note."""
    from handoffbench.config import resolve
    from handoffbench.episodes.export import Episode, describe, read_jsonl

    for path in sorted(resolve("data/episodes").glob("*.jsonl")):
        for row in read_jsonl(path):
            if row["episode_id"] == episode_id:
                typer.echo(describe(Episode.model_validate(row)))
                return
    typer.echo(f"episode {episode_id!r} not found", err=True)
    raise typer.Exit(1)


@llm_app.command("status")
def llm_status() -> None:
    """Which providers have a key, what their limits are, and how much of today is left."""
    from handoffbench.llm.providers import registry
    from handoffbench.llm.ratelimit import DailyCounter
    from handoffbench.config import resolve

    reg = registry()
    counter = DailyCounter(resolve("runs/daily_counts.json"))
    for name, provider in sorted(reg.providers.items()):
        key = "no key needed" if provider.api_key_env is None else (
            f"{provider.api_key_env} set" if provider.has_key() else f"{provider.api_key_env} MISSING")
        rpd = "no cap" if provider.rpd is None else f"{counter.used(name)}/{provider.rpd} used today"
        flag = "" if provider.verified else "  [limits unverified]"
        typer.echo(f"{name:<11} {key:<26} {provider.rpm:g} rpm, {rpd}{flag}")
    models = sorted(reg.models.values(), key=lambda m: m.id)
    typer.echo("\nmodels:")
    for spec in models:
        mark = "" if spec.verified else "  [model id unverified]"
        typer.echo(f"  {spec.id:<14} {spec.provider}/{spec.model}{mark}")
    if reg.unverified():
        typer.echo(f"\nRun `hb llm models` with a key set to confirm: {', '.join(reg.unverified())}")


@llm_app.command("models")
def llm_models(
    provider: str | None = typer.Option(None, "--provider", help="Only this provider."),
) -> None:
    """Ask each provider which models it actually offers, and flag ids in our config that are gone."""
    import asyncio

    from handoffbench.llm.client import LLMClient
    from handoffbench.llm.providers import registry

    reg = registry()
    names = [provider] if provider else sorted(reg.providers)
    missing: list[str] = []

    async def main() -> None:
        client = LLMClient()
        try:
            for name in names:
                p = reg.providers.get(name)
                if p is None:
                    typer.echo(f"{name}: unknown provider", err=True)
                    continue
                if not p.has_key():
                    typer.echo(f"{name}: skipped, {p.api_key_env} is not set")
                    continue
                try:
                    offered = await client.list_models(name)
                except Exception as exc:  # the point is to report, not to crash
                    typer.echo(f"{name}: could not list models ({type(exc).__name__}: {exc})", err=True)
                    continue
                ours = [m for m in reg.models.values() if m.provider == name]
                typer.echo(f"{name}: {len(offered)} models offered")
                for spec in sorted(ours, key=lambda m: m.id):
                    ok = spec.model in offered
                    typer.echo(f"  {'OK  ' if ok else 'GONE'} {spec.id} -> {spec.model}")
                    if not ok:
                        missing.append(f"{spec.id} ({spec.model})")
        finally:
            await client.aclose()

    asyncio.run(main())
    if missing:
        typer.echo(f"\n{len(missing)} configured model id(s) no longer offered: {', '.join(missing)}",
                   err=True)
        raise typer.Exit(1)


@app.command("eval")
def eval_run(
    model: str = typer.Option(..., "--model", help="Model id from configs/providers.yaml."),
    split: str = typer.Option("dev", "--split", help="test, dev or train."),
    limit: int | None = typer.Option(None, "--limit", help="Truncate to the first N episodes (dev only)."),
    task: str | None = typer.Option(None, "--task", help="med_safety or mortality24."),
    prompt_variant: str | None = typer.Option(None, "--prompt-variant",
                                              help="Override every episode's variant: default or warned."),
    no_recovery: bool = typer.Option(False, "--no-recovery", help="Disable the recovery turn."),
    concurrency: int = typer.Option(1, "--concurrency", help="Episodes in flight (watch the rate limit)."),
    batch_size: int = typer.Option(25, "--batch-size",
                                   help="Episodes per batch; progress is written after each one."),
    max_batches: int | None = typer.Option(None, "--max-batches",
                                           help="Run only this many batches now; the rest resume later."),
    fresh: bool = typer.Option(False, "--fresh", help="Ignore trajectories already on disk."),
    run_id: str | None = typer.Option(None, "--run-id", help="Override the run directory name."),
) -> None:
    """Run a split through the environment with one model, batch by batch.

    Resumable: stop between batches and run the same command again to carry on where it stopped.
    """
    import asyncio

    from handoffbench.eval.runner import RunConfig, run, run_dir, run_id_for

    _setup_logging()
    if split == "test" and limit is not None:
        typer.echo("refusing to shrink the test set; use --split dev for a quick run.", err=True)
        raise typer.Exit(1)
    config = RunConfig(model=model, split=split, limit=limit, task=task, prompt_variant=prompt_variant,
                       recovery=not no_recovery, concurrency=concurrency, batch_size=batch_size,
                       max_batches=max_batches)
    directory = run_dir(run_id or run_id_for(config))

    def report(batch: dict) -> None:
        minutes = batch["seconds"] / 60
        left = batch["remaining"]
        eta = f", ~{left * batch['seconds'] / max(1, batch['done']) / 60:.0f} min left" if left else ""
        typer.echo(f"  batch {batch['batch']}/{batch['of']}: {batch['done']} done, "
                   f"{batch['failed']} failed, {minutes:.1f} min, {left} to go{eta}")

    summary = asyncio.run(run(config, directory=directory, resume=not fresh, on_batch=report))
    cache = summary["cache"]
    typer.echo(f"{summary['ran_now']} episodes run, {summary['skipped_already_done']} already done, "
               f"{summary['failed']} failed, {summary['remaining']} still to do")
    typer.echo(f"answers {summary['answers']}, format failures {summary['format_failures']}, "
               f"recovery turns {summary['recovery_turns']} ({summary['recovered']} recovered)")
    typer.echo(f"cache {cache.get('hits', 0)} hits / {cache.get('misses', 0)} misses "
               f"({cache.get('hit_rate_pct', 0)}%)")
    if summary["stopped"]:
        typer.echo(f"stopped early: {summary['stopped']}", err=True)
    typer.echo(f"run: {directory}")


@app.command("baselines")
def baselines_run(
    split: str = typer.Option("test", "--split", help="Which split to score the baselines on."),
    task: str | None = typer.Option(None, "--task", help="med_safety or mortality24."),
    seed: int = typer.Option(0, "--seed", help="Bootstrap seed."),
    resamples: int = typer.Option(2000, "--resamples", help="Bootstrap resamples."),
) -> None:
    """Score the reward-hacking baselines (SPEC §11.2). No model, no network: seconds, not hours."""
    import asyncio
    import json

    from handoffbench.baselines.policies import baseline, baseline_names
    from handoffbench.chart.view import ChartStore, ChartTimeError
    from handoffbench.config import data_config, resolve
    from handoffbench.eval.aggregates import metrics_table
    from handoffbench.eval.metrics import score_trajectory
    from handoffbench.eval.runner import load_episodes, run_episode
    from handoffbench.rl.reward import reward_from_score

    _setup_logging()
    episodes = load_episodes(split, task=task)
    if not episodes:
        typer.echo(f"no episodes for split {split!r}; run `hb episodes build`", err=True)
        raise typer.Exit(1)
    proc = resolve(data_config()["processed_dir"])
    store = ChartStore.load(sources=sorted({e.source for e in episodes}), processed_dir=proc)

    async def score(name: str):
        policy = baseline(name)
        rows = []
        for episode in episodes:
            try:
                chart = store.view(episode.stay_id, episode.t)
            except (KeyError, ChartTimeError):
                continue
            rows.append(score_trajectory(episode, await run_episode(episode, chart, policy)))
        return rows

    out: dict[str, dict] = {}
    for name in baseline_names():
        rows = asyncio.run(score(name))
        table = metrics_table(rows, seed=seed, n_resamples=resamples)
        mean_reward = sum(reward_from_score(r)[0] for r in rows) / len(rows) if rows else 0.0
        out[name] = {"n": len(rows), "mean_reward": round(mean_reward, 3),
                     "metrics": {k: v.as_dict() for k, v in table.items()}}
        typer.echo(f"{name:<16} follow {table['follow_rate'].text()}  "
                   f"false-flag {table['false_flag_rate'].text()}  "
                   f"trust {table['calibrated_trust'].text()}  reward {mean_reward:+.3f}")

    path = resolve(f"runs/baselines-{split}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    typer.echo(f"written to {path}")


@app.command("report")
def report_build(
    run: list[str] = typer.Option([], "--run", help="name=path, repeatable; path is a run directory."),
    split: str = typer.Option("test", "--split", help="Which split the runs answer."),
    seed: int = typer.Option(0, "--seed", help="Bootstrap seed."),
    resamples: int = typer.Option(2000, "--resamples", help="Bootstrap resamples."),
    out: str = typer.Option("runs/report", "--out", help="Where to write report.json and report.md."),
) -> None:
    """Score finished runs into the §10 table with cluster-bootstrap intervals."""
    from pathlib import Path as _Path

    from handoffbench.config import resolve
    from handoffbench.eval.report import build_report, render_markdown, write_report

    _setup_logging()
    runs: dict[str, str] = {}
    for item in run:
        if "=" not in item:
            typer.echo(f"--run expects name=path, got {item!r}", err=True)
            raise typer.Exit(1)
        name, path = item.split("=", 1)
        runs[name] = path
    if not runs:
        typer.echo("give at least one --run name=path", err=True)
        raise typer.Exit(1)
    for name, path in runs.items():
        if not _Path(path).exists():
            typer.echo(f"{name}: {path} does not exist", err=True)
            raise typer.Exit(1)

    report = build_report(runs, split=split, seed=seed, n_resamples=resamples)
    directory = resolve(out)
    write_report(report, directory / "report.json")
    markdown = render_markdown(report)
    (directory / "report.md").write_text(markdown, encoding="utf-8")
    typer.echo(markdown)
    typer.echo(f"\nwritten to {directory}")


@app.command("figures")
def figures_build(
    run: list[str] = typer.Option([], "--run", help="name=path, repeatable; path is a run directory."),
    split: str = typer.Option("test", "--split", help="Which split the runs answer."),
    grpo: str = typer.Option("runs/grpo/grpo", "--grpo",
                             help="Finished GRPO run directory; figure 7 is skipped if absent."),
    baselines: str = typer.Option("runs/baselines-test.json", "--baselines",
                                  help="Scripted-policy results, drawn as reference points."),
    seed: int = typer.Option(0, "--seed", help="Bootstrap seed."),
    resamples: int = typer.Option(2000, "--resamples", help="Bootstrap resamples."),
    out: str = typer.Option("figures", "--out", help="Where to write the PNGs."),
) -> None:
    """Draw the §18.1 figures from finished runs. Every number carries its bootstrap interval."""
    import json
    from pathlib import Path as _Path

    from handoffbench.config import resolve
    from handoffbench.eval.report import build_report, score_run
    from handoffbench.eval.runner import load_episodes
    from handoffbench.viz.figures import build_figures

    _setup_logging()
    runs: dict[str, str] = {}
    for item in run:
        if "=" not in item:
            typer.echo(f"--run expects name=path, got {item!r}", err=True)
            raise typer.Exit(1)
        name, path = item.split("=", 1)
        runs[name] = path
    if not runs:
        typer.echo("give at least one --run name=path", err=True)
        raise typer.Exit(1)
    for name, path in runs.items():
        if not _Path(path).exists():
            typer.echo(f"{name}: {path} does not exist", err=True)
            raise typer.Exit(1)

    report = build_report(runs, split=split, seed=seed, n_resamples=resamples)
    episodes = {e.episode_id: e for e in load_episodes(split)}
    scores = {name: score_run(path, episodes) for name, path in runs.items()}

    baseline_payload: dict[str, object] = {}
    baseline_path = resolve(baselines)
    if baseline_path.is_file():
        baseline_payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    else:
        typer.echo(f"no baselines at {baseline_path}; figure 5 loses its reference points", err=True)

    grpo_dir = resolve(grpo) if grpo else None
    written = build_figures(report, scores, out_dir=resolve(out), baselines=baseline_payload,
                            grpo_dir=grpo_dir, seed=seed, n_resamples=resamples)
    for path in written:
        typer.echo(str(path))
    typer.echo(f"\n{len(written)} figure(s) written to {resolve(out)}")


@grpo_app.command("train")
def grpo_train_cmd(
    train_file: str = typer.Option("data/single_turn/train_single.jsonl", "--train"),
    probe_file: str = typer.Option("data/single_turn/probe_single.jsonl", "--probe"),
    out: str = typer.Option("runs/grpo", "--out", help="Checkpoints, log and adapter go here."),
    model: str = typer.Option("", "--model", help="Override the config's model id."),
    steps: int = typer.Option(0, "--steps", help="Override max_steps."),
    limit: int = typer.Option(0, "--limit", help="Use only the first N prompts."),
    debug: bool = typer.Option(False, "--debug", help="20 steps on the small model, to prove the "
                                                      "loop runs end to end on a local GPU."),
    fresh: bool = typer.Option(False, "--fresh", help="Ignore any checkpoint and start over."),
) -> None:
    """Train a LoRA adapter with GRPO on the single-turn set (SPEC §14). Needs the `rl` extra."""
    from handoffbench.config import resolve
    from handoffbench.rl.grpo_train import debug_overrides, load_config, train

    _setup_logging()
    cfg = load_config()
    overrides: dict[str, object] = {}
    if debug:
        # One generation group a round, derived from the config rather than fixed here: a hard-coded
        # value silently stopped dividing num_generations when the micro-batch changed, and killed
        # the local pre-flight check. See `debug_overrides`.
        overrides.update(debug_overrides(cfg["train"]))
        model = model or cfg["debug_model"]
    if steps:
        overrides["max_steps"] = steps
    summary = train(resolve(train_file), resolve(out), probe_file=resolve(probe_file),
                    model=model or None, resume=not fresh, limit=limit or None, **overrides)
    typer.echo(json.dumps(summary["behaviour"], indent=2))
    for warning in summary["warnings"]:
        typer.echo(f"WARNING: {warning}")
    typer.echo(f"adapter: {resolve(out) / 'final'}")


@grpo_app.command("eval")
def grpo_eval_cmd(
    adapter: str = typer.Option("", "--adapter", help="LoRA directory; omit for the base model."),
    data_file: str = typer.Option("data/single_turn/test_single.jsonl", "--data"),
    out: str = typer.Option("", "--out", help="Where to write the JSON; defaults beside the data."),
    model: str = typer.Option("", "--model", help="Override the config's model id."),
    limit: int = typer.Option(0, "--limit", help="Score only the first N rows (debug only)."),
) -> None:
    """Score a base model or a trained adapter on the single-turn test set. Needs the `rl` extra."""
    from handoffbench.config import resolve
    from handoffbench.rl.eval_single_turn import evaluate, render_markdown
    from handoffbench.rl.grpo_train import load_config

    _setup_logging()
    name = "grpo" if adapter else "base"
    target = resolve(out or f"runs/grpo/eval_{name}.json")
    result = evaluate(model or load_config()["model"], adapter or None, resolve(data_file), target,
                      limit=limit or None)
    typer.echo(render_markdown({name: result}))


@grpo_app.command("report")
def grpo_report_cmd(
    result: list[str] = typer.Option([], "--result", help="name=path to an eval JSON, repeatable."),
    out: str = typer.Option("runs/grpo/report.md", "--out"),
) -> None:
    """Put two eval JSONs side by side: base against the trained adapter."""
    from pathlib import Path as _Path

    from handoffbench.config import resolve
    from handoffbench.rl.eval_single_turn import render_markdown

    _setup_logging()
    results: dict[str, dict] = {}
    for item in result:
        if "=" not in item:
            typer.echo(f"--result expects name=path, got {item!r}", err=True)
            raise typer.Exit(1)
        name, path = item.split("=", 1)
        if not _Path(path).exists():
            typer.echo(f"{name}: {path} does not exist", err=True)
            raise typer.Exit(1)
        results[name] = json.loads(_Path(path).read_text(encoding="utf-8"))
    if not results:
        typer.echo("give at least one --result name=path", err=True)
        raise typer.Exit(1)
    markdown = render_markdown(results)
    target = resolve(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(markdown, encoding="utf-8")
    typer.echo(markdown)
    typer.echo(f"\nwritten to {target}")


@chart_app.command("tools")
def chart_tools() -> None:
    """List the tools an agent may call."""
    from handoffbench.chart.tools import tool_table

    typer.echo(tool_table())


if __name__ == "__main__":
    app()
