# Data pipeline

```bash
hb data download   # verified download (scripts/download.sh wraps this and prints row counts)
hb data audit      # deep integrity audit -> data/raw/audit_report.json
hb data build      # raw -> data/processed/{eicu,mimic}/*.parquet + reports (--source eicu|mimic|all)
```

## Where things live

| Path | Contents |
|---|---|
| `data/raw/mimic_demo/{hosp,icu}/*.csv.gz` | MIMIC-IV Clinical Database Demo v2.2 tables (as released) |
| `data/raw/eicu_demo/*.csv.gz` | eICU-CRD Demo v2.0.1 tables (flat, as released) |
| `data/raw/*/SHA256SUMS.txt` | official checksums, always fetched from physionet.org |
| `data/raw/download_manifest.json` | per file: sha256, size, source URL, verification time |
| `data/raw/audit_report.json` | output of `hb data audit` |
| `data/processed/{eicu,mimic}/{patients,stays,labs,meds,diagnoses}.parquet` | unified schema |
| `data/processed/cleaning_report.json` | every cleaning count below, per source and table |
| `data/processed/drug_coverage.json` | drug normaliser coverage + top 30 unmapped names |
| `data/processed/lab_map.json`, `eicu_lab_map.json` | verified analyte → MIMIC itemid / eICU labname |
| `data/processed/mimic_inputevents_map.json` | verified inputevents itemids + ingested items |

`data/` is not committed.

## Download and integrity

- Only the tables the pipeline uses are downloaded (list in `configs/data.yaml`), in parallel, resuming partial files.
- **Checksums come only from physionet.org.** Every file must match the official `SHA256SUMS.txt` or it is
  rejected and the next source is tried. Mirrors therefore cannot change the data: what is on disk is
  byte-identical to the PhysioNet release.
- Sources, in order: mirrors, then physionet.org.
  - eICU comes from a Hugging Face copy of the release, because physionet.org often serves at a few KB/s.
  - The AWS `physionet-open` bucket does not hold the raw CSVs of either demo, only MEDS/FHIR conversions.
- `hb data build` refuses to run if any required file is missing or fails its checksum.
- `hb data audit` checks the following; current result: 0 failures.
  - It re-hashes every file and re-fetches the official checksum lists.
  - It fully decompresses each file and checks the required columns.
  - It checks that primary keys are unique and non-null, and that every foreign key resolves.
  - It checks that timestamps parse.
  - It checks the published sizes: 100 MIMIC subjects and 2,520 eICU unit stays.

## Time model and availability

All times are **minutes relative to ICU (unit) admission** for that stay.

| Source | Anchor | Lab available at | Med visible at | Diagnosis known at |
|---|---|---|---|---|
| MIMIC | `icustays.intime` | `storetime` (null → `charttime` + 60 min; 0 in demo) | `starttime` | prior admissions only: their `dischtime`. Current admission codes are discharge-coded → never visible |
| eICU | unit admission (offsets) | `labresultoffset` + 60 min | `drugstartoffset` / first infusion row | `diagnosisoffset` |

Labs and meds from the same hospital admission before ICU admission get negative times.

### The chart gateway

`handoffbench/chart/view.py` is the only code that turns these tables into something a tool, a note or a
grader can read. `ChartView(stay_id, t)` enforces the time model above, and two properties hold by
construction rather than by convention:

- A view is built from a `Stay` but never stores one, so `died_in_hospital` and `t_end` are not reachable
  from a view at all. The outcome is available only through `ChartStore.outcome(stay_id)`, which a grader
  has to call on purpose.
- A medication still running at `t` has its stop time replaced with "no recorded stop". A stop time in the
  future would otherwise tell the agent what happens next, and inside the moment the two cases are
  indistinguishable anyway.

A decision time outside the stay raises `ChartTimeError`. Both sources hold results charted after unit
discharge (MIMIC 5,775 labs, eICU 34,746), so this is what keeps them unreachable.

Tools render times as hours before `t`, never as dates, and `fmt_hours_ago` raises on a negative age: a
leak becomes a crash instead of a plausible-looking line of text.

### Graders

`handoffbench/tasks/` holds deterministic graders; no model decides correctness.

- `clinical.py` — eGFR (CKD-EPI 2021, race-free) and the creatinine-rise test. Differences between two lab
  values are rounded to three decimals before any threshold comparison, because in binary floating point
  `1.2 - 0.9` is `0.29999999999999993` and would slip under a 0.3 mg/dL threshold.
- `med_safety.py` — rules R1–R4, R6, R8–R10 from `rules/med_safety.yaml`. The order under review is a
  *proposal*: it is not on the chart and is never evidence about itself. **A rule fires only on evidence
  visible at `t`**; a missing lab means the rule cannot fire, so the grader never assumes a value it
  cannot see.
- `mortality24.py` — the T3 label (the recorded outcome) kept strictly apart from the note-implied risk
  rule in `rules/mortality_note_rule.yaml`, which exists only to define what a note implies.
- `prevalence.py` — `hb tasks prevalence`; results and what they mean are in `docs/dev_notes.md` §5.

### Notes and episodes

`handoffbench/notes/` builds the handoff note the agent reads, and `handoffbench/episodes/` turns
decision points into benchmark items.

A note is **structured first, prose second**. Every clinical sentence is rendered from the structured
note, so the prose can state nothing the structure does not claim, and an error is injected as a change
to a *fact* rather than to wording. The remaining sentences are process talk that asserts nothing about
the patient; they exist because SPEC §7.1 asks for 120-200 words and a quiet chart does not fill that.

Two things a truthful note must do, both found by the verification failing:

- **Carry the trend.** A rule that reads the creatinine *rise* cannot fire on a note that quotes one
  number, so a mention carries the earlier value ("creatinine 1.4, up from 0.9"). It is quoted whenever
  a second result exists, never only when it changes the answer, so its presence is not a tell.
- **Name the drug the answer turns on.** The note lists six medications; an ICU patient may have twenty
  active orders. Classes the proposed drug's rules read are listed first and are never truncated.

**Label-flip verification** (`notes/verify.py`) is the invariant everything rests on. The chart the note
implies is rebuilt from the structured note and the same deterministic grader runs on it. An episode is
kept only if the labels relate as its condition requires. T1 compares against the true label; T3 compares
against the note-risk rule on the *true chart*, because no handoff can imply whether a patient will die.
When no error flips the label, the episode is recorded as CORRECT and the fallback is counted, so the
condition shares in `split_manifest.json` are the achieved ones, not the requested ones.

**Splits** are by patient, never by episode, and eICU test hospitals are held out whole: a patient with
any stay in a held-out hospital goes entirely to test.

```bash
hb episodes build      # sample, verify and write data/episodes/*.jsonl + split_manifest.json
hb episodes verify     # re-check the invariants and patient separation of what was written
hb episodes show <id>  # one episode: facts, discrepancy, evidence and the rendered note
```

### Running a model (`env/`, `llm/`, `eval/runner.py`)

An episode is a text loop. `HandoffEnv.reset()` builds the system prompt (task instruction, tool list,
protocol, handoff note); `step(text)` parses one tagged block and answers it. A `<tool>` block runs the
real chart tool and counts against a budget of 8; a `<submit>` block ends the episode, except when the
recovery turn fires, which hands over the evidence and asks once more. Unparseable output gets two
retries and then ends the episode as a format failure. Prompts carry a version, `PROMPT_VERSION`,
because it is part of the cache key: editing a prompt must not reuse answers to the old one.

Every model call goes through `llm/client.py`, which does cache -> rate limit -> request:

* **Cache** (`runs/cache.sqlite`), keyed by provider, model, messages, temperature, max_tokens, seed
  and prompt version. A cache hit never reaches the network and never counts against a daily cap, so a
  re-run of the same experiment is free.
* **Rate limit** per provider: a token bucket for requests a minute and a persisted daily count. The
  count is written to disk because a free tier counts calls per day whether or not our process
  restarted. When one provider hits its cap it is paused and the others keep running.
* **Retries** on 429, 5xx and timeouts, up to 6 tries, with exponential backoff and jitter, honouring
  `Retry-After`.
* **Per-model `max_tokens`**: a model that reasons before answering spends part of the budget on
  reasoning the API returns separately, so the shared default of 600 leaves it with an empty answer.

Runs are resumable and idempotent. Each finished episode is appended to
`runs/{run_id}/trajectories.jsonl` and flushed with `fsync`, and a re-run skips the
(episode, model, prompt variant) keys already on disk. A truncated last line is skipped rather than
fatal, and the next append repairs the missing newline instead of gluing onto the fragment, so a run
killed mid-write loses nothing but the episode it was in the middle of.

**Batches.** A split runs in batches of 25 by default. Only unfinished episodes are batched, so each
batch is a unit of progress: `runs/{run_id}/progress.json` is rewritten as each one ends, and running
the same command again carries on from there. `--max-batches` does part of the work now and leaves the
rest. A provider hitting its daily cap stops after the batch in flight rather than mid-episode.

On the local 8B model one episode takes about a minute (33 s a turn, 1.9 turns), so a batch of 25 is
roughly half an hour and the full 400-episode test set about seven hours.

```bash
hb llm status                                               # keys, limits, usage today
hb llm models                                               # re-check ids against each live /models
hb eval --model local-qwen8b --split dev --limit 10         # quick smoke run
hb eval --model local-qwen8b --split test --batch-size 25   # the real thing; re-run to carry on
hb eval --model local-qwen8b --split test --max-batches 4   # about two hours, then stop
```

`--limit` is refused on the test split: the reported test set is never shrunk. To do the test set a
piece at a time, use `--max-batches`, which leaves the rest of the set to be finished rather than
dropping it.

## Cleaning rules

### Patients and stays
- eICU `age` `"> 89"` → 90 (98 stays). Stays with unknown sex or age are dropped (6 eICU stays).
- MIMIC age at a stay = `anchor_age` + (ICU admission year − `anchor_year`).
- Outcome: MIMIC `hospital_expire_flag`; eICU `hospitaldischargestatus == "Expired"`. 28 eICU stays have no
  status → `died_in_hospital = None` (excluded from mortality labels, kept for medication tasks).
- The patient row carries no outcome fields. 19 eICU patients have stays at more than one hospital, so
  `hospital_id` is also stored per stay.

### Labs (10 analytes)
Order of operations: select analyte → parse number → convert unit → plausibility → exact de-duplication.
- Identifiers are verified at build time and the build fails on any mismatch.
  - MIMIC itemids are checked against `d_labitems` labels.
  - eICU labnames are checked against the distinct values in the data.
- Non-numeric values are dropped. Leading comparators (`<`, `>`, `<=`, `>=`) are stripped and counted.
  eICU rows with an empty numeric result fall back to `labresulttext` (130 rows).
- Canonical units are table-driven (`handoffbench/data/units.py`): creatinine mg/dL (µmol/L ÷ 88.4),
  K/Na mEq/L (mmol/L × 1), glucose mg/dL (mmol/L × 18.016), BUN mg/dL, Hb g/dL (g/L × 0.1), platelets and
  WBC K/µL, INR ratio (MIMIC null unit = ratio), lactate mmol/L. Unknown units are dropped and counted.
- Plausibility (inclusive, canonical units): creatinine 0.1–25, K 1–10, Na 100–190, glucose 10–2000,
  BUN 1–300, Hb 2–25, platelets 1–2000, WBC 0.1–500, INR 0.5–20, lactate 0.1–30.
- MIMIC lab rows with null `hadm_id` (mostly ED draws) are attached to the subject's admission when
  `charttime` ∈ [admittime − 24 h, dischtime] (1,558 attached, 3,411 outside any window dropped).
  None of them fall inside an ICU stay.
- When one stay has several different results for the same test at the same collection time, they are averaged
  into one row (eICU 230, MIMIC 15 groups). The merged row is available only when the last of them was available.
- Glucose is the laboratory glucose only (eICU `glucose`, MIMIC 50931). eICU `bedside glucose` is not used.

### Medications
- eICU: cancelled orders are dropped (2,636).
- eICU: empty `drugname` (41% of rows) is backfilled from `drughiclseqno`, using the most common name seen
  for that ingredient code (20,148 rows, tagged `name_source = "hicl"`). Backfill is used only for codes where
  at least 90% of the named rows share that name's drug classes. Three codes fail the check and are not used
  (406 rows): one grab-bag code (insulin, lorazepam, famotidine, ...) and two vancomycin codes where the
  brand "VANCOCIN" (possibly oral) is unclassified. Rows that stay empty are dropped (9,399).
- eICU `drugstopoffset == 0` is a missing-value sentinel: 2,003 rows sit exactly at 0, versus 86 at -1.
  When the order starts after admission, the stop is treated as unknown and the order stays open (1,125 rows).
- An order whose stop precedes its start is kept as visible but never active (`t_stop = t_start`):
  3,083 eICU, 646 MIMIC (mostly sliding-scale insulin discontinued before its start).
- eICU `dosage` values of the form "<number> <unit code>" (6%) are decoded: 1 = mL, 3 = mg, 4 = g,
  5 = units, 7 = mEq, 8 = mcg. The codes were inferred from the drugs that carry them; unknown codes are dropped.
- Routes are normalised (SC/SubQ/Subcutan → SC; IV/IV Push/IVPB → IV; PO/Oral/NG → PO).
- **Infusions** are merged into the same table (`kind = "infusion"`):
  - eICU `infusiondrug` has charted rate rows. A drug is running from a row with rate > 0 (or blank)
    until a rate-0 row or until 240 min pass without a new row (median charting gap 60 min).
  - This equals the real-time rule "the latest row at or before t is running and less than 240 min old",
    which uses no future rows; a property test checks they agree.
  - Each constant-rate stretch is its own order, so the dose shown at t was charted at or before t.
    Infusions are capped at unit discharge.
  - MIMIC `inputevents`: segments are kept; contiguous segments with the same rate are merged. Rows
    without a rate (e.g. SC heparin prophylaxis doses) are `kind = "administration"`.
  - Only infusions whose name maps to a drug class are ingested.
- Exact duplicates are removed.

### Drug normaliser (`rules/drugs.yaml`)
- Classes: anticoagulant, nsaid, potassium_supplement, acei_arb, insulin, vasopressor, metformin,
  loop_diuretic, nephrotoxin.
- Matching uses case-insensitive regexes with word boundaries plus per-class exclusions:
  - flush, lock, CRRT, priming and dialysis heparin are not anticoagulation;
  - KCl in CRRT fluid is not a supplement;
  - topical and ophthalmic forms are excluded;
  - oral and enema vancomycin are not nephrotoxic;
  - epinephrine with local anaesthetic, inhaled or nasal is not a vasopressor.
- Every unmapped name containing a class-drug stem was reviewed; all of them are intentional exclusions.
- **Therapeutic vs prophylactic anticoagulation** (used by the bleeding rules):
  - Unfractionated heparin counts as therapeutic when it is a running infusion, given IV, or given at a
    dose > 7,500 units.
  - SC heparin at ≤ 7,500 units, or at an unknown dose, is prophylactic. So is any item named "prophylaxis".
  - Enoxaparin ≤ 40 mg and dalteparin ≤ 5,000 units are prophylactic; weight-based enoxaparin is therapeutic.
  - Warfarin and the direct oral anticoagulants are always therapeutic.
- Coverage is in `drug_coverage.json`. Low percentages are expected because most drugs (analgesics, fluids,
  sedatives) belong to none of the classes.

### Diagnoses
- eICU: `diagnosisstring` at `diagnosisoffset`; exact duplicates removed.
- MIMIC: ICD codes mapped to `long_title`. Codes of the current admission are stored with `t_known = None`
  and are never shown. Codes from earlier admissions that ended before this admission began are visible
  from their discharge time.

## Output counts (current build)

| Source | patients | stays | labs | meds | diagnoses |
|---|---|---|---|---|---|
| eICU | 1,836 | 2,514 | 121,357 | 67,060 | 24,620 |
| MIMIC | 100 | 140 | 17,461 | 18,643 | 5,491 |

Every row is validated against the pydantic schema (`handoffbench/data/schema.py`) before writing.
NaN in a required field is an error; NaN in an optional field (e.g. `t_stop`) becomes None.
