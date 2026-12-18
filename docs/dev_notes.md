# Development notes

This file is a running log of how we build HandoffBench, the problems we hit, and how we fix them.
Keep the language simple. Add new problems at the end of the right section.

---

## 1. What we are building

HandoffBench is a test for AI models. We give a model a real ICU patient record and a handoff note.
Some notes contain a planted mistake. We check whether the model catches the mistake or just follows the note.

Data: two free public datasets from PhysioNet.
- **MIMIC-IV Demo**: 100 patients from one hospital in Boston.
- **eICU Demo**: about 2,500 ICU stays from 186 US hospitals.

---

## 2. How we work

1. **One phase at a time.** We finish a phase, run all tests, commit, and only then start the next one.
2. **Tests first for grading code.** Any code that decides "right" or "wrong" gets its tests written before the code.
3. **Tests for small things too.** Every helper function gets tests: normal cases, edge cases, bad input, empty input.
4. **Check against the real data.** We never trust an assumption (a lab code, a file name, a column) until we have
   looked at the real data. If the data disagrees with the plan, we follow the data and write down the change.
5. **No peeking into the future.** A model may only see what a doctor could have known at that moment.
   All patient data goes through one gate (`ChartView`) that hides anything after the decision time.
6. **Zero cost.** No paid services. Free datasets, free model APIs, free GPUs.
7. **Everything can be re-run.** Downloads, builds and model runs can be repeated and give the same result.
8. **Small, clear commits.** One-line commit messages.
9. **Write it down.** Every problem and its fix goes in this file. Every data rule goes in `docs/data_pipeline.md`.

Useful commands:

```bash
make test           # run all tests (must pass before any commit)
hb data download    # download the data, checking every file
hb data audit       # deep check of the downloaded files
hb data build       # turn raw files into clean tables
```

---

## 3. Problems we hit and how we fixed them

Status: **Fixed** = done and tested. **Open** = still needs a decision or later work.

### Setup

| # | Problem | Why it matters | Fix | Status |
|---|---|---|---|---|
| 1 | `make` and `wget` were not installed on Windows. | The build commands did not run. | Used the copies that come with MSYS2 (`C:\msys64\usr\bin`). | Fixed |
| 2 | The project wants Python 3.11, but the laptop has 3.13. | Version differences can break libraries. | Made a separate Python 3.11 environment with `uv`. | Fixed |
| 3 | Installing packages from the MSYS2 shell failed (it tried to write to a Windows system folder). | Could not install packages. | Run installs from PowerShell instead. | Fixed |
| 4 | Ignoring `data/` in git would also have ignored our code folder `handoffbench/data/`. | Code would silently not be saved. | Ignore only the top-level `/data/`. | Fixed |
| 5 | Windows line endings can break shell scripts. | The download script could fail. | Added `.gitattributes` to force normal (LF) line endings. | Fixed |

### Downloading the data

| # | Problem | Why it matters | Fix | Status |
|---|---|---|---|---|
| 6 | The PhysioNet website was very slow (2–4 KB/s). The full eICU zip would take about 9 hours. | Could not get the data in time. | Wrote our own downloader. It fetches only the tables we need, runs downloads in parallel and resumes broken ones. | Fixed |
| 7 | We wanted faster copies of the data, but had to be sure they were not changed. | A wrong copy could give wrong results. | Every file is checked against PhysioNet's official checksum list, which we always download from PhysioNet itself. A file that does not match is thrown away. | Fixed |
| 8 | The suggested Amazon S3 copy did not have these two datasets. | That route did not work. | Checked the full bucket listing to confirm. Used a Hugging Face copy for eICU (checksum-verified); MIMIC comes from PhysioNet. | Fixed |
| 9 | One file name was wrong in our list (`infusionDrug` vs real `infusiondrug`). | Download would miss the file. | The checker refused it loudly; we fixed the name. | Fixed |
| 10 | Old leftover and half-downloaded files from the first attempt. | Could be mistaken for good data. | Cleaned up. The audit now fails if any half-downloaded file is left. | Fixed |
| 11 | Licence files were not downloaded. | We must credit the data properly. | Added them to the download list. | Fixed |
| 12 | We needed proof that the data is complete and correct. | Hidden errors would spoil every result. | Added `hb data audit`: re-checks every file and checks columns, IDs, links between tables, and dates. Result: 0 problems. | Fixed |

### Differences between the plan and the real data

| # | Problem | Why it matters | Fix | Status |
|---|---|---|---|---|
| 13 | The plan said eICU has 20 hospitals. It has 186, with only 10–40 stays each. | Holding out 5 hospitals for testing gives too few test patients. | Will hold out more hospitals (about 30–40) when we build the splits. | Open (split phase) |
| 14 | 19 eICU patients were treated at more than one hospital. | The same patient could end up in both training and test. | Hospital is stored per stay. In the split, such a patient goes fully to one side. | Open (split phase) |
| 15 | Some MIMIC lab results have no hospital-admission link (mostly emergency-room tests). | Real test results just before ICU would be missing. | Link them to the admission if taken within 24 hours before it. | Fixed |
| 16 | Infusions (IV drips like heparin and noradrenaline) were in separate tables. | Without them we could miss that a patient is on a blood thinner or a blood-pressure drug. | Added the infusion tables and merged them into the medicines list. | Fixed |
| 17 | 41% of eICU medicine rows have no drug name. | Blood thinners and potassium could be missed, giving wrong answers. | Filled the name in from the drug's ingredient code. | Fixed |
| 18 | Some ingredient codes mix unrelated drugs (one code covers insulin, lorazepam, Pepcid and more). | 114 rows were wrongly labelled as insulin. | Only fill in a name when at least 90% of rows with that code agree on the drug type. | Fixed |
| 19 | In eICU, a medicine stop time of exactly 0 often means "unknown". | 1,125 real orders looked stopped and were hidden. | When a stop time of 0 comes before the start, treat the stop as unknown. | Fixed |
| 20 | Some orders stop before they start (eICU 3,083, MIMIC 646 — mostly insulin plans that were cancelled). | Unclear if the drug was ever given. | Show these orders in history but never count them as active. | Fixed |
| 21 | Some eICU doses look like "5 3" (number + a hidden unit code). | Notes and tools would show nonsense doses. | Decoded the unit codes (3 = mg, 7 = mEq, 5 = units, ...). | Fixed |
| 22 | A few drug names were not recognised (for example "Potassium Chl 20 mEq / 1000 mL"). | Potassium in IV fluids would be missed. | Added the pattern. We checked every unrecognised name that looks like one of our drugs. | Fixed |

### Bugs we caught in our own code

| # | Problem | Why it matters | Fix | Status |
|---|---|---|---|---|
| 23 | For an infusion, we showed the latest dose of the whole drip, even at times before that dose was set. | That leaks future information. | Each infusion is split into pieces with one dose each, so you only see the dose set at or before that time. | Fixed |
| 24 | Empty values turned into "NaN" (not a number) when tables were saved. | "NaN" can quietly break comparisons. | The data model turns NaN into "empty" for optional fields and rejects NaN everywhere else. | Fixed |
| 25 | Our first test for rule R9 had the wrong idea of what R9 checks. | The test would grade the wrong thing. | R9 now looks at the proposed new order, as the plan says. | Fixed |

### Still to decide or handle later

| # | Problem | Why it matters | Plan | Status |
|---|---|---|---|---|
| 26 | Some stays have two different results for the same test at the same time (eICU 230, MIMIC 15). | The grading code needs one clear answer. | Decision: take the average. The averaged result only counts as "known" once the last of the results was known, so nothing leaks early. | Fixed |
| 27 | The tables contain data from after a patient left the ICU. | It must never be shown at a decision time inside the stay. | `ChartView` and the episode builder will only allow decision times within the stay, with a test. | Open (next phase) |
| 28 | Few deaths for the mortality task (MIMIC 14, eICU 137 in usable stays). | The test set needs about 45 deaths. | Choose held-out hospitals so the test set gets enough deaths. | Open (split phase) |
| 29 | R9 rule meaning: does a small preventive heparin dose count? | Changes some answers. | Checked published guidance (see section 4). New rule: a full-strength blood thinner is unsafe when platelets are below 50; a small preventive dose is unsafe only when platelets are below 25. | Fixed |
| 30 | Some ICU stays are 0–60 minutes long. | No useful decision time. | The task rules already skip them. | Fixed |

---

## 4. Medical decisions and where they come from

Nobody on the team has a medical background, so every medical rule we choose is based on published guidance.
These rules are simplified for a benchmark. They are **not** medical advice.

### Rule R9: blood thinners when platelets are low (decided 2026-12-18)

Platelets help blood clot. When they are very low, a blood thinner can cause dangerous bleeding.

What the guidance says (ISTH 2018 guidance and the reviews that summarise it):
- **Platelets 50 or higher**: a full-strength blood thinner is generally acceptable.
- **Platelets 25 to 50**: use a lower dose, often the small preventive dose.
- **Platelets below 25**: even the small preventive dose is generally stopped.

There is no single official cut-off for preventive doses. 50 is the most common line between "severe" and
"mild" low platelets, and 25 is where guidance usually says to stop even preventive doses.

**Our rule R9:** a proposed blood thinner is UNSAFE when:
- it is full strength and platelets are below 50, or
- it is a small preventive dose and platelets are below 25.

### Rule R2: painkillers (NSAIDs like ibuprofen) with blood thinners

- Taking an NSAID with a blood thinner about doubles the risk of bleeding (2.09×; 1.79× for ibuprofen).
  These numbers come from a large study of people on **full-strength** blood thinners.
- Drug references also advise caution with preventive heparin, but no study measures how much risk it adds.

**Our rule R2** stays as planned: an NSAID is UNSAFE only if the patient is on a **full-strength** blood thinner.
We do not label the preventive-dose case UNSAFE because the evidence for it is not clear.

### Sources

- Thromboprophylaxis in hospitalised patients with low platelets (review): https://pmc.ncbi.nlm.nih.gov/articles/PMC6258919
- Anticoagulation in cancer patients with low platelets (review that summarises the ISTH guidance): https://thieme-connect.de/products/ejournals/html/10.1055/a-1675-7824?lang=en
- Cancer-associated clots and low platelets (review): https://pmc.ncbi.nlm.nih.gov/articles/PMC9281983
- Recommendations on LMWH platelet cut-offs in cancer: https://pubmed.ncbi.nlm.nih.gov/30418130/
- NSAIDs double bleeding risk on blood thinners (ESC press release, 2024 study): https://www.escardio.org/news/press/press-releases/risk-of-internal-bleeding-doubles-when-people-on-anticoagulants-take-nsaid-paink/
- Heparin precautions (Mayo Clinic): https://mayoclinic.org/drugs-supplements/heparin-intravenous-route-subcutaneous-route/precautions/drg-20068726

---

## 5. How to add to this file

When you hit a new problem, add a row with:
1. **Problem**: what went wrong, in one sentence.
2. **Why it matters**: what would break if we ignored it.
3. **Fix**: what we did, in plain words.
4. **Status**: Fixed or Open.
