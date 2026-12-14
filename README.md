# Topical-Nanocarriers

A quote-verified dataset of nanocarrier-vs-conventional-vehicle **skin-retention** comparisons mined from open-access papers, a model with **calibrated prediction intervals**, an **evidence-gap map**, and a tool-using assistant that answers questions about the data. The dashboard, report and assistant are named **SkinRetain**.

**Quick links:** [dashboard](docs/index.html) · [technical report with figures](docs/overview.html) · [overview and visual](#the-overview-of-approach-and-a-visual-summary) · [method in detail](#technical-description-of-the-method-and-implementation-in-detail) · [run it](#how-to-run-it)


## Introduction

An example of a common topical cream is corticosteroids, known to treat skin conditions such as eczema, contact dermatitis, and psoriasis. For someone who has acute conditions there is a high retention of the topical cream, whilst chronic conditions can have a more moderate retention.
A topical nanocarrier is an engineered, nanometer-scale "delivery vehicle" for ingredients, designed to help improve retention, allow controlled, targeted release on the skin, and boost hydration of the skin barrier.

Marine-derived materials and marine organisms are a popular subset of biomedical formulations. Polysaccharides from algae and crustaceans are often used as biopolymers and engineered into nanocarriers. As well as serving as a nanocarrier, these marine-derived materials can also offer an anti-microbial effect on the skin.

## Gap

Evidence that nanocarriers in topical creams improve skin retention is scattered across papers, reported inconsistently, and difficult to compare across formulations and skin models. Uncertainty and accompanying permeation are often overlooked, while marine-derived evidence is scarce and dominated by chitosan. Broader challenges such as clinical translation, material sourcing, toxicity, and manufacturing scale-up also remain unresolved.

## What this project aims to address

The project consolidates 314 comparisons from 140 papers into a checkable dataset with source quotes, reported ± values, and paper links. It quantifies variability, calibrates predictive uncertainty, examines retention alongside permeation, and maps missing comparisons. It characterises and exposes evidence gaps rather than solving the underlying biological or manufacturing challenges.

## Potential impact

The tool aims to help researchers make better-informed decisions by checking reported benefits, interpreting uncertainty, and identifying priorities for future experiments. It may also support more consistent reporting and experimental protocols. It does not establish clinical effectiveness or directly address sourcing, toxicity, or scale-up.


## The overview of approach and a visual summary

**Headline.** On compounds the model has not seen, it does *not* beat predicting the mean (held-out RMSE 1.04 vs 0.97). About 46% of the variance in ln(RER) lies between papers, which a molecule-and-carrier model cannot see. What the project delivers is the checked evidence table and uncertainty that holds up: raw quantile intervals cover 52.9% of held-out results against an 80% claim, and conformal calibration restores about 80%.

| | |
|---|---|
| **Data** | 314 comparisons · 140 open-access papers · 115 molecules · 22 marine-carrier rows (10 papers, almost all chitosan) |
| **Target** | RER = drug retained in skin with the nanocarrier ÷ with a conventional vehicle; the model works with ln(RER), where 0 means no benefit |
| **Evaluation** | 5-fold cross-validation grouped by molecule (no drug appears in both train and test) |
| **Deliverables** | `dataset.csv` · calibrated intervals · evidence-gap map · static dashboard · local tool-using assistant · 26 tests |

![Pipeline from open-access papers through extraction and verification to dataset.csv and its four consumers](docs/img/pipeline.svg)

*Figure 1. Dashed amber boxes are language-model steps, solid teal boxes are deterministic code, blue boxes are data. Counts are real: 530 papers read, 437 records proposed, 314 rows kept.*

The approach rests on five decisions:

1. **Verify, don't trust, the extraction.** A language model proposes each comparison, but it must return a verbatim quote containing both values. Code checks that the quote is really in the paper and that the numbers are really in the quote. A second, stronger model then checks units and which arm is which. Anything that fails is rejected with a reason.
2. **Model a ratio.** RER divides retention with the nanocarrier by retention with the comparator in the same study, so µg/cm², µg/g and % of dose can share one table and one target.
3. **Evaluate on molecules the model has not seen.** Folds are grouped by InChIKey. A random split would let the model memorise drugs.
4. **Report uncertainty that is checked, not assumed.** Quantile intervals are calibrated with conformal prediction and their coverage is measured on held-out compounds, overall and by group.
5. **Let an assistant answer only through tools.** A local language model can reach the data only through nine deterministic tools, and a code verifier checks every paper ID and number in its answer against what the tools returned.

## Technical description of the method and implementation in detail

### Corpus

* `fetch_corpus.py` pulls open-access JATS XML from PubMed Central through NCBI E-utilities. Marine-polysaccharide carriers are **deliberately oversampled**. Queries enumerate polymer names (chitosan, alginate, carrageenan, fucoidan) because the bare word "marine" maps to the MeSH term for military personnel.
* `expand_corpus.py` widens the search with relaxed queries, since many papers report skin retention only in the results section. A small model (Haiku) screens each abstract (1,303 screened: 88 yes, 275 maybe, 940 no) and the top candidates, marine first, are downloaded.
* Result: 531 full-text papers in `papers/` (170 from marine queries, 361 comparison). Only open-access papers are used.

### Extraction and verification (`extract.py`, `schema.py`)

Each paper becomes plain text (title, abstract, body sections, tables flattened with their column headers, figure captions). The extractor (Sonnet) returns a list of `RetentionRecord`s through a forced tool call, validated by a Pydantic schema (`schema.py`):

| Group | Fields |
|---|---|
| Provenance | `evidence_quote` (verbatim; table pieces are joined with ` [...] `, and the header row is always included) |
| Payload | `drug_name`, `drug_smiles` (only if the paper prints one) |
| Carrier | `carrier_class` (15 classes), `carrier_material`, size, zeta potential, PDI, encapsulation efficiency |
| Experiment | `skin_model`, `timepoint_h`, `applied_dose` |
| Numbers | `retention_nanocarrier`, `retention_comparator`, `retention_unit` (µg/cm², µg/g tissue, % of dose, fold change only), `comparator_type` |
| Secondary | `permeation_nanocarrier`, `permeation_comparator` |

The prompt rules that matter most: the comparator must be a **conventional vehicle**, never another nanocarrier; retention means drug recovered *from* the skin, not permeation, release or encapsulation; unreported values are `null`, never guessed; a result given only as a fold-change is kept as such (comparator fixed at 1); values that exist only as a bar chart are skipped.

Each record then passes two gates:

1. **Deterministic pre-check (code, free).** Every fragment of the quote is normalised (Unicode NFKC, µ/μ to `u`, dash variants to `-`, whitespace collapsed, lower-cased) and must appear in the normalised paper text. Both retention values must appear among the numbers in the quote (within 0.1%); for fold-change-only records, the fold value must.
2. **Judge (Opus).** Given only the quote and the extracted fields, it accepts or rejects on units, arm assignment and what was measured, and must give a reason.

Of 437 proposed records, 20 failed the pre-check and 68 failed the judge (20.1% rejected, mostly units the quote does not state); 349 were accepted. Every API call is priced against a spend ledger with a hard cap (`BUDGET_USD`, default 50). Extraction is resumable: processed papers are logged and skipped on a re-run.

![Funnel from 437 proposed records to 314 dataset rows](docs/img/funnel.svg)

*Figure 2. Each stage removes records for a stated reason.*

### Normalisation (`normalize.py`, `pm_values.py`)

* Duplicates are dropped on (paper, drug, carrier material, timepoint, both values). Rows with non-positive values (5) and a manual non-skin exclusion (2 rows, one membrane-model paper) are removed.
* `RER = retention_nanocarrier / retention_comparator`; `ln_rer = ln(RER)`. Ratios above 50 or below 0.02 are flagged for review.
* Drug names are cleaned and resolved to a SMILES and **InChIKey** through PubChem (cached in `drug_lookup.csv`). Rows without an identity (28) are dropped because the group split needs one.
* Missingness flags are added for size, zeta, PDI, encapsulation and time. Imputation is **not** done here; it happens inside each CV fold.
* **± values.** `pm_values.py` finds the ± printed right after each retention value in the quote (`sd_nano`, `sd_comp`). From the full text it guesses, per paper, whether errors are SD or SEM (`err_type`) and the most common replicate count (`n_rep`). `relerr_ln_rer` is a delta-method noise proxy from the printed values; `se_ln_rer` is filled only when the label is SD or SEM and n is known. These paper-level labels are guesses from text.

`dataset.csv` has 39 columns: the extracted fields above, plus `rer`, `ln_rer`, `rer_flag`, `drug_clean`, `inchikey`, `smiles_final`, `marine`, the `*__missing` flags, `judge_reason`, and the ± columns.

### Model and evaluation (`model.py`)

Target: `ln_rer`. Three feature blocks are built, and imputation, scaling and PCA are fit on the training fold only:

* **Formulation** (from the extraction): size, log size, zeta, PDI, encapsulation, time, their missingness flags, and one-hot carrier class, skin model, comparator type and reporting unit.
* **RDKit**: ten descriptors (logP, TPSA, molecular weight, H-bond donors and acceptors, rotatable bonds, ring count, fraction sp3, molar refractivity, heavy-atom count).
* **ChemBERTa**: frozen embeddings, masked mean pool, PCA to 10 components fit on the training molecules.

An **ablation ladder** adds one block at a time (LightGBM: 8 leaves, 600 trees, learning rate 0.05, subsample 0.8, column sample 0.6; ridge for the ChemBERTa rung) against a predict-the-training-mean floor. Folds are `GroupKFold(5)` on InChIKey; a random 5-fold split is reported beside it. `diagnostics.py` adds a permutation test, residual checks and a paired bootstrap that resamples papers.

![Held-out RMSE of four models versus the mean baseline](docs/img/rmse.svg)

*Figure 3. No feature set beats the mean on held-out compounds; fold-to-fold spread covers the baseline (paired paper-bootstrap MSE difference +0.095, 95% CI −0.051 to +0.235).*

### Calibrated intervals (`model.py`, `mondrian.py`)

Intervals use **conformalised quantile regression** with the formulation-only model:

1. Fit LightGBM at the 10th and 90th percentiles on two thirds of the training molecules.
2. On the remaining third, score each observation by how far it falls outside its band.
3. The correction Q is the ⌈(n+1)·0.8⌉-th smallest score; the test band is widened by Q on both sides.

The split is by molecule, so calibration is itself compound-held-out. `mondrian.py` repeats this with Q computed **within a group** (carrier class, comparator or skin model), falling back to the global Q for groups with fewer than ten calibration rows, over ten random calibration splits.

![Coverage of 80% intervals](docs/img/coverage.svg)

*Figure 4. Raw quantile intervals cover 52.9%; conformal calibration restores about 80%. Porcine ear skin is under-covered by a shared correction.*

### Analyses

* **Variance decomposition** (`mixed_effects.py`): a random-intercept model per paper, fit by REML (implemented directly with SciPy, profiling the variance ratio), with paper-resampling bootstrap CIs. ICC 0.46 (95% CI 0.24 to 0.66).
* **Selectivity** (`selectivity.py`): ratio of RER to the permeation ratio for the 113 comparisons that report permeation.
* **Publication bias** (`pubbias.py`): share of RER above 1, plus a small-study (funnel-style) regression of ln RER on the relative error from the printed ±, with paper-clustered CIs.
* **Evidence gaps** (`interval_grid.py`): interval and paper counts for every carrier × comparator × skin-model combination; cells with no paper are the gaps.
* **Marine subgroup** (`model.py`): prespecified comparison of marine-polysaccharide and other carriers, with paper-bootstrap CIs.

![Between-paper share of variance](docs/img/variance.svg)

*Figure 5. About 46% of the variance in ln(RER) is between papers.*

### Assistant (`tools.py`, `agent.py`, `serve.py`, `eval_agent.py`)

![The model reaches data only through nine tools; a verifier checks its answer](docs/img/assistant.svg)

*Figure 6. A tool-calling loop on a local model, then a code verifier.*

* **Model.** A local model served by LM Studio through its OpenAI-compatible API (default `qwen/qwen3.6-35b-a3b`, temperature 0.2). No API spend, and no data leaves the machine.
* **Tools** (all deterministic, over `dataset.csv`, `results/` and a TF-IDF index of the paper text):

| Tool | Returns |
|---|---|
| `dataset_overview` | size, composition, definition of RER |
| `summarize` | rows, papers, mean ln RER with paper-bootstrap CI for any filter; optional breakdown |
| `list_rows` / `get_row` | individual comparisons with ± values; full detail with the source quote |
| `predict_interval` | 80% interval for a carrier / comparator / skin model and how much data supports it (flags never-observed combinations) |
| `compare_groups` | difference in mean ln RER with a paper-bootstrap CI and a "distinguishable" flag |
| `evidence_gaps` | carrier × comparator cells with the least evidence |
| `search_papers` | quotable passages from the source papers |
| `model_performance` | held-out error vs the mean, coverage, variance split, bias summary |

* **Loop.** At most 8 rounds; a repeated call returns a stub; a bad argument returns the valid values so a small model can retry.
* **Prompt rules.** Answer only from tool results; give the row and paper counts behind any claim; report whether a CI excludes zero; say plainly when a combination was never observed; no clinical or formulation advice; decline off-topic questions.
* **Verifier** (`agent.verify`, plain code). A cited PMCID must have been returned by a tool or typed by the user. Every non-trivial number must match a tool-returned value within rounding, or a simple transform of one (×100, exp, 1 − x). Failures are shown as a warning with the offending items. It checks provenance, not reasoning.
* **Eval.** `eval_agent.py` runs 15 programmatic cases (grounding, honesty about missing data, refusals, verification). Three consecutive runs passed 13, 15 and 15 cases with every answer verified. The checks were loosened several times after correct answers missed a phrase, so treat it as a smoke test, not a held-out benchmark.
* **Server.** `serve.py` serves the dashboard and `/api/ask` on localhost, runs one generation at a time, caps request size, and rebuilds the client's chat history so it cannot inject system or tool messages.

### Dashboard (`build_site.py`, `site_template.html`)

`build_site.py` embeds the data and results into one static HTML file (`docs/index.html`), so it opens from a clone and deploys as a static site. Views: **Explorer** (facet filters, sortable table, CSV export, per-row drawer with the source quote, ± values, interval and a retrieved explanation) · **Predict** · **Intervals** · **Evidence gaps** · **Subgroups** · **Model** · **Ask** · **Methods**. `build_overview.py` builds the technical report (`docs/overview.html`) and the figures in `docs/img/` from the same files.

### Choices and trade-offs

* **Ratio target, not absolute retention**, so mixed units combine; the price is losing absolute scale.
* **Quote-or-reject extraction** trades recall for precision: some real comparisons are rejected. Recall was not measured.
* **Formulation-only model for intervals**, because it was the best of the ladder and no rung beat the mean; the intervals mainly express how noisy the target is.
* **Papers as the resampling unit** wherever uncertainty is reported, since rows within a paper are correlated.
* **Local model for the assistant** to keep the demo free and private, at the cost of run-to-run variation.

---

## Results

| Question | Result |
|---|---|
| Does any model beat predicting the mean on new compounds? | No. RMSE 1.04 to 1.06 vs 0.972 for the mean; R² negative for all |
| Are raw quantile intervals trustworthy? | No: 52.9% coverage against an 80% claim |
| Does conformal calibration fix that? | Yes: 77.7% on the headline split, 81.5% averaged over 10 splits |
| Does calibrating within groups help? | Modestly. Porcine ear skin 70.2% → 75.2%, at wider intervals; groups of 5 to 7 rows stay under-covered either way |
| Where does the variance sit? | About 46% between papers (ICC 0.46, CI 0.24 to 0.66) |
| Publication bias? | RER > 1 in 90.8% of rows and 91% of papers; no detectable funnel asymmetry (slope +0.68, CI −0.72 to 2.35) |
| Do marine carriers differ? | Not distinguishable: 2.56× vs 2.93× mean RER, overlapping intervals (22 rows, 10 papers) |
| Where is evidence missing? | Chitosan vs a gel appears in no paper; PLGA, SLN and niosome vs a free-drug suspension also have none |

---

## How to run it

### Look at the results (no install)

Clone the repo and open the files in a browser; all data is embedded.

```bash
open docs/index.html        # interactive dashboard (macOS; double-click on other systems)
open docs/overview.html     # technical report with figures
```

The **Ask** tab shows ten recorded answers unless the live assistant is running (see [Use the assistant](#use-the-assistant)).

### Install

Tested on Python 3.15.0 (macOS, Apple silicon); `pyproject.toml` declares ≥ 3.11, and the CI workflow targets 3.12 but has not been run.

```bash
git clone https://github.com/aaweeranarawat/Topical-nannocarrier-predictor.git
cd Topical-nannocarrier-predictor
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # or requirements-lock.txt for the exact versions used
pip install -r requirements-chemberta.txt   # optional: torch + transformers for the ChemBERTa rung
make test                                # 26 tests, ~0.1 s, no network or key needed
```

`make` targets use `.venv/bin/python`; if your environment is elsewhere, run `make PY=python <target>`. The first `import anthropic` can take a minute or two on a fresh environment.

### Rebuild the analyses and dashboard from the committed data (no API key)

```bash
make reproduce
```

This runs `normalize.py` → `model.py` → `diagnostics.py` → `mondrian.py`, `mixed_effects.py`, `selectivity.py`, `pubbias.py`, `interval_grid.py` → `build_site.py`, about 10 minutes on a 64 GB Apple-silicon laptop. Without the optional ChemBERTa packages, `model.py` skips those two rungs and the ablation table will differ. Seeds are fixed; on the development machine every output was byte-identical across runs. Other platforms may differ in the last digits.

Useful individual targets: `make site` (rebuild the dashboard), `make overview` (rebuild the report and figures), `make lint`, `make format`.

### Use the assistant

Needs [LM Studio](https://lmstudio.ai) and a tool-calling model. The default is `qwen/qwen3.6-35b-a3b` (4-bit, about 20 GB on disk, so plan on roughly 24 GB of free memory for it; it was run on a 64 GB machine). Any tool-calling model works through `LLM_MODEL`.

```bash
lms server start                                         # LM Studio's CLI; ~/.lmstudio/bin/lms if not on PATH
lms load qwen/qwen3.6-35b-a3b --context-length 16384 -y
python serve.py                                          # dashboard + live Ask at http://127.0.0.1:8000
```

Or from the command line:

```bash
python agent.py "Is chitosan better against a gel or a solution?"
python eval_agent.py          # 15 behaviour checks -> results/agent_eval.{json,md}
```

Stop it with `lms unload --all && lms server stop`. `serve.py` binds to localhost only; do not expose it to a network without authentication and rate limits.

### Re-run data collection and extraction (spends money, changes the dataset)

The committed `out/` already holds the extraction results, so this is only needed to rebuild the corpus. The language-model steps are not deterministic: a re-run will produce a different dataset.

```bash
export ANTHROPIC_API_KEY=...        # never commit a key
export NCBI_EMAIL=you@example.org   # optional, identifies you to NCBI
export NCBI_API_KEY=...             # optional, faster NCBI rate limit
export JUDGE_MODEL=claude-opus-5-5  # the published run used Opus as the judge (the code default is Sonnet)
python fetch_corpus.py                       # marine 50 + comparison 70 (use --marine 5 --comparison 5 to smoke-test)
python expand_corpus.py search && python expand_corpus.py screen && python expand_corpus.py fetch --n 250
python extract.py                            # resumable; stops at BUDGET_USD
python normalize.py                          # -> dataset.csv
python rag.py build && python rag.py explain # optional: retrieved explanations
```

### Deploy

`build_site.py` writes everything the site needs into `docs/`.

* **GitHub Pages:** Settings → Pages → *Deploy from a branch* → `main` / `/docs`. A workflow (`.github/workflows/pages.yml`) is included.
* **Render:** New → Blueprint → pick the repo (`render.yaml` publishes `docs/` as a free static site).

Neither has been exercised yet. A hosted copy is static, so the Ask tab shows recorded answers there.

### Configuration

| Variable | Used by | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | `extract.py`, `expand_corpus.py screen`, `rag.py` | none (required for those steps only) |
| `EXTRACT_MODEL`, `JUDGE_MODEL` | `extract.py` | `claude-sonnet-5-5` for both |
| `BUDGET_USD` | spend cap for all API steps | `50` |
| `NCBI_EMAIL`, `NCBI_API_KEY` | `fetch_corpus.py`, `expand_corpus.py` | empty |
| `LLM_BASE_URL`, `LLM_MODEL` | `agent.py`, `serve.py` | `http://localhost:1234/v1`, `qwen/qwen3.6-35b-a3b` |

### Troubleshooting

* **`FileNotFoundError: dataset.csv`.** Every script changes to the project folder on start (`_root.py`), so this means the files are missing or incomplete; check that `dataset.csv` exists.
* **"local model server not reachable".** Start LM Studio's server (`lms server start`) and load the model; check `LLM_BASE_URL`.
* **Assistant answers are flagged "not fully verified".** The verifier found a number or paper ID with no source in a tool result. Open "Tools used" under the answer to see what the tools returned.
* **Tests hang on the first run.** The first `import anthropic` is slow; wait, and later runs are fast.
* **PubChem lookups.** `normalize.py` only calls PubChem for drug names not already in `drug_lookup.csv`.

---

## Repository layout

| Path | What |
|---|---|
| `docs/` | built dashboard (`index.html`), report (`overview.html`), figures (`img/`), data copies (`data/`) |
| `dataset.csv` | the checked evidence table |
| `out/`, `results/` | committed extraction output and every analysis result |
| `fetch_corpus.py`, `expand_corpus.py` | corpus collection and abstract screening |
| `extract.py`, `schema.py` | extraction, verbatim check, judge, spend ledger |
| `normalize.py`, `pm_values.py` | dataset construction, ± values |
| `model.py`, `mondrian.py`, `diagnostics.py` | modelling, intervals, diagnostics |
| `mixed_effects.py`, `selectivity.py`, `pubbias.py`, `interval_grid.py` | analyses |
| `rag.py` | retrieved, quote-checked explanations |
| `tools.py`, `agent.py`, `serve.py`, `eval_agent.py` | assistant |
| `build_site.py`, `site_template.html`, `build_overview.py` | dashboard and report builders |
| `tests/` | unit tests |
| `Makefile`, `pyproject.toml`, `requirements*.txt`, `.github/workflows/` | tooling |
| `_root.py` | makes scripts independent of the launch directory |

---

## Limitations

* Open-access papers only; marine carriers were oversampled and are still rare among usable results (about 4% of screened marine abstracts reported retention against a conventional vehicle).
* Values are as reported and cannot be independently verified; publication bias probably inflates RER.
* Extraction recall was not measured, and 20 spot-checked rows is a small sample for the error rate.
* Rows within a paper are correlated; most studies use healthy skin; units differ across papers (ratios cancel them within a row, but rows are not interchangeable).
* The point prediction is no better than the mean. The ± error label and replicate count are paper-level guesses.
* Out of scope: toxicity, human in vivo pharmacokinetics (only 33 of 314 rows use human cadaver skin), adherence, and marine sourcing or extraction standards.
* The assistant's verifier checks provenance, not reasoning, and its eval is a smoke test.

## Data and licensing note

Evidence rows contain short excerpts from articles on PubMed Central. Each article carries its own licence: follow the paper link on every row and cite the original work.
