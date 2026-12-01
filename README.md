# recalibench

**Measure and fix the confidence of probabilistic decision models, LLM APIs included, using a small labelled sample from your own domain and no retraining. Benchmarked live on TypeSafe's Jev.**

Teams act on a model's stated confidence: *auto-approve when it's at least 95% sure, send the rest to a person.* That rule is only safe if "95% sure" means right 95% of the time. recalibench measures how far a model's confidence is from reality on your task, fits a post-hoc calibrator on a few thousand labelled cases, and shows what that buys in automation and errors, with confidence intervals.

It is a plug-in framework. Datasets, tasks, models and calibrators are each one Python file plus one config file. The scoring, calibration, evaluation, HTML report and Streamlit app pick up whatever is plugged in.

![Decision policy in the Streamlit app: at a 0.95 threshold, calibration raises the auto-handled share from 81% to 94% at 99% accuracy](docs/images/app_decision_policy.png)

## Contents

- [Key learnings](#key-learnings)
- [Results](#results)
  - [Setup](#setup)
  - [Jev: a hosted decision API](#jev-a-hosted-decision-api)
  - [Laya: a local, open-weight model](#laya-a-local-open-weight-model)
  - [All models side by side](#all-models-side-by-side)
- [What's in the box](#whats-in-the-box)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Engineering](#engineering)
- [Project layout](#project-layout)
- [Data](#data)
- [About](#about)
- [License](#license)

## Key learnings

- **Vendor confidence is off, and the error changes with the task:** Jev was under-confident on two tasks and over-confident on the third.
- **A small labelled sample fixes it without retraining:** 1,800 cases per task cut Jev's calibration error to under 1 point on both yes/no tasks.
- **Fixed confidence means more automation:** at a "decide if ≥ 95% sure" rule, Jev went from 81% to 94% of amputation cases auto-handled, at 99% accuracy.
- **Calibrators don't transfer between tasks:** one reused from another task was 5× worse than the task's own.
- **Wording shifts calibration, and calibration removes the shift:** three phrasings of one question ranged from 0.034 to 0.048 ECE raw, and 0.006–0.008 calibrated.
- **A documented first-option bias didn't show up** on the event-type task across three option orders.
- **A free local model gets close on easy tasks:** calibrated Laya auto-handles 97% of amputation cases at 99.3% accuracy, for $0.
- **Calibration fixes confidence, not knowledge:** on the 7-way task Laya stays 14 points below Jev's accuracy after calibration.
- **Low calibration error ≠ a useful model:** on workers' comp neither Jev nor Laya beats a constant base-rate guess, so always report a skill score next to ECE.
- **It's cheap:** the full live Jev benchmark (15,000 requests) cost $0.55; Laya costs nothing.

## Results

### Setup

Three tasks built from public data, 3,000 labelled cases each, split 60/20/20 into fit, validation and test sets. Calibrators are fitted on the fit set and one of eight families is selected on the validation set; every number below comes from the 600 held-out test cases (597 for event type). Brackets are 95% paired-bootstrap intervals.

| Task | Question |
| --- | --- |
| OSHA amputation | Did this incident result in an amputation? (yes/no) |
| OSHA event type | Which of 7 event types was it? (choice) |
| Workers' comp large loss | Will this claim be in the costliest 10%? (yes/no) |

*ECE (expected calibration error) is the average gap between stated confidence and actual accuracy: 0.117 means the model's confidence was off by about 12 percentage points. Brier skill is how much better the probabilities are than always predicting the fit set's base rate: 0 means no better, 1 is perfect.*

### Jev: a hosted decision API

TypeSafe's **Jev** (`jev-1.14.0`, pinned), called over its System One API.

| Task | Raw ECE | Calibrated ECE | Raw model was | Brier skill, calibrated |
| --- | --- | --- | --- | --- |
| OSHA amputation | 0.034 [0.027, 0.042] | **0.004** [0.002, 0.013] | under-confident | 0.95 |
| OSHA event type | 0.067 [0.049, 0.091] | **0.025** [0.018, 0.049] | over-confident | 0.82 |
| Workers' comp large loss | 0.117 [0.095, 0.142] | **0.005** [0.007, 0.035] | under-confident | 0.017 [−0.002, 0.038], *no skill* |

- **More automation at the same accuracy.** On amputation, auto-handling every case the model is at least 95% sure of covers 81% of cases raw and 94% after calibration, at 99% accuracy. The model was right far more often than it claimed.
- **Fewer broken promises.** On event type, raw Jev claimed 95% more often than it earned. A per-class (Dirichlet) calibrator also lifted accuracy from 89.8% to 92.6%. With the threshold tuned on validation for a 95% accuracy target, coverage rises from 88% to 99%.
- **Honest confidence on a hard task, but no skill to sell.** Workers' comp is the hardest: the model rarely reaches 95% either way. Calibration cuts its confidence error from 12 points to under 1, but that mostly removes harm. Raw Jev was *worse* than always guessing the base rate (Brier skill −0.21). Calibrated, it is level with that guess, even though it still ranks cases somewhat (AUROC 0.64).
- **Calibration has to be fitted per task.** A calibrator fitted on amputation and reused on workers' comp gets an ECE of 0.025, five times worse than workers' comp's own calibrator (0.005).
- **Wording matters, and calibration removes it.** Three phrasings of the same amputation question gave raw ECEs of 0.034, 0.048 and 0.047. After calibration all three fall between 0.006 and 0.008.
- **A documented bias that didn't appear.** TypeSafe's docs say Jev leans toward the option listed first. Across three option orders, the first option's probability tracked its true frequency, so no first-option bias showed on this task.
- **Cheap to run.** The full live benchmark (15,000 API requests) cost **$0.55**, against a $5 hard budget cap. Requests averaged about 170 ms.

![Workers' comp, Jev: reliability diagram, confidence histogram and risk-coverage curve, raw against calibrated](docs/images/report_wc_large_loss_jev.png)

### Laya: a local, open-weight model

[Laya](https://huggingface.co/convaiinnovations/laya) (Convai Innovations, Apache-2.0) is an open-weight decision model whose `laya-serve` server speaks the same System One API as Jev, so the pipeline runs it unchanged. recalibench runs it on a local GPU (RTX 2080 Ti) with the package and checkpoint pinned (`laya-0.5.8-e0b4d18`). That needs no API key and costs **$0**. Same tasks, same splits, same test cases:

| Task | Raw ECE | Calibrated ECE | Accuracy, raw → calibrated | Auto-handled at ≥ 95%, raw → calibrated | Brier skill, calibrated |
| --- | --- | --- | --- | --- | --- |
| OSHA amputation | 0.050 [0.042, 0.068] | **0.009** [0.004, 0.018] | 95.2% → 98.3% | 40% → 97% (at 99.3% accuracy) | 0.93 |
| OSHA event type | 0.086 [0.065, 0.125] | **0.038** [0.032, 0.075] | 60.6% → 78.7% | 3% → 17% | 0.53 |
| Workers' comp large loss | 0.025 [0.020, 0.058] | **0.008** [0.005, 0.035] | 88.3% → 89.7% | 3% → 2% | −0.010 [−0.032, 0.007], *no skill* |

- **A calibrator fixes most of a weak local model's gap on the easy task.** On amputation, Laya out of the box would auto-handle 40% of cases at the 95% rule. After calibration it handles 97% at 99.3% accuracy, ahead of raw Jev's 81%.
- **On a harder task, calibration helps but can't replace a stronger model.** On event type, a Dirichlet calibrator lifts Laya's accuracy by 18 points, but it stays well behind Jev (92.6%).
- **Low ECE doesn't mean a useful model.** On workers' comp, Laya has no signal (AUROC 0.49). Its calibrated ECE is low because the calibrator learns to predict the base rate. A constant base-rate guess is perfectly calibrated and useless.
- **Fast enough to use.** Requests averaged about 150 ms on one consumer GPU, with 4 requests in flight.

![Amputation, Laya: calibration moves almost every case above 0.95 confidence, and the error rate stays under 2% at every coverage](docs/images/report_osha_amputation_laya.png)

![Workers' comp, Laya: confidence piles up near the base rate and the risk-coverage curve is flat, so calibration has nothing to rank with](docs/images/report_wc_large_loss_laya.png)

To run it: `make laya-serve` in one terminal (it starts a localhost-only server via `uvx`, so torch never enters this project's environment), then `make all MODE=live`. The adapter checks the server's checkpoint revision before its first call.

### All models side by side

Calibration lowered test ECE for every task and model, including the two local baselines trained on the labelled data. The report flags a pair as *no skill over base rate* when its calibrated Brier skill interval reaches 0. On workers' comp that flags Jev, Laya and the structured baseline; only the tf-idf baseline, trained on 1,800 labelled claims, clears it: +0.040 [0.004, 0.075].

![Report summary: test ECE before and after calibration for every task and model, with no-skill flags](docs/images/report_summary.png)

Full results with figures are in the self-contained [`reports/report.html`](reports/report.html); download it and open it in any browser.

## What's in the box

- **A reproducible benchmark pipeline**, `recal run` (or `make all`). It covers download, task building with leakage guards, scoring, calibration, evaluation, experiments and the report. Each stage is fingerprinted, so re-runs skip unchanged work.
- **Eight calibrators.** For yes/no tasks: identity, temperature, Platt, beta, isotonic and histogram binning. For multiple choice: temperature, vector scaling and Dirichlet. One is selected per task on validation with a one-standard-error rule that prefers simpler families.
- **Rigorous evaluation.** It reports binned and smooth ECE, Brier score, log loss, accuracy, AUROC and paired-bootstrap intervals, plus selective-prediction metrics: risk-coverage curves, AURC and auto-handle rates under two decision policies.
- **Experiments** on question wording, option order, cross-task transfer and cross-model comparison.
- **A production-minded API client.** It has async requests with bounded concurrency, retries with backoff, a response cache, request batching, pinned model versions, and a shared budget that estimates before spending and refuses to start above the cap.
- **An offline mode.** A simulator stands in for the hosted model, with a known, configurable miscalibration, so the whole pipeline runs and is tested for $0.
- **A single-file HTML report** and a **Streamlit app** with Overview, Reliability, Decision policy and Examples pages. The app has a live box that scores a typed case with the real API and applies the fitted calibrator.

![Overview page of the Streamlit app](docs/images/app_overview.png)

## Quick start

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/dagap/recalibench.git
cd recalibench
uv sync

make all       # the full pipeline in mock mode: offline, free; also builds reports/report_mock.html
make demo      # the Streamlit app at http://localhost:8501
make test      # 300+ tests, offline
make lint      # ruff, pyright (strict), deptry
```

`make all` downloads the two public datasets on first run. If osha.gov blocks the automated download, the command prints how to place the file by hand.

**Live mode** (needs a TypeSafe API key):

```bash
cp .env.example .env            # then add TYPESAFE_API_KEY
make estimate MODE=live         # dry run: cost estimate, nothing is spent
make smoke                      # 20 cases per task against the real API
make all MODE=live              # full run under the budget cap in conf/config.yaml
```

Laya needs no key, only its local server running: `make laya-serve` (in a second terminal). `make laya-check` shows the loaded checkpoint and its revision.

The committed `reports/report.html` and the `artifacts/**/metrics.json` files hold the live results shown above. A fresh clone can open the report and the app's Overview and Reliability pages without running anything. The per-case pages need a local pipeline run.

## How it works

```text
prepare     -> score              -> calibrate         -> evaluate           -> experiments -> report / app
datasets,      every task x model:   fit on fit,          test split only,      wording,       loop over
tasks,         cached, batched,      select on val        bootstrap CIs,        option order,  artifacts/
splits         budgeted                                   selective prediction  transfer
```

Every stage reads and writes through a small set of contracts: typed `Protocol`s for each plug-in type, a Hydra config group as each plug-in registry, and a `metrics.json` per task × model as the single source for the report and the app. A contract test plugs in a toy dataset, task, model and calibrator from outside `src/` and runs them end to end through the CLI, so adding a plug-in never needs pipeline changes.

[`docs/DESIGN.md`](docs/DESIGN.md) covers the architecture, leakage guards, cost model, calibrator selection, evaluation method and limitations in detail.

## Engineering

- **Typed and linted:** Python 3.13, pyright in strict mode, ruff and deptry. Untyped third-party APIs are confined to small adapter modules.
- **Tested:** more than 300 tests, run in parallel:
  - unit tests for metrics, calibrators, splits, label rules and API response parsing;
  - integration tests of the API client against mocked HTTP (rate limits, timeouts, retries, cache, budget);
  - the plug-in contract test;
  - Streamlit `AppTest` checks of every page.
  - Tests cannot open network connections.
- **Careful with data and money:**
  - Labels and leaky fields can never reach a model's input, which a test checks for every task.
  - Calibrators refuse to apply to scores they weren't fitted on.
  - Mock and live outputs can never mix.
  - Only aggregate results are committed: no raw scores, case text or credentials.
- **Measured, not assumed:** the API cost model and the batching gains (2.5× fewer billed tokens for batched yes/no questions) were measured on a small live sample before the full run.

## Project layout

```text
conf/            Hydra configs: one folder per plug-in type, plus experiments
src/recalibench/
  core/          types, protocols, registry, paths, splits
  datasets/      OSHA Severe Injury Reports, workers' comp (OpenML)
  tasks/         task builder, label rules, leakage-safe state
  models/        API base class, System One wire format, Jev and Laya adapters, local baselines, simulator, cache, budget
  calibrators/   binary and multiclass families, selection
  evaluate/      metrics, bootstrap, selective prediction
  pipeline/      the stages behind the `recal` CLI
  report/        HTML report (inline SVG figures)
  app/           data layer and live box for the Streamlit app
app/             Streamlit UI
tests/           unit, integration, app tests; toy plug-ins for the contract test
artifacts/       committed live metrics and experiment summaries
reports/         committed live report
```

**Stack:** Python 3.13, uv, Hydra, Typer, pandas/pyarrow, scikit-learn, SciPy, httpx, tenacity, diskcache, matplotlib, Streamlit and Altair, pytest, respx, pyright, ruff.

## Data

- **OSHA Severe Injury Reports**, 2015–2025, from [osha.gov](https://www.osha.gov/severe-injury-reports): a US government work in the public domain. Test fixtures are a 50-row anonymised sample.
- **Workers' compensation claims**, synthetic, from [OpenML 42876](https://www.openml.org/d/42876).

## About

Designed and built by **Pankaj Daga**, using AI pair-programming (Claude Code) for implementation. The problem framing, experiment design, engineering decisions and review are mine.

## License

[MIT](LICENSE)
