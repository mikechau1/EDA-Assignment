# CMPE255 — EDA, data preparation, AutoViML and agentic analysis

Two original Kaggle case studies follow CRISP-DM from business questions through
evaluation. Part 1 covers manual EDA, visualization, cleaning, imputation, clustering,
anomaly-removal sensitivity, feature processing/selection, and real AutoViML searches.
Part 2 uses the requested **AI Data Science Team `EDAToolsAgent`**.

Repository: [mikechau1/EDA-Assignment](https://github.com/mikechau1/EDA-Assignment).

## Start here

- [Part 1A: NYC Airbnb tabular notebook](Part%201/01_airbnb_tabular.ipynb).
- [Part 1B: Delhi climate time-series notebook](Part%201/02_climate_timeseries.ipynb).
- [Part 2: agentic EDA notebook](Part%202/03_agentic_eda.ipynb).
- [Analysis plan and assumptions](docs/analysis_plan.md).
- [Observed Part 1 findings and limitations](docs/observed_findings.md).
- [Detailed user journeys and rubric evidence](docs/user_journeys.md).
- [Notebook execution evidence](docs/execution_status.json).
- [Cross-artifact verification evidence](docs/verification.json).

Execution status and provider-dependent completion are different: a notebook can run
its readiness checks successfully without completing genuine Part 2 agent EDA.
Inspect [agent run status](Part%202/artifacts/run_status.json). Both dataset runs must
say `completed` before claiming Part 2 is complete. AutoViML family status is recorded
separately under each Part 1 dataset's `autoviml/status.json`.

## YouTube walkthroughs

- **Part 1 — code walkthrough and both user journeys:** 
- **Part 2 — agent setup, code walkthrough and evidence-review journey:** 

## Dataset sources

**NYC Airbnb 2019:** [Kaggle source](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data),
file `AB_NYC_2019.csv`. Predict advertised nightly price in USD for unseen hosts.
The data mixes categorical locations/room types, text, dates, numeric counts and IDs.

**Daily Delhi climate:** [Kaggle source](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data),
files `DailyDelhiClimateTrain.csv` and `DailyDelhiClimateTest.csv`. Predict daily mean
temperature in °C one day ahead using prior observations and calendar seasonality.

Raw data is downloaded from the original public Kaggle archives. File hashes and
sources are recorded in [data/manifest.json](data/manifest.json). The upload bundle
omits raw files; run the download command below. Respect the original dataset terms.
These historical analyses are educational, not present-day price or weather advice.

## Run Part 1 locally

Tested interpreter: **Python 3.12**. Use the pinned isolated environment because
AutoViML's dependencies differ from newer general-purpose environments. Commands
below are PowerShell, run from the repository root. On macOS/Linux replace
`.venv/Scripts/python.exe` with `.venv/bin/python` and use `python3` to create the venv.

```powershell
py -3.12 -m venv .venv
& '.venv/Scripts/python.exe' -m pip install -r requirements.txt
& '.venv/Scripts/python.exe' scripts/download_data.py
& '.venv/Scripts/python.exe' scripts/execute_notebooks.py 'Part 1/01_airbnb_tabular.ipynb' 'Part 1/02_climate_timeseries.ipynb'
```

Or open JupyterLab and run each notebook interactively:

```powershell
& '.venv/Scripts/python.exe' -m jupyterlab
```

For Colab, clone `https://github.com/mikechau1/EDA-Assignment.git`, change directory
to its root, install the pinned requirements in a compatible Python 3.12 runtime,
download data, and run the notebooks. A notebook uploaded alone also needs `src/`
and the data files. The locally executed `.ipynb` artifacts are the primary delivery;
Colab compatibility is not claimed for untested newer runtimes. Rebuilding with
`scripts/build_notebooks.py` overwrites notebook outputs, so rerun execution afterward.

## Run Part 2 with the required agent framework

Framework: [AI Data Science Team](https://github.com/business-science/ai-data-science-team).
Its source is pinned to the inspected upstream commit in
[agent requirements](Part%202/requirements-agent.txt). Use a **separate environment**.

```powershell
py -3.12 -m venv .venv-agent
& '.venv-agent/Scripts/python.exe' -m pip install -r 'Part 2/requirements-agent.txt'
if (-not (Test-Path -LiteralPath '.env.local')) {
    Copy-Item -LiteralPath '.env.example' -Destination '.env.local'
}
```

Edit `.env.local` privately to set `OPENAI_API_KEY` and, if needed, `EDA_MODEL` to a
tool-capable model available in your account. The runner reads literal `KEY=value`
lines; it never executes configuration. Environment variables take precedence.
The file is excluded from Git and the bundle. Do not commit credentials or show them
in the recording. An API-enabled account and sufficient provider credits are needed.

`python scripts/check_agent_setup.py` in the agent environment checks the official
tool dependencies without making an LLM call. It is explicitly **not** a completed
agent analysis. [Setup validation evidence](docs/agent_setup_validation.json) records
that distinction. Exact Windows dependency snapshots are also provided in
`docs/requirements-part1-windows-lock.txt` and
`Part 2/requirements-agent-windows-lock.txt`; use the shorter requirement files for
the main installation instructions.

```powershell
& '.venv-agent/Scripts/python.exe' scripts/run_agents.py
& '.venv-agent/Scripts/python.exe' scripts/execute_notebooks.py 'Part 2/03_agentic_eda.ipynb'
```

The CLI returns exit code 2 if either genuine agent run is not complete. The notebook
can show readiness without a provider, but it explicitly labels this as pending.
To use a local tool-capable Ollama model instead, set `EDA_PROVIDER=ollama`,
`EDA_MODEL=your-local-model`, and optionally `OLLAMA_BASE_URL`. Start/pull that model
first. No provider fallback produces fake agent responses.

Part 2 processes a seeded 3,000-listing Airbnb sample with direct names/IDs removed,
and the full original historical climate file. Sample keys, prompts, provider/model,
source hashes, actual tool calls, messages, artifacts and final agent prose are saved
under `Part 2/artifacts/`. Independent checks compare claims with source data.

## Method choices that matter

- Full raw EDA precedes cleaning. Statistics and figures are retained as artifacts.
- Airbnb uses host-separated train/validation/test partitions; identity columns are
  excluded. A reproducible 5,000-row training budget is shared by model families.
- Climate uses shifted lags/rolling windows, historical expanding-window validation,
  a final chronological validation interval and the published 2017 test period.
  Any overlapping boundary date is assigned solely to the test set.
- Imputation, scaling, categorical encoding and reference-model feature selection are
  learned within training folds. Missing targets are never imputed for evaluation.
- KMeans compares k=2..6 using silhouette. Isolation Forest uses a documented 2%
  flagging rate, with retain/remove experiments limited to training rows.
- Actual AutoViML linear, random forest and XGBoost searches save family-level evidence.
  Reference models are independently identifiable sklearn pipelines, not substitutes
  mislabeled as AutoViML.
- AutoViML uses random internal splits and may jointly transform train/evaluation
  features. Its results are exploratory; external holdout scores and stricter reference
  pipelines are provided. Validation, not test errors, selects the reference winner.
- Climate is **rolling one-day-ahead with fixed model weights**: yesterday's actual
  measurements become available for today's prediction. It is not a multi-month
  forecast made without future observation updates.

## Artifact layout and upload

```text
Part 1/
  01_airbnb_tabular.ipynb
  02_climate_timeseries.ipynb
  artifacts/{airbnb,climate}/   # plots, audits, splits, metrics, model evidence
Part 2/
  03_agentic_eda.ipynb
  requirements-agent.txt
  artifacts/                  # real agent evidence or honest pending status
src/                          # documented reusable helpers
scripts/                      # download, execution, verification, bundle creation
docs/                         # plan, journeys, execution/verification evidence
data/manifest.json            # source identities and hashes
README.md
requirements.txt
```

Run `python scripts/verify_delivery.py` after execution. It validates notebook outputs,
split isolation, prediction counts, causal lags, recorded model statuses and secret/
script exclusions. It reports Part 2 as pending when a provider run is missing.
Run `python scripts/package_submission.py` to create a local `submission_bundle.zip`.
The repository is [mikechau1/EDA-Assignment](https://github.com/mikechau1/EDA-Assignment).
The ZIP excludes
virtual environments, raw data, secrets, temporary source references, recordings and
local-only recording scripts. Add the real YouTube links above after recording and
uploading the walkthrough videos separately.

## References and authorship

- [AutoViML source and API](https://github.com/AutoViML/Auto_ViML).
- [AI Data Science Team source and agents](https://github.com/business-science/ai-data-science-team).
- Dataset source links above; their authors retain credit and original data terms.

This implementation was prepared with a coding assistant. The notebooks explain the
original decisions, show executed computations and retain evidence. The student
should understand and explain the code, verify agent claims and record their own
walkthrough. No class notebook or tutorial is copied as the analysis.
