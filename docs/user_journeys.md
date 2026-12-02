# Detailed user journeys and assignment evidence

## Journey A: a reviewer reproduces the Airbnb study

1. Start at README, follow the Kaggle source and inspect the source hash in
   `data/manifest.json`. Run the download script if the raw file is absent.
2. Open `Part 1/01_airbnb_tabular.ipynb` and read the prediction question: advertised
   price for listings from new hosts, measured in USD/night.
3. Inspect raw dtypes, uniqueness, missingness and duplicates. Compare mean and median
   prices, room types and boroughs. Review the map and correlations without asserting
   that correlation establishes a cause.
4. Read each line of the cleaning audit. Trace a zero-review listing through structural
   review-rate filling and a positive-review listing through training-fitted imputation.
   Confirm nonpositive target prices are excluded rather than imputed.
5. Inspect the grouped split and assertions. Verify no host appears across partitions.
   Explain why names/IDs are excluded and why the training sample is capped at 5,000.
6. Follow a sample row through numeric median/indicator/scaling and categorical
   mode/one-hot encoding. Confirm the preprocessing and feature selector are inside
   the cross-validation pipeline. Inspect selected feature names in the saved CSV.
7. Review k=2..6 silhouette scores and cluster profiles. Treat clusters as patterns in
   selected attributes, not discovered objective property classes.
8. Inspect the training anomaly flags and retain/remove MAE comparison. Explain that
   2% contamination controls a flagging rate and does not establish 2% data corruption.
9. Compare the dummy baseline, log-target Ridge, random forest and histogram boosting
   on grouped CV and validation. Open AutoViML logs, selected features, estimator
   descriptions and status records for the three actual automated family searches.
10. Read the validation-selected reference name before inspecting test metrics. Review
    residuals and room-type errors with all valid test prices retained. Explain the
    effect of the price tail and distinguish advertised rates from realized revenue.

## Journey B: a reviewer reproduces daily climate forecasting

1. Open `Part 1/02_climate_timeseries.ipynb` and read the one-day-ahead protocol.
2. Inspect original training dates, weather plots, distributions, monthly seasonality,
   autocorrelation and suspicious pressures before any correction.
3. Read the date-integrity/validity audit. Explain why implausible pressures become
   missing predictors, why rows retain daily positions, and why targets are not imputed.
4. Inspect the publisher's shared boundary date. Confirm it belongs only to the
   future holdout. Review chronological train, validation and test date ranges.
5. Trace temperature at date t−1 into `temp_lag_1` at t. Show that `shift(1)` precedes
   each rolling mean/std. Current-day weather is absent from predictors.
6. Read how median imputation, indicators, scaling and feature screening fit only on
   training folds. Inspect expanding-window `TimeSeriesSplit` with a one-day gap.
7. Review regime profiles and anomaly sensitivity. Statistical anomaly removal changes
   a training experiment, not the published future evaluation population.
8. Compare persistence, weekly naive, reference ML and actual AutoViML families. Explain
   that AutoViML's internal random CV cannot be used as time-aware validation evidence.
9. Review the future forecast plot, MAE/RMSE/R² and skill against persistence. Clarify
   that actual prior-day measurements update during testing while model weights stay
   fixed. A baseline win should be reported honestly.

## Journey C: a student runs genuine agentic EDA

1. Create the separate `.venv-agent` environment and install the pinned framework.
2. Configure `.env.local` privately or use the notebook password prompt. Hide provider
   account/secret screens during recording. Download the same original Kaggle files.
3. Open `Part 2/03_agentic_eda.ipynb` and inspect readiness. `pending_provider` or
   `pending_dependencies` is a setup state, not a completed agent analysis.
4. Read the exact dataset-specific prompts in `src/agentic.py`. Explain the limits of
   the 3,000-row Airbnb sample and omission of direct names/IDs. Use historical climate
   only, preserving the future holdout.
5. Show the code constructing `EDAToolsAgent`, invoking it with data and instructions,
   and collecting actual tool calls/messages/artifacts/report.
6. Run the agent and wait for real tool completion. Inspect prompt, provenance, calls,
   messages, artifacts and prose side by side. If a tool fails, fix/retry and keep the
   failure visible until resolved. Do not narrate a pending run as successful.
7. Compare all numerical claims with independent source checks. Distinguish a sample
   count from a full-data count and an observed pressure extreme from a hypothesized
   unit-conversion error. Correct unsupported claims before submission.
8. Rerun the notebook in the agent environment; confirm both datasets say `completed`
   and preserve those executed outputs and artifacts for GitHub.

## Rubric evidence by requirement

- **Mixed tabular types:** Airbnb schema profile and original column examples.
- **Time series:** daily climate coverage, seasonality, autocorrelation and causal lags.
- **EDA before preprocessing:** early raw-data cells and `raw_*.png`/CSV files.
- **Cleaning and imputation:** cleaning audit, structural missingness logic, fitted pipelines.
- **Clustering:** `clustering_search.csv`, `cluster_profiles.csv`, cluster/regime figures.
- **Anomaly elimination:** `training_anomalies.csv`, `anomaly_sensitivity.csv`; only
  training flags are removed in the documented experiment.
- **Feature processing/selection:** encoded/lagged features and selected-feature CSVs.
- **AutoML using AutoViML:** three actual family calls and `autoviml/status.json`,
  selected feature JSON, estimator JSON, logs and predictions for each dataset.
- **Agentic EDA using the specified tool:** Part 2 genuine agent invocation and captured
  evidence. Pending status is explicitly incomplete until a provider run succeeds.
- **Executed artifacts:** notebooks with outputs, execution status, validation metrics,
  holdout predictions, source hashes and reproducibility checks.
- **Videos and GitHub:** student records/uploads separately; replace README pending
  entries with actual YouTube links and share the repository URL after manual upload.
