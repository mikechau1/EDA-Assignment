# Analysis plan and assumptions

Created 2026-12-01. Deliverables: two original executed Part 1 notebooks, a Part 2
agent notebook and runner, reproducible artifacts, README, and local recording scripts.

## Decisions and questions

1. Predict Airbnb advertised nightly price in USD for listings from previously unseen
   hosts. Which location, room, availability and review attributes explain variation?
2. Predict next-day Delhi mean temperature in degrees Celsius using only information
   observable through the preceding day. Does an ML model beat yesterday's temperature?
3. Can the specified AI Data Science Team EDA agent identify evidence-backed quality
   issues and generate reproducible summaries of both datasets?

## Sequence and effort estimate

1. Verify public Kaggle sources, record hashes and inspect original schemas (0.5 h).
2. EDA on original data; visualize distributions, groups, missingness and temporal
   structure before cleaning (1.5 h).
3. Deterministic validity rules, grouped/chronological splits, training-only imputation,
   clustering, anomaly experiments, feature processing and feature selection (2 h).
4. Reference models with appropriate cross-validation and actual AutoViML family
   searches, validation selection, then frozen holdout evaluation (2 h).
5. Agent integration, prompt/evidence capture and reproducibility checks (1 h,
   dependent on LLM access).
6. Review outputs, document limitations and prepare detailed recording scripts (1 h).

Estimated focused work: 8 h plus 15% contingency. This is an estimate, not execution
evidence or a completion claim. Execution status is recorded in output manifests.

## Data and scope

Airbnb: dgomonov/new-york-city-airbnb-open-data; mixed numeric, categorical, text,
identifier and date columns. Climate: sumanthvrao/daily-climate-time-series-data;
daily observations, 2013-2016 training file and published 2017 test file. Downloads
are verified by file schema and SHA-256. No class notebook is copied. Original
sources retain their own licenses and attribution. Check source terms before
redistributing raw data; the upload bundle omits raw CSVs and downloads them on demand.

Airbnb is a historical listing snapshot, not current market advice. Price is an
advertised price, not realized revenue. Neighborhood/review associations are not
causal effects. Missing reviews with zero review counts are structural absence.

Climate evaluation is rolling one-day-ahead prediction: yesterday's observed
weather becomes available each day, with model weights held fixed. It is not
a fixed-origin multi-month forecast. Missing targets are never imputed for scoring.
There is no artificial corruption of the original data to manufacture cleaning results.

## Risks and dependencies

- AutoViML has restrictive dependencies; use a separate pinned Python 3.12 environment.
- On this Windows Python 3.12 setup, the old XGBoost 1.6.2 wheel's platform metadata
  produces an unsupported-platform message from `pip check`. Its import, direct
  estimator smoke check and all six AutoViML family executions succeeded. This is a
  known packaging limitation of the recorded environment, not a claim that `pip check`
  passed for Part 1. The separate Part 2 environment passes its dependency check.
- AutoViML's internal validation is random, including on time series; use external
  chronological validation and test results, and disclose internal selection optimism.
- AutoViML may transform train and supplied evaluation features together; its metrics
  are exploratory. Strict sklearn reference pipelines provide an inductive comparison.
- Statistical anomaly flags do not establish invalid observations. Compare retaining
  and removing training flags, while preserving every valid holdout observation.
- An LLM provider key or running local Ollama server is needed for genuine agent EDA.
  Missing credentials must produce a clear pending status, never a simulated success.
- The student selected `https://github.com/mikechau1/EDA-Assignment` for publication.
  Video recording/upload remains with the student; no YouTube URL exists yet. Recording scripts
  remain outside the submission bundle and are excluded by .gitignore.
