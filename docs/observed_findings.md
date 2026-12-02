# Observed findings from the executed Part 1 studies

These values come from the saved run, not expected outcomes or invented examples.
Metric CSVs and summary JSONs in `Part 1/artifacts/` are the primary evidence.

## Airbnb: advertised-price estimation for new hosts

The original Kaggle file contains 48,895 listings. Excluding 11 nonpositive target
prices leaves 48,884 target-valid rows. The model study uses a seeded 5,000-listing
training sample, 10,064 validation listings and 9,587 test listings. Grouping keeps
hosts from crossing these partitions. Many unused development rows remain outside
the 5,000-row training budget; they are not silently included in a model fit.

The validation-selected reference is histogram boosting with a log-transformed target.
Its untouched-host test MAE is **$60.74/night**, RMSE **$227.18/night**, and R² **0.0969**.
The difference between MAE and RMSE reflects large errors in the long price tail.
This model has limited explanatory power on the full untrimmed valid-price population.
It should not be presented as an accurate operational pricing service.

The k=3 numeric clustering solution separates a more heavily reviewed group
(median 117.5 reviews, 438 listings), a larger low-availability group (median zero
available days, 3,181 listings), and a high-availability group (median 311 available
days, 1,381 listings). Median coordinates are similar across groups: this particular
solution is better described by reviews and availability than by borough boundaries.
These are training-sample descriptions, not population categories or causal segments.

Isolation Forest flags 100 of 5,000 training listings because contamination is fixed
at 2%. Removing those flags changes Ridge validation MAE from **$63.816** to **$63.688**.
That small difference does not establish that flagged listings are erroneous. Main
family comparisons retain the shared training cohort and all valid holdout rows.

All three actual AutoViML families completed. Their validation MAEs are approximately
$64.28 (linear), $62.27 (random forest), and $63.49 (XGBoost), after log predictions
are inverted to USD. These exploratory searches do not outperform the selected strict
reference's validation MAE of about $61.65. AutoViML's own internal preprocessing and
splitting limitations remain relevant when interpreting these comparisons.

## Climate: rolling one-day-ahead temperature

The publisher's historical file contains 1,462 rows; the future file contains 114.
One overlapping boundary date is assigned to the future file only. The study screens
seven historical and one future pressure values outside 850–1,100 hPa, setting those
predictors to missing. No temperatures fail the broad target-validity screen. After
28-day warm-up and reserving 120 historical validation days, training has 1,313 rows.

The validation-selected reference is random forest. On the 114-day future period,
its MAE is **1.3100°C**, RMSE **1.6722°C**, and R² **0.9303**. Persistence has MAE
**1.3136°C**: the observed relative MAE improvement is only about **0.27%**. This
small descriptive advantage is not supported by an uncertainty/significance analysis
and should not be described as a robust gain. Strong temporal persistence explains
why a simple baseline is competitive.

The k=3 cluster profile includes two large groups with different average lagged
temperatures and pressures, plus a **four-row cluster with missing pressure**. The
imputer's missingness indicator contributes to this small cluster. It is a data-quality
state rather than credible evidence for a third meteorological regime. This illustrates
why cluster profiles must be inspected instead of merely reporting a silhouette score.

Removing 27 statistical training flags changes Ridge validation MAE from **0.96843°C**
to **0.96905°C**, a slight deterioration. Statistical elimination therefore does not
automatically improve this task. Keep the daily grid and valid future cases intact.

All three actual AutoViML families completed. Validation MAEs are approximately
0.9557°C (linear), 0.9923°C (forest), and 1.1009°C (XGBoost), compared with 0.9121°C
for the selected reference and 0.9378°C for persistence on the same validation days.
These external chronological scores are more relevant than AutoViML's random internal
validation for this forecasting question.

The protocol uses observed weather through the previous day for each prediction;
model weights remain fixed throughout the future test. It does not demonstrate a
fixed-origin multi-month forecast. Results come from a single historical city series.

## Part 2 and publication status

The genuine framework agent's current state is recorded in
`Part 2/artifacts/run_status.json`. Read that file before claiming completion; a
readiness-only notebook execution is not agent analysis. The repository is
[mikechau1/EDA-Assignment](https://github.com/mikechau1/EDA-Assignment).
The student will record/upload videos, then replace the YouTube entries
in README with actual watch links. Recording scripts remain local and excluded.
