"""Author original, fully explained notebooks. Run from the repository root."""
from pathlib import Path
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def md(text):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


SETUP = '''
from pathlib import Path
import sys, os, json, warnings
ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
assert (ROOT / "src").exists(), "Start Jupyter from the assignment root"
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, Markdown
from src.common import *
np.random.seed(SEED)
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 25)
OUT = ROOT / "OUTPUT_PATH"
OUT.mkdir(parents=True, exist_ok=True)
save_json(provenance(), OUT / "environment.json")
print("Random seed:", SEED)
'''


def airbnb():
    return [
    md('''# Part 1A — NYC Airbnb: from raw listings to price estimation

    **CRISP-DM question:** How well can listing attributes estimate advertised nightly
    price for a previously unseen host, and which segments differ? Prices are USD per
    night in the 2019 snapshot. This is a historical educational study.

    **User journey:** Open this notebook → inspect raw quality and charts → inspect each
    cleaning decision → review host-separated splits → examine clustering and anomaly
    sensitivity → compare reference and AutoViML models → inspect untouched test errors.

    Source: [Kaggle NYC Airbnb](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data).
    Mixed types include identifiers, free text, dates, categories, counts and continuous
    quantities. Manual plots are primary evidence; the automated profile supplements them.
    Run `python scripts/download_data.py` and install `requirements.txt` first.
    ''') ,
    code(SETUP.replace("OUTPUT_PATH", "Part 1/artifacts/airbnb")),
    md('''## 1. Data understanding — original data before cleaning
    Preserve the original frame. A zero review count and missing last-review date can
    represent a new listing rather than an error. IDs are keys, not quantities. The
    quality report records types, missingness, uniqueness and exact duplicates.
    ''') ,
    code('''
    RAW_PATH = ROOT / "data/raw/airbnb/AB_NYC_2019.csv"
    raw = pd.read_csv(RAW_PATH)
    required = {"id", "host_id", "price", "room_type", "neighbourhood_group", "last_review"}
    assert required <= set(raw.columns)
    print("Original shape:", raw.shape, "SHA256:", file_hash(RAW_PATH))
    display(raw.head())
    display(profile(raw, OUT))
    display(raw.describe(include="all").T)
    missing_plot(raw, OUT)
    '''),
    code('''
    numeric = ["price", "minimum_nights", "number_of_reviews", "reviews_per_month",
               "calculated_host_listings_count", "availability_365"]
    raw[numeric].hist(bins=45, figsize=(13, 8), color="#176b87")
    plt.suptitle("Original Airbnb numeric distributions (original units)")
    finish_plot("raw_numeric_distributions", OUT)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col in zip(axes, ["neighbourhood_group", "room_type"]):
        raw[col].value_counts().plot.bar(ax=ax, color="#176b87")
        ax.set_title(f"Original listings by {col}")
        ax.set_ylabel("Listings (count)")
        ax.set_xlabel(col)
    finish_plot("raw_categories", OUT)
    correlation_plot(raw.drop(columns=["id", "host_id"]), OUT)
    '''),
    code('''
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=raw.loc[raw.price.gt(0)], x="room_type", y="price", ax=axes[0], showfliers=False)
    axes[0].set_yscale("log")
    axes[0].set_title("Advertised nightly price by room type; outlier markers hidden")
    axes[0].set_ylabel("Price (USD/night, log axis)")
    dots = axes[1].scatter(raw.longitude, raw.latitude,
                           c=np.log1p(raw.price), s=2, alpha=.35, cmap="viridis")
    axes[1].set(xlabel="Longitude (degrees)", ylabel="Latitude (degrees)", title="Listing geography and advertised price")
    fig.colorbar(dots, ax=axes[1], label="log(1 + price in USD)")
    finish_plot("raw_price_geography", OUT)
    display(raw.groupby(["neighbourhood_group", "room_type"], observed=True).price.agg(["size", "median", "mean"]))
    review_check = pd.crosstab(raw.number_of_reviews.eq(0), raw.reviews_per_month.isna())
    display(review_check)
    print("Zero/nonpositive prices:", raw.price.le(0).sum())
    print("Price skew:", round(raw.price.skew(), 3), "; price maximum:", raw.price.max())
    '''),
    md('''### Manual interpretation and decisions
    Read the counts above before running the cleaning cells. The long right tail means
    means and medians answer different questions; large positive prices are not removed
    simply for being expensive. Room type and geography are plausible predictors but
    these charts establish association only. Review missingness must be checked against
    review count. Raw full-data EDA is descriptive, as requested by the rubric; it means
    this is not a blinded confirmatory experiment. Feature and tuning decisions below
    use training and validation data, with the test labels reserved for final scoring.
    '''),
    md('''## 2. Deterministic cleaning and feature construction
    Remove duplicate listing keys and invalid/nonpositive targets. Treat implausible
    coordinates, negative counts, and out-of-range availability as unknown predictors.
    Do not fabricate targets. Strip whitespace and normalize empty text. Use a fixed
    2019-07-09 reference date for review recency. Missing dates remain unknown; a separate
    flag identifies listings with no reviews. Review-rate zero filling is restricted to
    zero-review listings; all other numeric missingness is imputed inside model pipelines.
    Name length retains a small text-derived feature while dropping names and identity.
    '''),
    code('''
    df = raw.drop_duplicates().drop_duplicates("id").copy()
    audit = [{"rule": "exact/key duplicates", "affected": len(raw) - len(df)}]
    bad_target = df.price.isna() | df.price.le(0)
    audit.append({"rule": "invalid or nonpositive price excluded", "affected": int(bad_target.sum())})
    df = df.loc[~bad_target].copy()
    for col, low, high in [("latitude", 40.47, 40.93), ("longitude", -74.28, -73.67),
                            ("availability_365", 0, 365), ("minimum_nights", 1, np.inf),
                            ("number_of_reviews", 0, np.inf), ("reviews_per_month", 0, np.inf),
                            ("calculated_host_listings_count", 1, np.inf)]:
        invalid = df[col].notna() & ~df[col].between(low, high)
        audit.append({"rule": f"invalid {col} set missing", "affected": int(invalid.sum())})
        df.loc[invalid, col] = np.nan
    for col in df.select_dtypes("object"):
        df[col] = df[col].str.strip().replace("", np.nan)
    review_date = pd.to_datetime(df.last_review, errors="coerce")
    df["days_since_review"] = (pd.Timestamp("2019-07-09") - review_date).dt.days
    df.loc[df.days_since_review.lt(0), "days_since_review"] = np.nan
    df["no_reviews"] = df.number_of_reviews.eq(0).astype(int)
    structural = df.no_reviews.eq(1) & df.reviews_per_month.isna()
    df.loc[structural, "reviews_per_month"] = 0.0
    audit.append({"rule": "structural zero review rate", "affected": int(structural.sum())})
    df["name_length"] = df.name.str.len()
    df = df.set_index("id", drop=False)
    cleaning_audit = pd.DataFrame(audit)
    cleaning_audit.to_csv(OUT / "cleaning_audit.csv", index=False)
    display(cleaning_audit)
    print("Clean target rows:", len(df), "; remaining predictor missing values:", df.isna().sum().sum())
    '''),
    md('''## 3. Split by host before learned preparation
    The business question concerns new hosts. Grouped 60/20/20 approximate row splits
    prevent the same host appearing on both sides. Identifiers, host names and listing
    names are excluded from predictors. We budget the AutoML training study to a
    deterministic sample of at most 5,000 training listings; all validation/test rows
    remain. Both reference and AutoViML candidates train on this same sample.
    '''),
    code('''
    from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
    split = GroupShuffleSplit(n_splits=1, test_size=.20, random_state=SEED)
    development_idx, test_idx = next(split.split(df, groups=df.host_id))
    development, test = df.iloc[development_idx].copy(), df.iloc[test_idx].copy()
    train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=SEED).split(development, groups=development.host_id))
    train_full, val = development.iloc[train_idx].copy(), development.iloc[val_idx].copy()
    train = train_full.sample(min(5000, len(train_full)), random_state=SEED)
    assert not (set(train_full.host_id) & set(val.host_id))
    assert not (set(development.host_id) & set(test.host_id))
    features = ["neighbourhood_group", "neighbourhood", "room_type", "latitude", "longitude",
                "minimum_nights", "number_of_reviews", "reviews_per_month",
                "calculated_host_listings_count", "availability_365", "days_since_review",
                "no_reviews", "name_length"]
    X_train, y_train = train[features], train.price
    X_val, y_val = val[features], val.price
    X_test = test[features]
    split_manifest = pd.concat([pd.DataFrame({"id": part.id, "host_id": part.host_id, "split": name})
                               for name, part in [("train", train), ("validation", val), ("test", test)]])
    split_manifest.to_csv(OUT / "split_manifest.csv", index=False)
    display(split_manifest.groupby("split").size().rename("listings"))
    '''),
    md('''## 4. Training-only preprocessing and feature selection
    Numeric medians, missingness indicators, scaling, categorical modes, and one-hot
    encoding are fitted only on the current training fold. Unknown categories are
    accepted. An F-test selector keeps at most 35 encoded features, also within each
    fold; this is predictive screening, not statistical significance after selection.
    A log-target transform reduces the influence of extreme training prices, with
    predictions inverted to USD before all metrics. MAE is the primary selection metric.
    '''),
    code('''
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.feature_selection import SelectKBest, f_regression
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, IsolationForest
    from sklearn.dummy import DummyRegressor
    from sklearn.base import clone
    numeric_cols = X_train.select_dtypes("number").columns.tolist()
    categorical_cols = [c for c in features if c not in numeric_cols]
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), numeric_cols),
        ("category", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                              ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical_cols),
    ], verbose_feature_names_out=False)
    def price_model(estimator):
        return TransformedTargetRegressor(regressor=Pipeline([
            ("prepare", clone(prep)), ("select", SelectKBest(f_regression, k=35)),
            ("estimate", estimator)]), func=np.log1p, inverse_func=np.expm1)
    '''),
    md('''## 5. Clustering and anomaly detection
    Cluster training listings on numeric property/review attributes, excluding price.
    Training medians and standardization make scales comparable. Choose k=2..6 by
    sampled silhouette; profile the clusters rather than asserting a causal taxonomy.
    Isolation Forest flags 2% by design: a sensitivity setting, not an estimated true
    error rate. Compare keeping all data with removing only flagged training rows.
    Neither validation nor test observations are removed by this detector.
    '''),
    code('''
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    cluster_cols = ["latitude", "longitude", "minimum_nights", "number_of_reviews", "availability_365"]
    cluster_prep = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    Z = cluster_prep.fit_transform(X_train[cluster_cols])
    cluster_rows, cluster_models = [], {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        cluster_models[k] = km
        cluster_rows.append({"k": k, "silhouette": silhouette_score(Z, km.labels_, sample_size=min(1500, len(Z)), random_state=SEED)})
    cluster_search = pd.DataFrame(cluster_rows)
    best_k = int(cluster_search.loc[cluster_search.silhouette.idxmax(), "k"])
    labels = cluster_models[best_k].labels_
    cluster_profile = train.assign(cluster=labels).groupby("cluster")[cluster_cols + ["price"]].median()
    cluster_profile["count"] = pd.Series(labels).value_counts()
    display(cluster_search); display(cluster_profile)
    cluster_search.to_csv(OUT / "clustering_search.csv", index=False)
    cluster_profile.to_csv(OUT / "cluster_profiles.csv")
    plt.figure(figsize=(8, 5))
    dots = plt.scatter(train.longitude, train.latitude, c=labels, cmap="tab10", s=8, alpha=.5)
    plt.xlabel("Longitude (degrees)"); plt.ylabel("Latitude (degrees)")
    plt.title(f"Training listing clusters (k={best_k}; numeric attributes)")
    plt.colorbar(dots, label="Cluster ID (arbitrary label)")
    finish_plot("training_clusters", OUT)
    detector = IsolationForest(contamination=.02, n_estimators=150, random_state=SEED)
    keep = detector.fit_predict(Z) == 1
    pd.DataFrame({"id": train.id, "anomaly_flag": ~keep}).to_csv(OUT / "training_anomalies.csv", index=False)
    sensitivity_models, sensitivity_rows = {}, []
    for policy, mask in {"retain": np.ones(len(train), dtype=bool), "remove_training_flags": keep}.items():
        fitted = price_model(Ridge(alpha=10)).fit(X_train.loc[mask], y_train.loc[mask])
        sensitivity_models[policy] = fitted
        sensitivity_rows.append({"policy": policy, "training_rows": int(mask.sum()), **scores(y_val, fitted.predict(X_val))})
    sensitivity = pd.DataFrame(sensitivity_rows)
    display(sensitivity)
    sensitivity.to_csv(OUT / "anomaly_sensitivity.csv", index=False)
    '''),
    md('''## 6. Reference models and grouped cross-validation
    The training-only GroupKFold score measures generalization to new hosts. Validation
    ranks model families. The anomaly-removal sensitivity is a separate experiment;
    all main model comparisons retain the same 5,000-row training cohort for fairness.
    The validation winner is selected before computing final test metrics.
    '''),
    code('''
    candidates = {
        "median_baseline": DummyRegressor(strategy="median"),
        "ridge_log_target": price_model(Ridge(alpha=10)),
        "random_forest_log_target": price_model(RandomForestRegressor(n_estimators=160, min_samples_leaf=5, max_features=.8, n_jobs=2, random_state=SEED)),
        "hist_boost_log_target": price_model(HistGradientBoostingRegressor(max_iter=160, max_leaf_nodes=15, l2_regularization=5, random_state=SEED)),
    }
    ref_rows, fitted_models = [], {}
    cv = GroupKFold(n_splits=3)
    for name, model in candidates.items():
        cv_mae = -cross_val_score(model, X_train, y_train, groups=train.host_id, cv=cv,
                                  scoring="neg_mean_absolute_error", n_jobs=1)
        model.fit(X_train, y_train)
        fitted_models[name] = model
        ref_rows.append({"model": name, "CV_MAE_mean": cv_mae.mean(), "CV_MAE_std": cv_mae.std(),
                         **scores(y_val, model.predict(X_val))})
    reference = pd.DataFrame(ref_rows).sort_values("MAE")
    display(reference)
    reference.to_csv(OUT / "reference_validation_metrics.csv", index=False)
    fitted = fitted_models["ridge_log_target"].regressor_
    encoded_names = fitted.named_steps["prepare"].get_feature_names_out()
    selected = encoded_names[fitted.named_steps["select"].get_support()]
    pd.Series(selected, name="selected_feature").to_csv(OUT / "reference_selected_features.csv", index=False)
    print("Ridge selected features:", selected.tolist())
    '''),
    md('''## 7. Actual AutoViML — linear, random forest and XGBoost
    This calls the required `autoviml` package, rather than relabeling sklearn models
    as AutoML. Random search and AutoViML feature reduction run for each family. Raw
    logs, selected features, estimator descriptions and predictions are saved.

    **Library limitations:** AutoViML uses its own random internal split and can
    preprocess supplied train/evaluation features jointly. Validation/test targets
    are withheld, but feature-distribution access is potentially transductive. These
    exploratory AutoViML scores should be read alongside the stricter sklearn
    pipelines. The output `status.json` explicitly records failed family runs.
    ''') ,
    code('''
    from src.automl import compare_autoviml
    # The same training-fitted imputer/encoder maps validation and test to numeric inputs.
    auto_prep = clone(prep)
    A_train = pd.DataFrame(auto_prep.fit_transform(X_train))
    A_eval = pd.DataFrame(auto_prep.transform(pd.concat([X_val, X_test])))
    A_train.columns = [f"f{i}" for i in range(A_train.shape[1])]
    A_eval.columns = A_train.columns
    # A compact, training-only feature screen limits AutoViML search cost.
    screen = SelectKBest(f_regression, k=20).fit(A_train, y_train)
    auto_columns = A_train.columns[screen.get_support()].tolist()
    auto_train = A_train[auto_columns].assign(price=np.log1p(y_train.to_numpy()))
    auto_predictions, auto_status = compare_autoviml(auto_train, A_eval[auto_columns], "price", OUT / "autoviml")
    display(auto_status)
    auto_val_rows = []
    for family, prediction in auto_predictions.items():
        auto_val_rows.append({"model": f"autoviml_{family}", **scores(y_val, np.maximum(0, np.expm1(prediction[:len(val)])))})
    auto_validation = pd.DataFrame(auto_val_rows)
    display(auto_validation)
    auto_validation.to_csv(OUT / "autoviml_validation_metrics.csv", index=False)
    '''),
    md('''## 8. Frozen test evaluation and interpretation
    Select the best reference pipeline using validation MAE, then evaluate once. All
    AutoViML families also receive descriptive test scores; do not select a new winner
    using these scores. The high-price tail can dominate RMSE, so retain MAE, RMSE and
    R² together. A weak or negative R² is a valid outcome rather than a reason to trim
    the holdout. Segment errors flag performance differences, not proof of bias causes.
    '''),
    code('''
    selected_name = reference.iloc[0]["model"]
    prediction = np.maximum(0, fitted_models[selected_name].predict(X_test))
    test_rows = [{"model": selected_name, "role": "validation-selected reference", **scores(test.price, prediction)}]
    for family, auto_prediction in auto_predictions.items():
        test_rows.append({"model": f"autoviml_{family}", "role": "exploratory comparison",
                          **scores(test.price, np.maximum(0, np.expm1(auto_prediction[len(val):])))})
    test_results = pd.DataFrame(test_rows)
    test_results.to_csv(OUT / "test_metrics.csv", index=False)
    display(test_results)
    errors = pd.DataFrame({"id": test.id, "actual": test.price, "predicted": prediction,
                           "room_type": test.room_type, "borough": test.neighbourhood_group})
    errors["absolute_error"] = (errors.actual - errors.predicted).abs()
    errors.to_csv(OUT / "test_predictions.csv", index=False)
    display(errors.groupby("room_type").agg(n=("actual", "size"), MAE=("absolute_error", "mean")))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(test.price, prediction, s=4, alpha=.3)
    axes[0].set(xscale="log", yscale="log", xlabel="Actual price (USD/night, log)", ylabel="Predicted price (USD/night, log)", title="Untouched hosts: actual vs predicted price")
    axes[1].scatter(prediction, test.price - prediction, s=4, alpha=.3)
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set(xlabel="Predicted price (USD/night)", ylabel="Actual minus prediction (USD)", title="Test residuals, all valid prices retained")
    finish_plot("test_diagnostics", OUT)
    summary = {"raw_rows": len(raw), "clean_rows": len(df), "training_rows": len(train),
               "validation_rows": len(val), "test_rows": len(test), "selected_reference": selected_name,
               "selected_test_metrics": scores(test.price, prediction), "best_k": best_k,
               "anomaly_flags": int((~keep).sum()), "autoviml_completed": list(auto_predictions)}
    save_json(summary, OUT / "summary.json")
    display(Markdown(f"**Observed result:** {selected_name} was selected on validation MAE. Its untouched-host test MAE is **${summary['selected_test_metrics']['MAE']:.2f} per night**. {len(auto_predictions)} actual AutoViML families completed. Review the tail, room-type errors and model logs before making claims."))
    '''),
    md('''## 9. CRISP-DM evaluation and next iteration
    Business understanding defined advertised-price estimation for new hosts. Data
    understanding profiled every original column. Preparation addressed structural
    missingness, validity, identities, encodings, selection and statistical anomalies.
    Modeling compared baselines, fold-safe reference pipelines and three AutoViML
    families. Evaluation preserved all valid test listings and reports subgroup errors.
    Deployment here is a reproducible notebook and artifact bundle, not a production
    pricing service. A next iteration needs contemporary data, richer property
    attributes and prospective validation. Human review remains necessary for unusual
    listings and unsupported neighborhoods.
    ''')]


def climate():
    return [
    md('''# Part 1B — Delhi daily climate: one-day-ahead temperature prediction

    **CRISP-DM question:** Can prior-day measurements and calendar seasonality improve
    on a persistence forecast of daily mean temperature? The unit is degrees Celsius.
    **User journey:** inspect raw dates and weather → review invalid measurements and
    missing dates → build causal lag features → reserve future periods → inspect weather
    regimes and anomaly sensitivity → compare time-aware reference models and AutoViML
    → evaluate the published 2017 holdout.

    Source: [Kaggle Daily Climate](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data).
    This is a rolling one-day-ahead task. Yesterday's actual weather is known when
    predicting today. No current-day humidity, pressure, wind or temperature is used.
    It is not a fixed-origin forecast of the whole test period.
    '''),
    code(SETUP.replace("OUTPUT_PATH", "Part 1/artifacts/climate")),
    md('''## 1. Original data EDA before cleaning
    The publisher provides a 2013–2016 training CSV and 2017 test CSV. Retain that future
    boundary. Plot only the historical training file for exploratory interpretation;
    inspect test schema/date boundaries without fitting anything to it. Pressure spikes
    may be recording or unit errors, but we do not guess a correction factor.
    '''),
    code('''
    train_path = ROOT / "data/raw/climate/DailyDelhiClimateTrain.csv"
    test_path = ROOT / "data/raw/climate/DailyDelhiClimateTest.csv"
    raw_train = pd.read_csv(train_path)
    raw_test = pd.read_csv(test_path)
    print("Original train/test shapes:", raw_train.shape, raw_test.shape)
    display(raw_train.head()); display(profile(raw_train, OUT))
    display(raw_train.describe(include="all").T)
    missing_plot(raw_train, OUT)
    dates = pd.to_datetime(raw_train.date, errors="coerce")
    print("Training range:", dates.min(), "through", dates.max())
    print("Duplicate dates:", dates.duplicated().sum(), "; invalid dates:", dates.isna().sum())
    print("Test boundary:", raw_test.date.min(), "through", raw_test.date.max())
    assert set(raw_train.columns) == set(raw_test.columns)
    '''),
    code('''
    weather_cols = ["meantemp", "humidity", "wind_speed", "meanpressure"]
    units = {"meantemp": "Temperature (°C)", "humidity": "Humidity (%)", "wind_speed": "Wind speed (source units)", "meanpressure": "Pressure (hPa as reported)"}
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    for col, ax in zip(weather_cols, axes):
        ax.plot(dates, raw_train[col], linewidth=.7)
        ax.set_ylabel(units[col])
    axes[0].set_title("Original historical daily weather — spikes retained for inspection")
    axes[-1].set_xlabel("Observation date")
    finish_plot("raw_weather_timeseries", OUT)
    raw_train[weather_cols].hist(bins=40, figsize=(11, 7), color="#176b87")
    plt.suptitle("Raw daily climate distributions (original units)")
    finish_plot("raw_distributions", OUT)
    correlation_plot(raw_train, OUT)
    '''),
    code('''
    monthly = raw_train.assign(month=dates.dt.month)
    plt.figure(figsize=(11, 4))
    sns.boxplot(data=monthly, x="month", y="meantemp", color="#9bc1cf", showfliers=True)
    plt.xlabel("Month of year"); plt.ylabel("Mean temperature (°C)")
    plt.title("Historical monthly temperature seasonality, 2013–2016 file")
    finish_plot("raw_monthly_seasonality", OUT)
    autocorrelations = pd.Series({lag: raw_train.meantemp.autocorr(lag) for lag in range(1, 61)})
    autocorrelations.plot(figsize=(10, 4))
    plt.xlabel("Lag (days)"); plt.ylabel("Temperature autocorrelation")
    plt.title("Historical temperature autocorrelation: lags 1–60 days")
    finish_plot("raw_autocorrelation", OUT)
    display(raw_train.loc[~raw_train.meanpressure.between(850, 1100), ["date", "meanpressure"]])
    print("Temperature lag-1 autocorrelation:", raw_train.meantemp.autocorr(1))
    '''),
    md('''### Manual interpretation
    Seasonal structure motivates cyclic calendar features; serial correlation motivates
    a strong yesterday-temperature baseline. Correlation on contemporaneous weather is
    descriptive only: those measurements would be unavailable for the prediction task.
    Pressure outside the broad 850–1100 hPa screening band is treated as unknown rather
    than divided by an inferred factor. These are transparent study quality rules, not
    meteorological error attribution. If no original values are missing, report that;
    cleaning may still create unknowns from invalid values.
    '''),
    md('''## 2. Calendar integrity and quality cleaning
    Parse dates, aggregate duplicate dates by median only if needed, reindex daily, and
    flag broad out-of-range values. Preserve the temporal grid. Invalid/missing target
    temperatures are excluded from supervised scoring, never imputed as truth. Predictor
    missingness is addressed later by training-only imputation. Any overlapping boundary
    date belongs to the published test file and is removed from historical training.
    '''),
    code('''
    bounds = {"meantemp": (-10, 60), "humidity": (0, 100), "wind_speed": (0, 150), "meanpressure": (850, 1100)}
    audit = []
    def clean_weather(frame, source):
        part = frame.copy()
        part["date"] = pd.to_datetime(part.date, errors="coerce")
        audit.append({"source": source, "rule": "unparseable dates dropped", "affected": int(part.date.isna().sum())})
        part = part.dropna(subset=["date"])
        audit.append({"source": source, "rule": "duplicate dates aggregated", "affected": int(part.date.duplicated().sum())})
        part = part.groupby("date", as_index=True)[weather_cols].median().sort_index()
        before = len(part)
        part = part.reindex(pd.date_range(part.index.min(), part.index.max(), freq="D"))
        part.index.name = "date"
        audit.append({"source": source, "rule": "missing calendar days inserted", "affected": len(part) - before})
        for col, (low, high) in bounds.items():
            bad = part[col].notna() & ~part[col].between(low, high)
            audit.append({"source": source, "rule": f"invalid {col} set missing", "affected": int(bad.sum())})
            part.loc[bad, col] = np.nan
        return part
    history = clean_weather(raw_train, "published_train")
    future = clean_weather(raw_test, "published_test")
    overlap = history.index.intersection(future.index)
    history = history.loc[~history.index.isin(overlap)].copy()
    audit.append({"source": "boundary", "rule": "overlap assigned to test", "affected": len(overlap)})
    assert history.index.max() < future.index.min()
    combined = pd.concat([history, future]).asfreq("D")
    cleaning_audit = pd.DataFrame(audit)
    display(cleaning_audit)
    cleaning_audit.to_csv(OUT / "cleaning_audit.csv", index=False)
    display(combined.isna().sum().rename("missing_after_quality_screen"))
    '''),
    md('''## 3. Causal feature engineering and chronological splits
    At date t, every weather-derived feature uses values through t−1. Shift before
    rolling to exclude today's target. Calendar sine/cosine terms encode known future
    seasonality; use a 365.25-day cycle approximation. Reserve the final 120 historical
    days for validation and the published test period for final evaluation. The first
    28 days are a warm-up interval. No random shuffling is used in reference validation.
    '''),
    code('''
    X = pd.DataFrame(index=combined.index)
    for lag in [1, 2, 3, 7, 14, 28]:
        X[f"temp_lag_{lag}"] = combined.meantemp.shift(lag)
    for window in [7, 14, 28]:
        X[f"temp_mean_{window}"] = combined.meantemp.shift(1).rolling(window, min_periods=3).mean()
        X[f"temp_std_{window}"] = combined.meantemp.shift(1).rolling(window, min_periods=3).std()
    for col in ["humidity", "wind_speed", "meanpressure"]:
        X[f"{col}_lag_1"] = combined[col].shift(1)
    doy = X.index.dayofyear.to_numpy()
    X["annual_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["annual_cos"] = np.cos(2 * np.pi * doy / 365.25)
    X["semiannual_sin"] = np.sin(4 * np.pi * doy / 365.25)
    X["semiannual_cos"] = np.cos(4 * np.pi * doy / 365.25)
    y = combined.meantemp.rename("meantemp")
    eligible = y.notna() & (X.index >= combined.index.min() + pd.Timedelta(days=28))
    historical_dates = X.index[eligible & (X.index < future.index.min())]
    train_dates, val_dates = historical_dates[:-120], historical_dates[-120:]
    test_dates = X.index[eligible & (X.index >= future.index.min())]
    X_train, y_train = X.loc[train_dates], y.loc[train_dates]
    X_val, y_val = X.loc[val_dates], y.loc[val_dates]
    X_test, y_test = X.loc[test_dates], y.loc[test_dates]
    assert X_train.index.max() < X_val.index.min() < X_test.index.min()
    pd.testing.assert_series_equal(X.temp_lag_1, combined.meantemp.shift(1), check_names=False)
    manifest = pd.concat([pd.DataFrame({"date": idx, "split": name}) for name, idx in
                           [("train", train_dates), ("validation", val_dates), ("test", test_dates)]])
    manifest.to_csv(OUT / "split_manifest.csv", index=False)
    display(manifest.groupby("split").date.agg(["size", "min", "max"]))
    X_train.assign(meantemp=y_train).to_csv(OUT / "training_features.csv")
    '''),
    md('''## 4. Training-only imputation, feature selection, regimes and anomalies
    Median imputation with indicators preserves the date grid; scaling is fitted on
    training. An F-test selects 12 of 19 original predictors inside each reference CV
    fold. Weather regimes use lagged temperature, humidity, wind and pressure; the target
    is excluded. Cluster IDs are arbitrary. Isolation Forest eliminates only flagged
    training rows in a separate sensitivity model. Original dates and all valid
    validation/test targets remain available for evaluation.
    '''),
    code('''
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import SelectKBest, f_regression
    from sklearn.cluster import KMeans
    from sklearn.ensemble import IsolationForest, RandomForestRegressor, HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import silhouette_score
    from sklearn.model_selection import TimeSeriesSplit, cross_val_score
    from sklearn.base import clone
    prep = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
    def weather_model(estimator):
        return Pipeline([("prepare", clone(prep)), ("select", SelectKBest(f_regression, k=12)), ("estimate", estimator)])
    regime_cols = ["temp_lag_1", "humidity_lag_1", "wind_speed_lag_1", "meanpressure_lag_1"]
    regime_prep = clone(prep)
    Z = regime_prep.fit_transform(X_train[regime_cols])
    cluster_rows, cluster_models = [], {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        cluster_models[k] = km
        cluster_rows.append({"k": k, "silhouette": silhouette_score(Z, km.labels_, sample_size=min(1000, len(Z)), random_state=SEED)})
    cluster_search = pd.DataFrame(cluster_rows)
    best_k = int(cluster_search.loc[cluster_search.silhouette.idxmax(), "k"])
    labels = cluster_models[best_k].labels_
    regime_profile = X_train[regime_cols].assign(regime=labels).groupby("regime").mean()
    regime_profile["count"] = pd.Series(labels).value_counts()
    display(cluster_search); display(regime_profile)
    cluster_search.to_csv(OUT / "clustering_search.csv", index=False)
    regime_profile.to_csv(OUT / "cluster_profiles.csv")
    plt.figure(figsize=(12, 4))
    plt.scatter(X_train.index, y_train, c=labels, cmap="tab10", s=8)
    plt.xlabel("Date"); plt.ylabel("Observed mean temperature (°C)")
    plt.title(f"Training weather regimes (k={best_k}; previous-day predictors)")
    plt.colorbar(label="Regime ID (arbitrary label)")
    finish_plot("training_regimes", OUT)
    detector = IsolationForest(contamination=.02, n_estimators=150, random_state=SEED)
    keep = detector.fit_predict(Z) == 1
    pd.DataFrame({"date": X_train.index, "anomaly_flag": ~keep}).to_csv(OUT / "training_anomalies.csv", index=False)
    sensitivity_rows = []
    for policy, mask in {"retain": np.ones(len(X_train), dtype=bool), "remove_training_flags": keep}.items():
        fitted = weather_model(Ridge(alpha=10)).fit(X_train.loc[mask], y_train.loc[mask])
        sensitivity_rows.append({"policy": policy, "training_rows": int(mask.sum()), **scores(y_val, fitted.predict(X_val))})
    sensitivity = pd.DataFrame(sensitivity_rows)
    display(sensitivity)
    sensitivity.to_csv(OUT / "anomaly_sensitivity.csv", index=False)
    '''),
    md('''## 5. Time-aware reference models and strong baselines
    Expanding-window `TimeSeriesSplit` evaluates three historical folds. All learned
    preparation is inside each fold. A one-day gap is conservative; overlapping history
    is permitted because this is a rolling one-day-ahead task. Compare yesterday's
    temperature and last week's temperature, not only an ML model against another ML
    model. Rank on validation MAE (°C) before examining final test errors.
    '''),
    code('''
    candidates = {
        "ridge": weather_model(Ridge(alpha=10)),
        "random_forest": weather_model(RandomForestRegressor(n_estimators=180, min_samples_leaf=4, n_jobs=2, random_state=SEED)),
        "hist_boost": weather_model(HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=10, l2_regularization=5, random_state=SEED)),
    }
    validation_predictions = {"persistence": X_val.temp_lag_1.fillna(y_train.median()).to_numpy(),
                              "weekly_naive": X_val.temp_lag_7.fillna(y_train.median()).to_numpy()}
    rows, fitted_models = [], {}
    cv = TimeSeriesSplit(n_splits=3, gap=1)
    for name, model in candidates.items():
        cv_mae = -cross_val_score(model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=1)
        model.fit(X_train, y_train)
        fitted_models[name] = model
        validation_predictions[name] = model.predict(X_val)
        rows.append({"model": name, "CV_MAE_mean": cv_mae.mean(), "CV_MAE_std": cv_mae.std(),
                     **scores(y_val, validation_predictions[name])})
    for name in ["persistence", "weekly_naive"]:
        rows.append({"model": name, **scores(y_val, validation_predictions[name])})
    reference = pd.DataFrame(rows).sort_values("MAE")
    display(reference)
    reference.to_csv(OUT / "reference_validation_metrics.csv", index=False)
    fitted = fitted_models["ridge"]
    names = fitted.named_steps["prepare"].get_feature_names_out()
    selected = names[fitted.named_steps["select"].get_support()]
    print("Ridge selected predictors:", selected.tolist())
    pd.Series(selected, name="selected_feature").to_csv(OUT / "reference_selected_features.csv", index=False)
    '''),
    md('''## 6. Required AutoViML model-family searches
    Fit a training-only feature imputer and screen before calling AutoViML. Its internal
    random split cannot validate temporal generalization. We therefore report external
    chronological validation and test scores explicitly, without presenting internal
    random-CV metrics as forecasting evidence. The library may also jointly preprocess
    supplied train/evaluation features; its scores are exploratory. Test labels remain
    outside the call. No replacement library is silently substituted on failure.
    '''),
    code('''
    from src.automl import compare_autoviml
    auto_prep = clone(prep)
    A_train = pd.DataFrame(auto_prep.fit_transform(X_train))
    A_eval = pd.DataFrame(auto_prep.transform(pd.concat([X_val, X_test])))
    A_train.columns = [f"f{i}" for i in range(A_train.shape[1])]
    A_eval.columns = A_train.columns
    screen = SelectKBest(f_regression, k=12).fit(A_train, y_train)
    auto_cols = A_train.columns[screen.get_support()].tolist()
    auto_train = A_train[auto_cols].assign(meantemp=y_train.to_numpy())
    auto_predictions, auto_status = compare_autoviml(auto_train, A_eval[auto_cols], "meantemp", OUT / "autoviml")
    display(auto_status)
    auto_validation = pd.DataFrame([{"model": f"autoviml_{name}", **scores(y_val, p[:len(X_val)])}
                                    for name, p in auto_predictions.items()])
    display(auto_validation)
    auto_validation.to_csv(OUT / "autoviml_validation_metrics.csv", index=False)
    '''),
    md('''## 7. Frozen future test and error diagnosis
    Keep model weights fixed for this evaluation. Lag features update each day using
    previous observations, as stated in the task definition. Model selection uses only
    validation MAE. Report persistence skill as 1 − model MAE / persistence MAE; a
    negative skill means that the model is worse than yesterday's-temperature baseline.
    '''),
    code('''
    selected_name = reference.iloc[0]["model"]
    test_predictions = {"persistence": X_test.temp_lag_1.fillna(y_train.median()).to_numpy(),
                        "weekly_naive": X_test.temp_lag_7.fillna(y_train.median()).to_numpy()}
    test_predictions.update({name: model.predict(X_test) for name, model in fitted_models.items()})
    baseline_mae = scores(y_test, test_predictions["persistence"])["MAE"]
    test_rows = []
    for name, p in test_predictions.items():
        test_rows.append({"model": name, "selected_on_validation": name == selected_name,
                          **scores(y_test, p), "skill_vs_persistence": 1 - scores(y_test, p)["MAE"] / baseline_mae})
    for name, p in auto_predictions.items():
        test_rows.append({"model": f"autoviml_{name}", "selected_on_validation": False,
                          **scores(y_test, p[len(X_val):]),
                          "skill_vs_persistence": 1 - scores(y_test, p[len(X_val):])["MAE"] / baseline_mae})
    test_results = pd.DataFrame(test_rows)
    display(test_results)
    test_results.to_csv(OUT / "test_metrics.csv", index=False)
    prediction = test_predictions[selected_name]
    errors = pd.DataFrame({"actual": y_test, "predicted": prediction, "persistence": test_predictions["persistence"]})
    errors["residual"] = errors.actual - errors.predicted
    errors.to_csv(OUT / "test_predictions.csv")
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    errors[["actual", "predicted", "persistence"]].plot(ax=axes[0], lw=1)
    axes[0].set(xlabel="Date in 2017", ylabel="Mean temperature (°C)", title=f"Future daily test: {selected_name} selected before test scoring")
    axes[0].legend(["Observed", "Selected reference", "Yesterday baseline"])
    errors.residual.plot(ax=axes[1], lw=.8)
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set(xlabel="Date in 2017", ylabel="Actual minus prediction (°C)", title="Untouched future residuals")
    finish_plot("test_forecast_residuals", OUT)
    summary = {"raw_train_rows": len(raw_train), "raw_test_rows": len(raw_test),
               "training_rows": len(X_train), "validation_rows": len(X_val), "test_rows": len(X_test),
               "selected_reference": selected_name, "selected_test_metrics": scores(y_test, prediction),
               "persistence_MAE": baseline_mae, "best_k": best_k, "anomaly_flags": int((~keep).sum()),
               "autoviml_completed": list(auto_predictions), "forecast_protocol": "rolling one-day-ahead, fixed model weights"}
    save_json(summary, OUT / "summary.json")
    display(Markdown(f"**Observed result:** validation selected **{selected_name}**. Test MAE is **{summary['selected_test_metrics']['MAE']:.3f} °C** versus persistence **{baseline_mae:.3f} °C**. {len(auto_predictions)} actual AutoViML families completed. A baseline win is a substantive result, not a failure of the assignment."))
    '''),
    md('''## 8. CRISP-DM evaluation and next iteration
    Data understanding established serial dependence and seasonality before cleaning.
    Preparation preserved dates, screened implausible measurements, imputed only
    predictors, built causal features and evaluated clustering/anomaly removal.
    Time-aware reference validation and external future evaluation counter the known
    limitations of generic AutoML internal random splits. This small single-city
    historical dataset cannot establish robust operational weather forecasts. It
    lacks atmospheric spatial inputs. A next iteration should evaluate more years,
    multiple forecast origins and uncertainty intervals with independently sourced data.
    ''')]


def agent_notebook():
    return [
    md('''# Part 2 — Agentic EDA with AI Data Science Team

    Required framework: [business-science/ai-data-science-team](https://github.com/business-science/ai-data-science-team).
    This notebook invokes its real `EDAToolsAgent` for both original datasets. The LLM
    chooses and calls EDA tools; deterministic pandas checks validate its evidence.
    Neither a scripted pandas profile nor this coding assistant is counted as the
    required framework agent run.

    **User journey:** install the separate agent environment → download original data
    → configure a provider privately → submit an analysis question → inspect actual
    tool calls and report → compare claims with independent checks → save execution
    evidence → restart and run all before submission.

    The notebook can execute a readiness check without a provider. A `pending_provider`
    result means Part 2 agent analysis has **not** run and is **not submission-complete**.
    ''') ,
    code('''
    from pathlib import Path
    import sys, os, json
    import pandas as pd
    from IPython.display import display, Markdown
    ROOT = Path.cwd()
    if not (ROOT / "src").exists(): ROOT = ROOT.parent
    sys.path.insert(0, str(ROOT))
    from src.agentic import readiness, run_all
    OUT = ROOT / "Part 2/artifacts"
    OUT.mkdir(parents=True, exist_ok=True)
    state = readiness()
    display(pd.Series(state, name="Agent readiness"))
    '''),
    md('''## 1. Configure the model privately
    For an OpenAI-compatible provider set `OPENAI_API_KEY` in the process environment or
    use the password prompt below. Set `EDA_MODEL` to the model available in your account.
    Alternatively set `EDA_PROVIDER=ollama`, `EDA_MODEL` and run a local Ollama model
    that supports tool calling. No credentials are saved in the notebook or outputs.
    The default does not prompt during batch execution. Change `ASK_FOR_KEY` to True
    during an interactive session if needed. Keep the historical climate test file out
    of the agent EDA to preserve its final evaluation role.
    '''),
    code('''
    ASK_FOR_KEY = False
    if ASK_FOR_KEY and not os.environ.get("OPENAI_API_KEY"):
        from getpass import getpass
        os.environ["OPENAI_API_KEY"] = getpass("LLM API key (hidden): ")
    print("Provider configured:", readiness()["provider_configured"])
    '''),
    md('''## 2. Data loading is deterministic; exploration is agentic
    Load raw files without applying Part 1 cleaning. Strip direct host/listing names and
    IDs from the Airbnb frame before provider processing, but retain property and review
    fields relevant to quality. Limit to a reproducible 3,000-row sample to keep tool
    payloads practical. Save the selected sample keys locally as evidence. The agent
    sees full 2013–2016 climate history, including original pressure anomalies.
    ''') ,
    code('''
    airbnb = pd.read_csv(ROOT / "data/raw/airbnb/AB_NYC_2019.csv")
    climate = pd.read_csv(ROOT / "data/raw/climate/DailyDelhiClimateTrain.csv")
    display(pd.DataFrame({"dataset": ["Airbnb original", "Climate historical"],
                          "rows": [len(airbnb), len(climate)], "columns": [airbnb.shape[1], climate.shape[1]]}))
    print("Raw files loaded; the agent runner independently loads these same files.")
    '''),
    md('''## 3. Invoke the actual EDA agent and retain evidence
    Read `src/agentic.py`: it constructs `EDAToolsAgent`, supplies a dataset-specific
    question, calls `invoke_agent`, then saves `get_tool_calls`, `get_internal_messages`,
    `get_artifacts` and `get_ai_message`. The prompts ask the agent to inspect schema,
    summary statistics and missingness with tools and to distinguish facts from proposed
    cleaning. Failed tool calls or unsupported conclusions are not silently accepted.
    ''') ,
    code('''
    results = run_all(OUT)
    display(pd.DataFrame(results))
    for dataset in ["airbnb", "climate"]:
        report = OUT / dataset / "agent_report.md"
        if report.exists() and any(r["dataset"] == dataset and r["status"] == "completed" for r in results):
            display(Markdown(f"### Agent findings: {dataset}"))
            display(Markdown(report.read_text(encoding="utf-8")))
            from IPython.display import Image
            for plot in sorted((report.parent / "tool_plots").glob("*.png")):
                display(Markdown(f"Agent tool artifact: `{plot.name}`"))
                display(Image(filename=str(plot), width=900))
    '''),
    md('''## 4. Human validation of claims
    Independent checks below validate actual numbers without inventing agent findings.
    Compare the recorded report with these checks. An agent claiming no anomalies when
    out-of-range pressures exist needs correction. An agent recommending filling every
    missing review date with zero needs review. Summaries may be incomplete because the
    Airbnb agent sees a sample; do not attribute sample counts to the entire dataset.
    '''),
    code('''
    checks = {
        "airbnb_full_rows": len(airbnb),
        "airbnb_nonpositive_price": int(airbnb.price.le(0).sum()),
        "airbnb_missing_review_rate": int(airbnb.reviews_per_month.isna().sum()),
        "airbnb_zero_reviews": int(airbnb.number_of_reviews.eq(0).sum()),
        "climate_historical_rows": len(climate),
        "climate_pressure_outside_screen": int((~climate.meanpressure.between(850, 1100)).sum()),
        "climate_duplicate_dates": int(climate.date.duplicated().sum()),
    }
    display(pd.Series(checks, name="Independent validation; full source files"))
    (OUT / "independent_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    completed = all(r["status"] == "completed" for r in results)
    print("Genuine agent EDA complete for both datasets:", completed)
    if not completed:
        print("ACTION REQUIRED: configure a real provider, install agent requirements, and rerun. No simulated agent outputs are supplied.")
    '''),
    md('''## 5. Comparison with Part 1 and reproducibility
    Part 1 explicitly chooses each statistic, plot and cleaning action. Part 2 delegates
    EDA tool selection and narrative synthesis to an LLM agent. Both need data provenance
    and human validation. Tool calls and artifacts explain which computations support
    the agent's prose. The provider, model, dependency versions, sample IDs and prompts
    are logged; stochastic LLM outputs may vary even at temperature zero. Review the
    specific observed run rather than promising identical natural-language output.

    **Submission criterion:** both dataset status records must say `completed`, include
    genuine tool calls and persisted artifacts, and have no unresolved tool errors.
    A successful readiness-only notebook execution does not satisfy that criterion.
    ''')]


def main():
    for filename, cells in [("Part 1/01_airbnb_tabular.ipynb", airbnb()),
                             ("Part 1/02_climate_timeseries.ipynb", climate()),
                             ("Part 2/03_agentic_eda.ipynb", agent_notebook())]:
        nb = nbf.v4.new_notebook(cells=cells)
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
        path = ROOT / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        nbf.write(nb, path)
        print(path.relative_to(ROOT), len(cells), "cells")


if __name__ == "__main__":
    main()
