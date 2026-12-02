"""Small, inspectable helpers; substantive study decisions live in notebooks."""
from pathlib import Path
import hashlib
import json
import platform
import importlib.metadata as metadata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
SEED = 255


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def profile(df, output):
    """Profile raw data before any cleaning. Preserve unknowns as missing."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame({
        "dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
        "missing_percent": df.isna().mean().mul(100),
        "unique": df.nunique(dropna=True),
    })
    report.to_csv(output / "raw_schema_missingness.csv")
    df.describe(include="all").T.to_csv(output / "raw_descriptive_statistics.csv")
    save_json({"rows": len(df), "columns": len(df.columns),
               "exact_duplicates": int(df.duplicated().sum()),
               "memory_bytes": int(df.memory_usage(deep=True).sum())}, output / "raw_quality.json")
    return report


def finish_plot(name, output):
    plt.tight_layout()
    plt.savefig(Path(output) / f"{name}.png", dpi=140, bbox_inches="tight")
    plt.show()
    plt.close()


def missing_plot(df, output):
    df.isna().mean().mul(100).sort_values().plot.barh(figsize=(9, 5), color="#176b87")
    plt.xlabel("Missing observations (%)")
    plt.title("Raw dataset missingness by column")
    finish_plot("raw_missingness", output)


def correlation_plot(df, output):
    plt.figure(figsize=(10, 7))
    sns.heatmap(df.select_dtypes("number").corr(), cmap="vlag", center=0, vmin=-1, vmax=1)
    plt.title("Raw numeric features: Pearson correlation (association, not causation)")
    finish_plot("raw_correlations", output)


def scores(y, prediction):
    return {"MAE": float(mean_absolute_error(y, prediction)),
            "RMSE": float(np.sqrt(mean_squared_error(y, prediction))),
            "R2": float(r2_score(y, prediction))}


def provenance():
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "autoviml", "xgboost", "nbclient"]
    return {"python": platform.python_version(),
            "packages": {p: metadata.version(p) for p in packages}, "seed": SEED}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
