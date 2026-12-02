"""Meaningful cross-artifact checks; never confuse readiness with agent completion."""
from pathlib import Path
import ast
import hashlib
import importlib.util
import json
import re
import sys
import numpy as np
import pandas as pd
import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from package_submission import submission_files


def main():
    checks = []
    def check(name, passed, detail=None):
        row = {"check": name, "passed": bool(passed)}
        if detail is not None:
            row["detail"] = detail
        checks.append(row)
        print(("PASS " if passed else "FAIL ") + name)

    for path in [ROOT / "Part 1/01_airbnb_tabular.ipynb", ROOT / "Part 1/02_climate_timeseries.ipynb", ROOT / "Part 2/03_agentic_eda.ipynb"]:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        cells = [c for c in nb.cells if c.cell_type == "code"]
        errors = [o for c in cells for o in c.get("outputs", []) if o.output_type == "error"]
        check(f"{path.name}: every code cell executed without errors", all(c.execution_count is not None for c in cells) and not errors)
        check(f"{path.name}: contains observed outputs", any(c.get("outputs") for c in cells))
        for cell in cells:
            ast.parse(cell.source)
    for path in list((ROOT / "src").glob("*.py")) + list((ROOT / "scripts").glob("*.py")):
        ast.parse(path.read_text(encoding="utf-8"))
    check("All delivered Python/code cells parse", True)

    air_dir = ROOT / "Part 1/artifacts/airbnb"
    climate_dir = ROOT / "Part 1/artifacts/climate"
    air_splits = pd.read_csv(air_dir / "split_manifest.csv")
    check("Airbnb listing IDs are unique across splits", not air_splits.id.duplicated().any())
    check("Airbnb host IDs never cross splits", air_splits.groupby("host_id").split.nunique().max() == 1)
    time_splits = pd.read_csv(climate_dir / "split_manifest.csv", parse_dates=["date"])
    groups = {name: g.date for name, g in time_splits.groupby("split")}
    check("Climate date splits are strictly chronological", groups["train"].max() < groups["validation"].min() and groups["validation"].max() < groups["test"].min())
    check("Climate dates never cross splits", not time_splits.date.duplicated().any())

    history = pd.read_csv(ROOT / "data/raw/climate/DailyDelhiClimateTrain.csv", parse_dates=["date"]).set_index("date")
    future = pd.read_csv(ROOT / "data/raw/climate/DailyDelhiClimateTest.csv", parse_dates=["date"]).set_index("date")
    combined = pd.concat([history.loc[~history.index.isin(future.index)], future]).sort_index().asfreq("D")
    engineered = pd.read_csv(climate_dir / "training_features.csv", parse_dates=["date"]).set_index("date")
    check("Climate lag-1 equals actual previous-day temperature", np.allclose(engineered.temp_lag_1, combined.meantemp.shift(1).loc[engineered.index], equal_nan=True))
    expected = combined.meantemp.shift(1).rolling(7, min_periods=3).mean().loc[engineered.index]
    check("Climate rolling mean excludes current-day target", np.allclose(engineered.temp_mean_7, expected, equal_nan=True))

    for dataset, folder, splits in [("airbnb", air_dir, air_splits), ("climate", climate_dir, time_splits)]:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        predictions = pd.read_csv(folder / "test_predictions.csv")
        check(f"{dataset}: every valid test row has a prediction", len(predictions) == int(splits.split.eq("test").sum()) == summary["test_rows"])
        metrics = pd.read_csv(folder / "test_metrics.csv")
        check(f"{dataset}: finite MAE/RMSE/R2", np.isfinite(metrics[["MAE", "RMSE", "R2"]]).all().all())
        validation = pd.read_csv(folder / "reference_validation_metrics.csv")
        check(f"{dataset}: reference selected by validation MAE", summary["selected_reference"] == validation.sort_values("MAE").iloc[0]["model"])
        statuses = json.loads((folder / "autoviml/status.json").read_text(encoding="utf-8"))
        check(f"{dataset}: three real AutoViML families completed", len(statuses) == 3 and all(s["status"] == "completed" for s in statuses), statuses)
        for s in statuses:
            family_dir = folder / "autoviml" / s["family"]
            if s["status"] == "completed":
                auto_p = pd.read_csv(family_dir / "predictions.csv")
                check(f"{dataset}/{s['family']}: prediction count matches validation+test", len(auto_p) == int(splits.split.isin(["validation", "test"]).sum()))
        flags = pd.read_csv(folder / "training_anomalies.csv")
        check(f"{dataset}: anomaly evidence limited to training", len(flags) == summary["training_rows"])
        check(f"{dataset}: raw EDA and final diagnostics rendered", len(list(folder.glob("*.png"))) >= 6)

    for row in json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8")):
        folder = "airbnb" if "airbnb" in row["dataset"] else "climate"
        data = (ROOT / "data/raw" / folder / row["file"]).read_bytes()
        check(f"Source integrity: {row['file']}", hashlib.sha256(data).hexdigest() == row["sha256"])

    files = submission_files()
    relative = [p.relative_to(ROOT).as_posix() for p in files]
    check("Bundle excludes local recording scripts, videos and secrets", not any("LOCAL_ONLY" in p or p.endswith((".mp4", ".mov", ".wav")) or ".env.local" in p or "/.venv" in p for p in relative))
    secret_pattern = re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{24,}")
    suspect_files = []
    for path in files:
        if path.suffix.lower() in {".py", ".md", ".json", ".ipynb", ".txt", ".log"}:
            if secret_pattern.search(path.read_text(encoding="utf-8", errors="replace")):
                suspect_files.append(path.relative_to(ROOT).as_posix())
    check("No apparent API secrets in delivered text", not suspect_files, suspect_files)
    agent_state = json.loads((ROOT / "Part 2/artifacts/run_status.json").read_text(encoding="utf-8"))
    agent_complete = len(agent_state["datasets"]) == 2 and all(r["status"] == "completed" for r in agent_state["datasets"])
    if agent_complete:
        for dataset in ["airbnb", "climate"]:
            folder = ROOT / "Part 2/artifacts" / dataset
            check(f"{dataset}: genuine agent evidence exists", all((folder / f).exists() for f in ["prompt.txt", "provenance.json", "tool_calls.json", "messages.json", "artifacts.json", "agent_report.md"]))
    else:
        print("PENDING: genuine Part 2 agent execution requires configured provider/dependencies")
    output = {"technical_checks_passed": all(c["passed"] for c in checks), "checks": checks,
              "genuine_agent_eda_complete": agent_complete,
              "analysis_submission_complete": all(c["passed"] for c in checks) and agent_complete,
              "publishing": "Repository: https://github.com/mikechau1/EDA-Assignment. Student will record/upload videos; YouTube links pending."}
    (ROOT / "docs/verification.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    if not output["technical_checks_passed"]:
        raise SystemExit(1)
    print("Technical checks passed. Genuine agent EDA complete:", agent_complete)


if __name__ == "__main__":
    main()
