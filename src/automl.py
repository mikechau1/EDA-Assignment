"""Run the actual AutoViML package and retain auditable family-level outputs."""
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import os
import traceback
import numpy as np
import pandas as pd
from src.common import save_json, scores


def compare_autoviml(train, evaluation_x, target, output, families=None):
    """No evaluation targets are ever passed to AutoViML.

    Evaluation features are transformed by AutoViML together with training features.
    This library's preprocessing is not guaranteed to be inductive; we explicitly
    report that limitation, and use strict sklearn pipelines as reference models.
    """
    from autoviml.Auto_ViML import Auto_ViML
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    families = families or {"linear": None, "random_forest": False, "xgboost": True}
    predictions, statuses = {}, []
    for name, flag in families.items():
        folder = output / name
        folder.mkdir(exist_ok=True)
        original = Path.cwd()
        try:
            os.chdir(folder)
            with (folder / "training.log").open("w", encoding="utf-8") as log:
                with redirect_stdout(log), redirect_stderr(log):
                    model, features, trainm, testm = Auto_ViML(
                        train.copy().reset_index(drop=True), target,
                        evaluation_x.copy().reset_index(drop=True), "",
                        hyper_param="RS", feature_reduction=True,
                        scoring_parameter="rmse", Boosting_Flag=flag,
                        KMeans_Featurizer=False, Binning_Flag=False, Add_Poly=0,
                        Stacking_Flag=False, Imbalanced_Flag=False, verbose=0,
                    )
            if not isinstance(testm, pd.DataFrame):
                raise RuntimeError("AutoViML did not return a transformed evaluation frame")
            # Use the estimator's raw prediction, rather than possibly rounded submission columns.
            prediction = np.asarray(model.predict(testm[features])).reshape(-1)
            if len(prediction) != len(evaluation_x) or not np.isfinite(prediction).all():
                raise ValueError("Invalid AutoViML prediction length or non-finite values")
            predictions[name] = prediction
            pd.DataFrame({"prediction": prediction}).to_csv(folder / "predictions.csv", index=False)
            save_json(list(features), folder / "selected_features.json")
            save_json({"estimator": str(model), "params": model.get_params()}, folder / "estimator.json")
            stale_error = folder / "error.txt"
            if stale_error.exists():
                stale_error.unlink()
            statuses.append({"family": name, "status": "completed", "n_features": len(features)})
        except Exception as exc:
            (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            statuses.append({"family": name, "status": "failed", "error": str(exc)})
        finally:
            os.chdir(original)
        save_json(statuses, output / "status.json")
        print(name, statuses[-1]["status"], flush=True)
    return predictions, pd.DataFrame(statuses)
