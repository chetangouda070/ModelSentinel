import json
import logging
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelsentinel.config import tracking_uri
from modelsentinel.data import FEATURE_COLUMNS, NUMERIC_COLUMNS, TARGET_COLUMN

logger = logging.getLogger(__name__)


def build_pipeline(model_params: dict[str, Any], seed: int) -> Pipeline:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_COLUMNS),
            ("categorical", categorical, ["location"]),
        ]
    )
    regressor = RandomForestRegressor(
        n_estimators=int(model_params["n_estimators"]),
        min_samples_leaf=int(model_params["min_samples_leaf"]),
        random_state=seed,
        n_jobs=-1,
    )
    return Pipeline([("preprocessing", preprocessing), ("model", regressor)])


def evaluate_model(model: Pipeline, data: pd.DataFrame) -> dict[str, float]:
    if TARGET_COLUMN not in data:
        raise ValueError("Evaluation data must contain labelled price values")
    predictions = model.predict(data[FEATURE_COLUMNS])
    target = data[TARGET_COLUMN].to_numpy(dtype=float)
    metrics = {
        "mae": float(mean_absolute_error(target, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(target, predictions))),
        "r2": float(r2_score(target, predictions)),
    }
    return metrics


def _row_hashes(data: pd.DataFrame) -> set[int]:
    # Hashes depend on dtype, and API batches hold floats where CSVs hold integers.
    numeric_columns = [*NUMERIC_COLUMNS, TARGET_COLUMN]
    rows = data[[*FEATURE_COLUMNS, TARGET_COLUMN]].astype(
        {**dict.fromkeys(numeric_columns, "float64"), "location": str}
    )
    return set(pd.util.hash_pandas_object(rows, index=False))


def _validate_separate_rows(
    training_data: pd.DataFrame, evaluation_data: pd.DataFrame
) -> None:
    if TARGET_COLUMN not in evaluation_data:
        raise ValueError("Evaluation data must contain labelled price values")
    if _row_hashes(training_data) & _row_hashes(evaluation_data):
        raise ValueError("Training and evaluation rows must be disjoint")


def train_and_log(
    training_data: pd.DataFrame,
    evaluation_data: pd.DataFrame,
    model_path: Path,
    metrics_path: Path,
    model_params: dict[str, Any],
    seed: int,
    run_name: str,
) -> tuple[Pipeline, dict[str, float]]:
    if TARGET_COLUMN not in training_data:
        raise ValueError("Training data must contain labelled price values")
    if len(training_data) < 30:
        raise ValueError("At least 30 labelled rows are required for training")
    _validate_separate_rows(training_data, evaluation_data)

    model = build_pipeline(model_params, seed)
    model.fit(training_data[FEATURE_COLUMNS], training_data[TARGET_COLUMN])
    training_metrics = evaluate_model(model, training_data)
    evaluation_metrics = evaluate_model(model, evaluation_data)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(evaluation_metrics, indent=2), encoding="utf-8")

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment("modelsentinel-house-prices")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "model_type": "RandomForestRegressor",
                "random_seed": seed,
                **model_params,
                "training_rows": len(training_data),
                "feature_columns": ",".join(FEATURE_COLUMNS),
            }
        )
        mlflow.log_metrics(
            {
                **{f"train_{name}": value for name, value in training_metrics.items()},
                **{
                    f"evaluation_{name}": value
                    for name, value in evaluation_metrics.items()
                },
            }
        )
        mlflow.sklearn.log_model(model, artifact_path="model")
        mlflow.log_artifact(str(metrics_path), artifact_path="metrics")
        mlflow.log_artifact(str(model_path), artifact_path="model_file")
    logger.info(
        "Logged %s run with evaluation MAE %.2f",
        run_name,
        evaluation_metrics["mae"],
    )
    return model, evaluation_metrics
