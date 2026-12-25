import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from modelsentinel.data import FEATURE_COLUMNS
from modelsentinel.lifecycle import evaluate_and_promote


def make_model(price: float, features: pd.DataFrame) -> DummyRegressor:
    model = DummyRegressor(strategy="constant", constant=price)
    model.fit(features, np.full(len(features), price))
    return model


def setup_models(
    root: Path,
    actual_price: float,
    current_prediction: float,
    candidate_prediction: float,
) -> tuple[Path, Path, pd.DataFrame, pd.DataFrame]:
    model_dir = root / "models"
    baseline_dir = model_dir / "versions" / "baseline"
    baseline_dir.mkdir(parents=True)
    candidate_path = model_dir / "candidates" / "candidate.joblib"
    candidate_path.parent.mkdir(parents=True)

    training = pd.DataFrame(
        {
            "area": np.arange(1000, 1030),
            "bedrooms": np.full(30, 3),
            "bathrooms": np.full(30, 2),
            "location": np.full(30, "Suburb"),
            "age": np.arange(30),
        },
        columns=FEATURE_COLUMNS,
    )
    evaluation = pd.DataFrame(
        {
            "area": np.arange(1800, 1830),
            "bedrooms": np.full(30, 4),
            "bathrooms": np.full(30, 3),
            "location": np.full(30, "Urban"),
            "age": np.arange(30),
        },
        columns=FEATURE_COLUMNS,
    )
    evaluation["price"] = actual_price
    (baseline_dir / "reference.csv").write_text(
        training.to_csv(index=False), encoding="utf-8"
    )
    joblib.dump(make_model(current_prediction, training), baseline_dir / "model.joblib")
    joblib.dump(make_model(candidate_prediction, training), candidate_path)
    (model_dir / "approved.json").write_text(
        json.dumps(
            {
                "version": "baseline",
                "model_path": "versions/baseline/model.joblib",
                "reference_path": "versions/baseline/reference.csv",
                "metrics": {"mae": 1.0, "rmse": 1.0, "r2": 0.9},
            }
        ),
        encoding="utf-8",
    )
    return candidate_path, model_dir, training, evaluation


def test_passing_candidate_promotes_and_updates_approved_pointer(
    tmp_path: Path,
) -> None:
    candidate_path, model_dir, training, evaluation = setup_models(
        tmp_path,
        actual_price=100_000,
        current_prediction=50_000,
        candidate_prediction=100_000,
    )
    params = {
        "promotion": {"max_acceptable_mae": 20_000, "max_relative_mae_increase": 0}
    }

    decision = evaluate_and_promote(
        tmp_path, candidate_path, training, evaluation, params
    )

    approved = json.loads((model_dir / "approved.json").read_text(encoding="utf-8"))
    assert decision["promoted"]
    assert approved["version"] == decision["candidate_version"]
    assert (tmp_path / "reports" / "promotion_audit.jsonl").is_file()


def test_failing_candidate_keeps_current_model(tmp_path: Path) -> None:
    candidate_path, model_dir, training, evaluation = setup_models(
        tmp_path,
        actual_price=100_000,
        current_prediction=100_000,
        candidate_prediction=40_000,
    )
    params = {
        "promotion": {"max_acceptable_mae": 20_000, "max_relative_mae_increase": 0}
    }

    decision = evaluate_and_promote(
        tmp_path, candidate_path, training, evaluation, params
    )

    approved = json.loads((model_dir / "approved.json").read_text(encoding="utf-8"))
    assert not decision["promoted"]
    assert approved["version"] == "baseline"
