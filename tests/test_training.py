from pathlib import Path

import pandas as pd
import pytest

from modelsentinel.config import load_params
from modelsentinel.training import evaluate_model, train_and_log


def test_training_logs_only_held_out_metrics(
    prepared_project: Path,
) -> None:
    params = load_params(prepared_project / "params.yaml")
    training = pd.read_csv(prepared_project / "data" / "processed" / "train.csv")
    evaluation = pd.read_csv(prepared_project / "data" / "processed" / "evaluation.csv")

    model, metrics = train_and_log(
        training_data=training,
        evaluation_data=evaluation,
        model_path=prepared_project / "models" / "test-model.joblib",
        metrics_path=prepared_project / "reports" / "test-metrics.json",
        model_params=params["model"],
        seed=params["data"]["seed"],
        run_name="test-run",
    )

    assert set(metrics) == {"mae", "rmse", "r2"}
    assert metrics == pytest.approx(evaluate_model(model, evaluation))
    assert (prepared_project / "models" / "test-model.joblib").is_file()


def test_evaluation_rows_are_rejected_after_api_type_conversion(
    prepared_project: Path,
) -> None:
    params = load_params(prepared_project / "params.yaml")
    evaluation = pd.read_csv(
        prepared_project / "data" / "processed" / "concept_evaluation.csv"
    )
    api_batch = evaluation.astype({"area": float, "age": float})

    with pytest.raises(ValueError, match="must be disjoint"):
        train_and_log(
            training_data=api_batch,
            evaluation_data=evaluation,
            model_path=prepared_project / "models" / "leaked.joblib",
            metrics_path=prepared_project / "reports" / "leaked.json",
            model_params=params["model"],
            seed=params["data"]["seed"],
            run_name="leaked-run",
        )
