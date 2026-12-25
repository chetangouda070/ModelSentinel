import json
import logging
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import pandas as pd

from modelsentinel.data import FEATURE_COLUMNS, TARGET_COLUMN
from modelsentinel.training import evaluate_model, train_and_log

logger = logging.getLogger(__name__)


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary_file:
        json.dump(value, temporary_file, indent=2)
        temporary_path = Path(temporary_file.name)
    temporary_path.replace(path)


def _read_manifest(model_dir: Path) -> dict[str, Any]:
    manifest_path = model_dir / "approved.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Approved model manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_path = (model_dir / manifest["model_path"]).resolve()
    try:
        model_path.relative_to(model_dir.resolve())
    except ValueError as error:
        raise ValueError(
            "Approved model path must stay inside the model directory"
        ) from error
    if not model_path.is_file():
        raise FileNotFoundError(f"Approved model artifact is missing: {model_path}")
    manifest["resolved_model_path"] = model_path
    return manifest


def load_approved_model(model_dir: Path) -> tuple[Any, dict[str, Any]]:
    manifest = _read_manifest(model_dir)
    return joblib.load(manifest["resolved_model_path"]), manifest


def train_baseline(
    project_root: Path,
    params: dict[str, Any],
) -> dict[str, Any]:
    processed = project_root / "data" / "processed"
    model_dir = project_root / "models"
    reports = project_root / "reports"
    train_data = pd.read_csv(processed / "train.csv")
    evaluation_data = pd.read_csv(processed / "evaluation.csv")
    reference_data = pd.read_csv(processed / "reference.csv")

    baseline_path = model_dir / "versions" / "baseline" / "model.joblib"
    _, metrics = train_and_log(
        training_data=train_data,
        evaluation_data=evaluation_data,
        model_path=baseline_path,
        metrics_path=reports / "baseline_metrics.json",
        model_params=params["model"],
        seed=int(params["data"]["seed"]),
        run_name="approved-baseline",
    )
    reference_path = baseline_path.parent / "reference.csv"
    reference_data[FEATURE_COLUMNS].to_csv(reference_path, index=False)
    manifest = {
        "version": "baseline",
        "model_path": "versions/baseline/model.joblib",
        "reference_path": "versions/baseline/reference.csv",
        "metrics": metrics,
        "evaluation": "data/processed/evaluation.csv",
    }
    _write_json_atomic(model_dir / "approved.json", manifest)
    (reports / "baseline_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return manifest


def run_candidate(
    project_root: Path,
    training_data: pd.DataFrame,
    evaluation_data: pd.DataFrame,
    params: dict[str, Any],
) -> dict[str, Any]:
    minimum_rows = int(params["monitoring"]["min_labeled_rows"])
    if len(training_data) < minimum_rows or TARGET_COLUMN not in training_data:
        raise ValueError(
            f"Candidate training requires at least {minimum_rows} labelled rows"
        )
    if TARGET_COLUMN not in evaluation_data:
        raise ValueError("Candidate evaluation must contain labelled price values")

    model_dir = project_root / "models"
    candidate_path = model_dir / "candidates" / "candidate.joblib"
    train_and_log(
        training_data=training_data,
        evaluation_data=evaluation_data,
        model_path=candidate_path,
        metrics_path=project_root / "reports" / "candidate_metrics.json",
        model_params=params["model"],
        seed=int(params["data"]["seed"]),
        run_name="retraining-candidate",
    )
    return evaluate_and_promote(
        project_root=project_root,
        candidate_path=candidate_path,
        training_data=training_data,
        evaluation_data=evaluation_data,
        params=params,
    )


def evaluate_and_promote(
    project_root: Path,
    candidate_path: Path,
    training_data: pd.DataFrame,
    evaluation_data: pd.DataFrame,
    params: dict[str, Any],
) -> dict[str, Any]:
    model_dir = project_root / "models"
    model = joblib.load(candidate_path)
    current_model, current_manifest = load_approved_model(model_dir)
    current_metrics = evaluate_model(current_model, evaluation_data)
    candidate_metrics = evaluate_model(model, evaluation_data)
    promotion_params = params["promotion"]
    maximum_mae = float(promotion_params["max_acceptable_mae"])
    relative_tolerance = float(promotion_params["max_relative_mae_increase"])
    relative_limit = current_metrics["mae"] * (1 + relative_tolerance)
    passed_absolute = candidate_metrics["mae"] <= maximum_mae
    passed_comparison = candidate_metrics["mae"] <= relative_limit
    promoted = passed_absolute and passed_comparison

    candidate_version = f"model-{uuid4().hex[:8]}"
    if promoted:
        version_dir = model_dir / "versions" / candidate_version
        version_dir.mkdir(parents=True, exist_ok=False)
        promoted_path = version_dir / "model.joblib"
        shutil.copy2(candidate_path, promoted_path)
        reference_path = version_dir / "reference.csv"
        training_data[FEATURE_COLUMNS].to_csv(reference_path, index=False)
        manifest = {
            "version": candidate_version,
            "model_path": f"versions/{candidate_version}/model.joblib",
            "reference_path": f"versions/{candidate_version}/reference.csv",
            "metrics": candidate_metrics,
            "evaluation": "data/processed/concept_evaluation.csv",
        }
        _write_json_atomic(model_dir / "approved.json", manifest)
        logger.info("Promoted candidate %s", candidate_version)
    else:
        manifest = current_manifest
        logger.info("Rejected candidate: promotion thresholds were not met")

    decision = {
        "timestamp": datetime.now(UTC).isoformat(),
        "candidate_version": candidate_version,
        "approved_version_before": current_manifest["version"],
        "approved_version_after": manifest["version"],
        "promoted": promoted,
        "candidate_metrics": candidate_metrics,
        "current_metrics": current_metrics,
        "thresholds": {
            "max_acceptable_mae": maximum_mae,
            "max_relative_mae_increase": relative_tolerance,
        },
        "passed_absolute_mae": passed_absolute,
        "passed_current_model_comparison": passed_comparison,
    }
    audit_path = project_root / "reports" / "promotion_audit.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("a", encoding="utf-8") as audit_file:
        audit_file.write(json.dumps(decision, sort_keys=True) + "\n")
    return decision


def evaluate_monitoring_performance(
    model: Any,
    labelled_batch: pd.DataFrame,
    baseline_metrics: dict[str, float],
    mae_multiplier: float,
) -> dict[str, Any] | None:
    if TARGET_COLUMN not in labelled_batch:
        return None
    metrics = evaluate_model(model, labelled_batch)
    degraded = metrics["mae"] > baseline_metrics["mae"] * mae_multiplier
    return {
        **metrics,
        "performance_degraded": degraded,
        "concept_drift_suspected": degraded,
        "note": (
            "A labelled performance drop is evidence of degradation, not proof "
            "of concept drift."
        ),
    }
