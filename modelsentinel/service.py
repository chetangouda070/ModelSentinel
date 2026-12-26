import logging
from pathlib import Path
from threading import Lock
from typing import Any

import pandas as pd

from modelsentinel.data import FEATURE_COLUMNS, TARGET_COLUMN
from modelsentinel.drift import create_drift_report
from modelsentinel.lifecycle import (
    evaluate_monitoring_performance,
    load_approved_model,
    run_candidate,
)

logger = logging.getLogger(__name__)


class ModelService:
    def __init__(self, project_root: Path, params: dict[str, Any]) -> None:
        self.project_root = project_root
        self.params = params
        self.model_dir = project_root / "models"
        self._monitor_lock = Lock()

    def predict(self, features: pd.DataFrame) -> tuple[list[float], str]:
        model, manifest = load_approved_model(self.model_dir)
        predictions = model.predict(features[FEATURE_COLUMNS]).tolist()
        return [float(value) for value in predictions], str(manifest["version"])

    def model_status(self) -> dict[str, Any]:
        _, manifest = load_approved_model(self.model_dir)
        return {
            "version": manifest["version"],
            "metrics": manifest["metrics"],
            "reference_path": manifest["reference_path"],
        }

    def monitor(self, batch: pd.DataFrame, report_name: str = "live") -> dict[str, Any]:
        # Requests run in threads and share the report and candidate file paths.
        with self._monitor_lock:
            return self._monitor(batch, report_name)

    def _monitor(self, batch: pd.DataFrame, report_name: str) -> dict[str, Any]:
        model, manifest = load_approved_model(self.model_dir)
        reference_path = self.model_dir / manifest["reference_path"]
        reference = pd.read_csv(reference_path)
        report = create_drift_report(
            reference=reference,
            incoming=batch,
            output_dir=self.project_root / "reports" / report_name,
            drift_share_threshold=float(
                self.params["monitoring"]["drift_share_threshold"]
            ),
        )

        performance = evaluate_monitoring_performance(
            model,
            batch,
            manifest["metrics"],
            float(self.params["monitoring"]["performance_mae_multiplier"]),
        )
        retraining_recommended = report["data_drift_detected"] or bool(
            performance and performance["performance_degraded"]
        )
        result: dict[str, Any] = {
            "data_drift": report,
            "performance": performance,
            "retraining_recommended": retraining_recommended,
            "retraining_triggered": False,
            "retraining_result": None,
        }

        if not retraining_recommended:
            return result
        if not self.params.get("retraining", {}).get("enabled", False):
            result["retraining_block_reason"] = (
                "retraining is disabled by configuration"
            )
            return result
        if TARGET_COLUMN not in batch:
            result["retraining_block_reason"] = (
                "drift was detected, but labelled rows are required to train and "
                "evaluate"
            )
            return result
        if len(batch) < int(self.params["monitoring"]["min_labeled_rows"]):
            result["retraining_block_reason"] = "not enough labelled rows to retrain"
            return result

        evaluation_path = (
            self.project_root / "data" / "processed" / "concept_evaluation.csv"
        )
        if not evaluation_path.is_file():
            result["retraining_block_reason"] = (
                "held-out candidate evaluation data is missing"
            )
            return result
        evaluation_data = pd.read_csv(evaluation_path)
        result["retraining_result"] = run_candidate(
            project_root=self.project_root,
            training_data=batch,
            evaluation_data=evaluation_data,
            params=self.params,
        )
        result["retraining_triggered"] = True
        logger.info(
            "Retraining candidate completed; promoted=%s",
            result["retraining_result"]["promoted"],
        )
        return result
