import json
from pathlib import Path
from typing import Any

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from modelsentinel.data import FEATURE_COLUMNS


def _extract_feature_drift(report_data: dict[str, Any]) -> dict[str, bool]:
    for metric in report_data.get("metrics", []):
        if metric.get("metric") != "DataDriftTable":
            continue
        drift_by_columns = metric.get("result", {}).get("drift_by_columns", {})
        return {
            str(name): bool(result.get("drift_detected", False))
            for name, result in drift_by_columns.items()
        }
    raise ValueError("Evidently report did not include a DataDriftTable result")


def create_drift_report(
    reference: pd.DataFrame,
    incoming: pd.DataFrame,
    output_dir: Path,
    drift_share_threshold: float,
) -> dict[str, Any]:
    missing_reference = set(FEATURE_COLUMNS) - set(reference.columns)
    missing_incoming = set(FEATURE_COLUMNS) - set(incoming.columns)
    if missing_reference or missing_incoming:
        raise ValueError(
            f"Missing required features: reference={sorted(missing_reference)}, "
            f"incoming={sorted(missing_incoming)}"
        )
    if len(reference) < 30 or len(incoming) < 30:
        raise ValueError("At least 30 rows are required for a drift comparison")
    if not 0 <= drift_share_threshold <= 1:
        raise ValueError("Drift share threshold must be between zero and one")

    reference_features = reference[FEATURE_COLUMNS].copy()
    incoming_features = incoming[FEATURE_COLUMNS].copy()
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_features, current_data=incoming_features)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "drift_report.html"
    report.save_html(str(report_path))
    feature_results = _extract_feature_drift(report.as_dict())
    changed_features = sorted(
        name for name, detected in feature_results.items() if detected
    )
    drift_share = len(changed_features) / len(FEATURE_COLUMNS)
    summary = {
        "data_drift_detected": drift_share >= drift_share_threshold,
        "changed_features": changed_features,
        "feature_drift": feature_results,
        "drift_share": drift_share,
        "threshold": drift_share_threshold,
        "reference_rows": len(reference_features),
        "incoming_rows": len(incoming_features),
        "report_path": str(report_path),
    }
    (output_dir / "drift_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
