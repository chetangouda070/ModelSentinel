from pathlib import Path

import pandas as pd

from modelsentinel.drift import create_drift_report


def test_evidently_report_names_drifted_features(
    prepared_project: Path,
) -> None:
    processed = prepared_project / "data" / "processed"
    result = create_drift_report(
        reference=pd.read_csv(processed / "reference.csv"),
        incoming=pd.read_csv(processed / "feature_drift.csv"),
        output_dir=prepared_project / "reports" / "test_drift",
        drift_share_threshold=0.1,
    )

    assert result["data_drift_detected"]
    assert result["changed_features"]
    assert (prepared_project / "reports" / "test_drift" / "drift_report.html").is_file()
    assert (
        prepared_project / "reports" / "test_drift" / "drift_summary.json"
    ).is_file()
