from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from modelsentinel.api import create_app


def test_prediction_and_unlabelled_drift_monitor(
    prepared_project: Path,
) -> None:
    client = TestClient(create_app(prepared_project))
    prediction = client.post(
        "/predict",
        json={
            "area": 1500,
            "bedrooms": 3,
            "bathrooms": 2,
            "location": "Urban",
            "age": 5,
        },
    )
    assert prediction.status_code == 200
    assert prediction.json()["predicted_price"] > 0
    assert prediction.json()["model_version"] == "baseline"

    feature_batch = pd.read_csv(
        prepared_project / "data" / "processed" / "feature_drift.csv"
    )
    monitor = client.post(
        "/monitor", json={"records": feature_batch.to_dict("records")}
    )
    assert monitor.status_code == 200
    assert monitor.json()["data_drift"]["data_drift_detected"]
    assert monitor.json()["performance"] is None
    assert not monitor.json()["retraining_triggered"]
    assert "labelled rows" in monitor.json()["retraining_block_reason"]

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_version"] == "baseline"
