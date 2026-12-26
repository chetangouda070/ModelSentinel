import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from modelsentinel.config import PROJECT_ROOT, load_params
from modelsentinel.data import FEATURE_COLUMNS, TARGET_COLUMN
from modelsentinel.service import ModelService

logger = logging.getLogger(__name__)
PREDICTIONS = Counter("modelsentinel_predictions_total", "Housing predictions served")
PREDICTION_LATENCY = Histogram(
    "modelsentinel_prediction_latency_seconds", "Housing prediction latency"
)
DRIFT_ALERTS = Counter("modelsentinel_drift_alerts_total", "Detected data drift alerts")
PROMOTIONS = Counter(
    "modelsentinel_promotions_total", "Candidate model promotion decisions", ["result"]
)
# Export both series at zero so Prometheus increase() sees the first decision.
for _result in ("promoted", "rejected"):
    PROMOTIONS.labels(result=_result)


class HousingRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    area: float = Field(gt=0)
    bedrooms: int = Field(ge=0)
    bathrooms: int = Field(ge=0)
    location: str = Field(min_length=1)
    age: float = Field(ge=0)
    price: float | None = Field(default=None, gt=0)


class HousingBatch(BaseModel):
    records: list[HousingRecord] = Field(min_length=30, max_length=2000)


def create_app(project_root: Path = PROJECT_ROOT) -> FastAPI:
    params = load_params(project_root / "params.yaml")
    service = ModelService(project_root, params)
    application = FastAPI(
        title="ModelSentinel",
        description="Local house-price prediction and model monitoring",
        version="1.0.0",
    )

    @application.get("/health")
    def health() -> dict[str, Any]:
        try:
            status = service.model_status()
            return {
                "status": "healthy",
                "model_version": status["version"],
                "metrics": status["metrics"],
            }
        except (FileNotFoundError, ValueError, OSError) as error:
            logger.exception("Approved model is unavailable")
            raise HTTPException(
                status_code=503, detail="Approved model is unavailable"
            ) from error

    @application.get("/model/status")
    def model_status() -> dict[str, Any]:
        try:
            return service.model_status()
        except (FileNotFoundError, ValueError, OSError) as error:
            logger.exception("Could not read the approved model status")
            raise HTTPException(
                status_code=503, detail="Approved model is unavailable"
            ) from error

    @application.post("/predict")
    def predict(record: HousingRecord) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            features = pd.DataFrame(
                [{column: getattr(record, column) for column in FEATURE_COLUMNS}]
            )
            values, version = service.predict(features)
            PREDICTIONS.inc()
            return {
                "predicted_price": round(values[0], 2),
                "model_version": version,
            }
        except (FileNotFoundError, ValueError, OSError) as error:
            logger.exception("Prediction failed")
            raise HTTPException(
                status_code=503, detail="Prediction model is unavailable"
            ) from error
        finally:
            PREDICTION_LATENCY.observe(time.perf_counter() - started)

    @application.post("/monitor")
    def monitor(batch: HousingBatch) -> dict[str, Any]:
        rows = [record.model_dump(exclude_none=True) for record in batch.records]
        frame = pd.DataFrame(rows)
        labelled = TARGET_COLUMN in frame.columns
        if labelled and frame[TARGET_COLUMN].isna().any():
            raise HTTPException(
                status_code=422,
                detail=(
                    "Either include price for every record or omit it for every record"
                ),
            )
        try:
            result = service.monitor(frame)
            if result["data_drift"]["data_drift_detected"]:
                DRIFT_ALERTS.inc()
            if result["retraining_result"] is not None:
                PROMOTIONS.labels(
                    result=(
                        "promoted"
                        if result["retraining_result"]["promoted"]
                        else "rejected"
                    )
                ).inc()
            return result
        except OSError as error:
            logger.exception("Monitoring files are unavailable")
            raise HTTPException(
                status_code=503, detail="Monitoring is unavailable"
            ) from error
        except ValueError as error:
            logger.exception("Monitoring batch failed")
            raise HTTPException(status_code=400, detail=str(error)) from error

    @application.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return application


app = create_app()
