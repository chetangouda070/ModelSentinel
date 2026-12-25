# ModelSentinel

ModelSentinel is a local MLOps demo for monitoring housing-model input drift,
measuring labelled model performance, and promoting retrained candidates only
after a separate quality check. It uses no cloud service.

## What the inspected source contains

The source `housing.csv` was inspected before use. It has only 10 rows and these
six columns:

| Column | Role |
| --- | --- |
| `area` | Numeric input |
| `bedrooms` | Numeric input |
| `bathrooms` | Numeric input |
| `location` | Categorical input (`Suburb`, `Urban`, `Rural`, `Luxury`) |
| `age` | Numeric input |
| `price` | Label / prediction target |

The legacy training script fits preprocessing before its train/test split and
creates `price / area` as a feature, which leaks the target. Its saved pipeline
does not match the model used for the reported metrics. ModelSentinel therefore
uses the inspected CSV only as a schema and smoke-test fixture; it does not load
the old pickle or claim its scores.

Because 10 examples cannot support meaningful drift statistics or reliable
quality comparisons, the local demo generates separate, deterministic,
clearly-labelled synthetic train, reference, evaluation, feature-drift, and
concept-shift datasets. Synthetic metrics demonstrate the workflow only; they
are not real-market performance claims. The generator uses the six observed
columns and records its seed and source in `data/processed/manifest.json`.

## Architecture

- `modelsentinel/data.py` validates the observed schema and prepares isolated
  reproducible partitions. Training and reference rows are separate; the
  evaluation labels are never used to fit a model.
- `modelsentinel/training.py` fits imputation, scaling, and one-hot encoding
  inside a scikit-learn pipeline, logs parameters/metrics/artifacts to local
  MLflow, and reports held-out MAE, RMSE, and R².
- `modelsentinel/drift.py` uses Evidently to compare incoming feature
  distributions with the approved model's reference dataset and writes an HTML
  report plus a per-feature JSON summary.
- `modelsentinel/lifecycle.py` measures performance only when labels are
  available. It trains candidates separately, compares the current and
  candidate models on the same held-out labelled evaluation data, checks
  absolute and relative MAE thresholds, and records every promotion decision.
- `modelsentinel/api.py` serves prediction, monitoring, model health, and
  Prometheus metrics. Drift by itself never claims model-quality degradation.
- `dvc.yaml` reproduces the data-preparation, baseline-training, drift-report,
  and labelled-performance stages. DVC uses a local filesystem remote.
- Docker Compose runs the API, MLflow, Prometheus, and Grafana locally.

## Setup

Requirements: Python 3.12+, Git, and Docker Desktop/Compose.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

The repository includes DVC configuration for a local sibling storage folder.
Recreate all data and the baseline model with:

```powershell
dvc repro
```

DVC's generated data/models are local artifacts; the checked-in 10-row source
CSV is enough to reproduce them. `dvc push` writes to the configured local
remote, not to a cloud bucket.

## Run the full local stack

```powershell
docker compose up --build -d
docker compose ps
```

The API container bootstraps generated data and an approved baseline model if
they do not already exist. Open:

- API docs: <http://localhost:8100/docs>
- API health: <http://localhost:8100/health>
- MLflow: <http://localhost:5001>
- Prometheus: <http://localhost:9091>
- Grafana: <http://localhost:3001> (`admin` / `modelsentinel`)
- API metrics: <http://localhost:8100/metrics>

The ports are bound to localhost. Grafana credentials are demo-only; do not
expose this stack publicly.

## Demonstration

1. Check the baseline model:

   ```powershell
   curl.exe http://localhost:8100/health
   ```

2. Make a prediction:

   ```powershell
   curl.exe -X POST http://127.0.0.1:8100/predict `
     -H "Content-Type: application/json" `
     --data-binary "@examples\prediction.json"
   ```

3. Generate the prepared batches if needed:

   ```powershell
   python -m modelsentinel.cli prepare
   ```

4. Send unlabelled feature-drift data. This should return changed feature names
   and a readable report path; without labels, it must not claim performance
   loss or promote a model.

   ```powershell
   python scripts\post_batch.py feature_drift
   ```

5. Send the labelled concept-shift batch. The API measures actual MAE/RMSE/R².
   If configured conditions trigger retraining, it fits a candidate on this
   batch and evaluates it on separate labelled `concept_evaluation.csv` data.
   The approved-model pointer changes only if both promotion thresholds pass.

   ```powershell
   python scripts\post_batch.py concept_drift
   ```

6. Inspect:

   ```powershell
   Get-Content .\reports\live\drift_summary.json
   Get-Content .\reports\promotion_audit.jsonl
   ```

   Browse MLflow runs and the Grafana dashboard for experiment metrics,
   prediction latency, drift alerts, and promotion decisions.

For an offline end-to-end run without Docker:

```powershell
python -m modelsentinel.cli demo
```

## Configuration and promotion

`params.yaml` controls the random seed, generated partition sizes, model
parameters, drift-share trigger, labelled performance multiplier, minimum
labelled retraining rows, and promotion thresholds.

A candidate must satisfy both:

- `candidate MAE <= max_acceptable_mae`
- `candidate MAE <= current-model MAE * (1 + max_relative_mae_increase)`

Both models are scored on the same held-out evaluation batch. A failed
candidate leaves the approved model unchanged. Feature drift alone can
recommend retraining, but an unlabelled batch cannot train/evaluate a candidate;
the monitor returns a reason instead. A labelled performance drop is reported
as degradation and only *suspected* concept drift, not proof of its cause.

## Tests and CI

```powershell
python -m ruff check .
python -m pytest -q
dvc repro
docker compose build
```

Tests cover schema validation, deterministic partitioning, Evidently drift
reports, MLflow-backed training, API predictions/monitoring, and both accepted
and rejected promotion decisions. GitHub Actions runs lint, tests, DVC
reproduction, and Docker builds.

## Screenshots to capture

- MLflow run comparison with evaluation MAE/RMSE/R².
- Evidently HTML report naming drifted features.
- Grafana after prediction requests and drift monitoring.
- Promotion audit JSONL showing a candidate accepted or rejected.

## Limitations

- The original labeled dataset contains 10 rows; the generated datasets are
  synthetic and unsuitable for real pricing decisions.
- A production deployment needs larger representative labelled training and
  evaluation data, business-approved thresholds, access control, and durable
  artifact storage.
- Concept drift cannot be established from feature drift alone; labelled
  outcomes are required to measure performance changes.
- Local MLflow/DVC storage is for learning and reproducible local runs, not
  multi-user production operation.
