import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from modelsentinel.config import PROJECT_ROOT, load_params
from modelsentinel.data import prepare_datasets
from modelsentinel.drift import create_drift_report
from modelsentinel.lifecycle import (
    evaluate_monitoring_performance,
    load_approved_model,
    run_candidate,
    train_baseline,
)

logger = logging.getLogger(__name__)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def prepare(project_root: Path, params: dict[str, Any]) -> None:
    paths = prepare_datasets(
        project_root / "data" / "raw" / "housing.csv",
        project_root / "data" / "processed",
        params["data"],
    )
    logger.info("Prepared datasets: %s", ", ".join(sorted(paths)))


def train(project_root: Path, params: dict[str, Any]) -> dict[str, Any]:
    manifest = train_baseline(project_root, params)
    logger.info("Approved baseline model %s", manifest["version"])
    return manifest


def drift(
    project_root: Path, params: dict[str, Any], batch_path: Path
) -> dict[str, Any]:
    _, manifest = load_approved_model(project_root / "models")
    reference_path = project_root / "models" / manifest["reference_path"]
    result = create_drift_report(
        reference=pd.read_csv(reference_path),
        incoming=pd.read_csv(batch_path),
        output_dir=project_root / "reports" / "data_drift",
        drift_share_threshold=float(params["monitoring"]["drift_share_threshold"]),
    )
    logger.info(
        "Data drift=%s, changed features=%s",
        result["data_drift_detected"],
        result["changed_features"],
    )
    return result


def evaluate_batch(
    project_root: Path,
    params: dict[str, Any],
    batch_path: Path,
) -> dict[str, Any]:
    model, manifest = load_approved_model(project_root / "models")
    batch = pd.read_csv(batch_path)
    result = evaluate_monitoring_performance(
        model,
        batch,
        manifest["metrics"],
        float(params["monitoring"]["performance_mae_multiplier"]),
    )
    if result is None:
        result = {
            "performance_degraded": None,
            "concept_drift_suspected": None,
            "note": (
                "The incoming batch is unlabelled; model quality cannot be measured."
            ),
        }
    _write_json(project_root / "reports" / "monitoring_performance.json", result)
    logger.info("Monitoring performance: %s", result)
    return result


def candidate(project_root: Path, params: dict[str, Any]) -> dict[str, Any]:
    training_data = pd.read_csv(
        project_root / "data" / "processed" / "concept_drift.csv"
    )
    evaluation_data = pd.read_csv(
        project_root / "data" / "processed" / "concept_evaluation.csv"
    )
    result = run_candidate(project_root, training_data, evaluation_data, params)
    _write_json(project_root / "reports" / "promotion_result.json", result)
    logger.info("Candidate promotion result: %s", result)
    return result


def bootstrap(project_root: Path, params: dict[str, Any]) -> None:
    processed = project_root / "data" / "processed"
    if not (processed / "train.csv").is_file():
        prepare(project_root, params)
    if not (project_root / "models" / "approved.json").is_file():
        train(project_root, params)


def run_demo(project_root: Path, params: dict[str, Any]) -> None:
    prepare(project_root, params)
    train(project_root, params)
    drift(
        project_root, params, project_root / "data" / "processed" / "feature_drift.csv"
    )
    evaluate_batch(
        project_root, params, project_root / "data" / "processed" / "concept_drift.csv"
    )
    candidate(project_root, params)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run ModelSentinel local workflows")
    parser.add_argument(
        "command",
        choices=[
            "prepare",
            "train",
            "drift",
            "evaluate-batch",
            "candidate",
            "bootstrap",
            "demo",
        ],
    )
    parser.add_argument(
        "--batch",
        type=Path,
        help="Batch CSV (default: feature_drift.csv inside the project root)",
    )
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    project_root = args.root.resolve()
    params = load_params(project_root / "params.yaml")
    batch_path = args.batch or (
        project_root / "data" / "processed" / "feature_drift.csv"
    )

    commands = {
        "prepare": lambda: prepare(project_root, params),
        "train": lambda: train(project_root, params),
        "drift": lambda: drift(project_root, params, batch_path),
        "evaluate-batch": lambda: evaluate_batch(project_root, params, batch_path),
        "candidate": lambda: candidate(project_root, params),
        "bootstrap": lambda: bootstrap(project_root, params),
        "demo": lambda: run_demo(project_root, params),
    }
    commands[args.command]()


if __name__ == "__main__":
    main()
