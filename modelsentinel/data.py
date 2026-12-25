import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["area", "bedrooms", "bathrooms", "location", "age"]
TARGET_COLUMN = "price"
EXPECTED_COLUMNS = [*FEATURE_COLUMNS, TARGET_COLUMN]
NUMERIC_COLUMNS = ["area", "bedrooms", "bathrooms", "age"]


def load_housing_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Housing data was not found: {path}")
    frame = pd.read_csv(path)
    if list(frame.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Expected columns {EXPECTED_COLUMNS}, received {list(frame.columns)}"
        )
    if frame.empty:
        raise ValueError("Housing data must contain at least one row")
    if frame.isna().any().any():
        raise ValueError("Housing data contains missing values")
    if frame.duplicated().any():
        raise ValueError("Housing data contains duplicate rows")

    for column in [*NUMERIC_COLUMNS, TARGET_COLUMN]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if not np.isfinite(frame[[*NUMERIC_COLUMNS, TARGET_COLUMN]].to_numpy()).all():
        raise ValueError("Housing numeric values must be finite")
    if (frame["area"] <= 0).any() or (frame[TARGET_COLUMN] <= 0).any():
        raise ValueError("Area and price must be greater than zero")
    if (frame[["bedrooms", "bathrooms", "age"]] < 0).any().any():
        raise ValueError("Bedrooms, bathrooms, and age cannot be negative")
    if (frame["location"].astype(str).str.strip() == "").any():
        raise ValueError("Location must not be empty")
    frame["location"] = frame["location"].astype(str)
    return frame


def _sample_features(
    source: pd.DataFrame,
    rows: int,
    seed: int,
    feature_shift: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    features: dict[str, Any] = {}
    for column in NUMERIC_COLUMNS:
        observed = source[column].to_numpy(dtype=float)
        lower = int(np.floor(observed.min()))
        upper = int(np.ceil(observed.max()))
        if feature_shift and column == "area":
            lower = lower + max(1, (upper - lower) // 2)
        features[column] = rng.integers(lower, upper + 1, size=rows)

    categories, counts = np.unique(source["location"].to_numpy(), return_counts=True)
    probabilities = counts / counts.sum()
    if feature_shift:
        shift = np.full(len(categories), 0.05)
        luxury_index = np.flatnonzero(categories == "Luxury")
        shift[luxury_index[0] if len(luxury_index) else int(np.argmax(counts))] = 0.8
        probabilities = shift / shift.sum()
    features["location"] = rng.choice(categories, size=rows, p=probabilities)
    return pd.DataFrame(features, columns=FEATURE_COLUMNS)


def _add_synthetic_price(
    features: pd.DataFrame, seed: int, concept_shift: bool = False
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if concept_shift:
        location_premium = {
            "Rural": 5_000,
            "Suburb": 18_000,
            "Urban": 25_000,
            "Luxury": 45_000,
        }
        price = (
            40_000
            + features["area"] * 185
            + features["bedrooms"] * 7_000
            + features["bathrooms"] * 5_000
            - features["age"] * 2_000
        )
    else:
        location_premium = {
            "Rural": -12_000,
            "Suburb": 0,
            "Urban": 22_000,
            "Luxury": 65_000,
        }
        price = (
            35_000
            + features["area"] * 145
            + features["bedrooms"] * 14_000
            + features["bathrooms"] * 9_000
            - features["age"] * 850
        )
    price = price + features["location"].map(location_premium)
    price = price + rng.normal(0, 6_000, size=len(features))
    result = features.copy()
    result[TARGET_COLUMN] = price.clip(lower=30_000).round(2)
    return result[EXPECTED_COLUMNS]


def prepare_datasets(
    raw_path: Path, output_dir: Path, data_params: dict[str, Any]
) -> dict[str, Path]:
    source = load_housing_data(raw_path)
    seed = int(data_params["seed"])
    row_count = int(data_params["train_rows"])
    reference_count = int(data_params["reference_rows"])
    evaluation_count = int(data_params["evaluation_rows"])
    monitoring_count = int(data_params["monitoring_rows"])
    if min(row_count, reference_count, evaluation_count, monitoring_count) < 30:
        raise ValueError("Each generated partition must contain at least 30 rows")

    output_dir.mkdir(parents=True, exist_ok=True)
    partitions = {
        "train": _add_synthetic_price(
            _sample_features(source, row_count, seed), seed + 100
        ),
        "reference": _sample_features(source, reference_count, seed + 1),
        "evaluation": _add_synthetic_price(
            _sample_features(source, evaluation_count, seed + 2), seed + 102
        ),
        "feature_drift": _sample_features(
            source, monitoring_count, seed + 3, feature_shift=True
        ),
        "concept_drift": _add_synthetic_price(
            _sample_features(source, monitoring_count, seed + 4),
            seed + 104,
            concept_shift=True,
        ),
        "concept_evaluation": _add_synthetic_price(
            _sample_features(source, evaluation_count, seed + 5),
            seed + 105,
            concept_shift=True,
        ),
    }

    paths: dict[str, Path] = {}
    for name, frame in partitions.items():
        path = output_dir / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths[name] = path

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source_rows": len(source),
                "source_columns": EXPECTED_COLUMNS,
                "synthetic_rows": {
                    name: len(frame) for name, frame in partitions.items()
                },
                "seed": seed,
                "synthetic_data_notice": (
                    "Generated demo data; model metrics are not real-market claims."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    paths["manifest"] = manifest_path
    return paths
