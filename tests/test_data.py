from pathlib import Path

import pandas as pd
import pytest

from modelsentinel.config import load_params
from modelsentinel.data import (
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    load_housing_data,
    prepare_datasets,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_source_schema_matches_inspected_housing_data() -> None:
    frame = load_housing_data(PROJECT_ROOT / "data" / "raw" / "housing.csv")

    assert len(frame) == 10
    assert list(frame.columns) == EXPECTED_COLUMNS
    assert FEATURE_COLUMNS == ["area", "bedrooms", "bathrooms", "location", "age"]
    assert frame["location"].nunique() == 4


def test_data_validation_rejects_unexpected_columns(tmp_path: Path) -> None:
    bad_csv = tmp_path / "unexpected.csv"
    pd.DataFrame(
        [
            {
                "area": 10,
                "bedrooms": 1,
                "bathrooms": 1,
                "location": "Urban",
                "age": 1,
                "price": 100,
                "id": 4,
            }
        ]
    ).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="Expected columns"):
        load_housing_data(bad_csv)


def test_prepared_partitions_are_reproducible_and_separate(tmp_path: Path) -> None:
    source = PROJECT_ROOT / "data" / "raw" / "housing.csv"
    params = load_params()["data"]
    first = prepare_datasets(source, tmp_path / "first", params)
    second = prepare_datasets(source, tmp_path / "second", params)

    train = pd.read_csv(first["train"])
    reference = pd.read_csv(first["reference"])
    evaluation = pd.read_csv(first["evaluation"])
    feature_batch = pd.read_csv(first["feature_drift"])
    assert train.equals(pd.read_csv(second["train"]))
    assert list(reference.columns) == FEATURE_COLUMNS
    assert "price" not in feature_batch.columns
    assert "price" in evaluation.columns
    assert not train.equals(evaluation)
    assert not train.equals(reference)
