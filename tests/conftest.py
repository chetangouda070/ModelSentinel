import shutil
from pathlib import Path

import pytest

from modelsentinel.config import load_params
from modelsentinel.data import prepare_datasets
from modelsentinel.lifecycle import train_baseline

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def prepared_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "data" / "raw").mkdir(parents=True)
    shutil.copyfile(
        PROJECT_ROOT / "data" / "raw" / "housing.csv",
        tmp_path / "data" / "raw" / "housing.csv",
    )
    shutil.copyfile(PROJECT_ROOT / "params.yaml", tmp_path / "params.yaml")
    tracking_db = (tmp_path / "mlflow.db").as_posix()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tracking_db}")
    params = load_params(tmp_path / "params.yaml")
    prepare_datasets(
        tmp_path / "data" / "raw" / "housing.csv",
        tmp_path / "data" / "processed",
        params["data"],
    )
    train_baseline(tmp_path, params)
    return tmp_path
