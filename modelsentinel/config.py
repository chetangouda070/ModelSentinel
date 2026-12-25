import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_params(path: Path | None = None) -> dict[str, Any]:
    params_path = path or PROJECT_ROOT / "params.yaml"
    with params_path.open(encoding="utf-8") as params_file:
        params = yaml.safe_load(params_file)
    if not isinstance(params, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {params_path}")
    return params


def tracking_uri() -> str:
    default_path = (PROJECT_ROOT / "mlflow.db").as_posix()
    return os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{default_path}")
