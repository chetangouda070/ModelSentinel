import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from modelsentinel.service import ModelService


def test_monitor_requests_do_not_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    active = 0
    most_active = 0

    def fake_monitor(batch: pd.DataFrame, report_name: str) -> dict[str, str]:
        nonlocal active, most_active
        active += 1
        most_active = max(most_active, active)
        time.sleep(0.05)
        active -= 1
        return {"report": report_name}

    service = ModelService(tmp_path, {})
    monkeypatch.setattr(service, "_monitor", fake_monitor)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: service.monitor(pd.DataFrame()), range(4)))

    assert most_active == 1
