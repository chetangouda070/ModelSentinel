import sys
from pathlib import Path

import pytest

from modelsentinel import cli


def test_default_batch_is_resolved_from_the_project_root(
    prepared_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received: list[Path] = []
    monkeypatch.setattr(cli, "drift", lambda _root, _params, p: received.append(p))
    monkeypatch.setattr(sys, "argv", ["cli", "drift", "--root", str(prepared_project)])

    cli.main()

    expected = prepared_project / "data" / "processed" / "feature_drift.csv"
    assert received == [expected.resolve()]
