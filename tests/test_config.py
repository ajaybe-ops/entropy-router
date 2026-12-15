from __future__ import annotations

from pathlib import Path

import pytest

from router.config import Settings


def test_threshold_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ROUTER_THRESHOLD", "0.61")
    monkeypatch.setenv("ROUTER_DB_PATH", str(tmp_path / "db.sqlite"))
    settings = Settings(_env_file=None)
    assert settings.threshold == 0.61
    assert settings.db_path == tmp_path / "db.sqlite"


def test_weights_must_sum_to_one() -> None:
    with pytest.raises(ValueError):
        Settings(_env_file=None, weight_entropy=0.5, weight_length=0.5, weight_cues=0.5)
