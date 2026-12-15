from __future__ import annotations

import pytest

from router.router import Router


def test_low_score_routes_local() -> None:
    decision = Router(threshold=0.55).decide(0.2)
    assert decision.route == "local"
    assert decision.reason == "low_complexity"
    assert decision.would_route is None


def test_threshold_is_inclusive_for_api() -> None:
    decision = Router(threshold=0.55).decide(0.55)
    assert decision.route == "api"
    assert decision.reason == "high_complexity"


def test_shadow_mode_always_executes_local() -> None:
    decision = Router(threshold=0.55, shadow_mode=True).decide(0.9)
    assert decision.route == "local"
    assert decision.shadow is True
    assert decision.would_route == "api"
    assert decision.reason == "shadow_high_complexity"


def test_local_disabled() -> None:
    decision = Router(threshold=0.55, local_enabled=False).decide(0.1)
    assert decision.route == "api"
    assert decision.reason == "local_disabled"
    assert decision.would_route == "local"


def test_threshold_validation() -> None:
    with pytest.raises(ValueError):
        Router(threshold=1.5)
