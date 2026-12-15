from __future__ import annotations

import asyncio
from pathlib import Path

from router.db import RequestLogger, RoutingLog


def _entry(
    request_id: str,
    *,
    route: str,
    cost: float,
    baseline: float,
    saved: float,
    reason: str = "low_complexity",
    status: str = "success",
) -> RoutingLog:
    return RoutingLog(
        request_id=request_id,
        route=route,
        decision=route,
        reason=reason,
        complexity_score=0.2,
        entropy=0.8,
        tokens=12,
        reasoning_hits=0,
        simple_hits=1,
        latency_ms=10,
        model_used="fake",
        prompt_tokens=10,
        completion_tokens=2,
        total_tokens=12,
        estimated_cost_usd=cost,
        baseline_cost_usd=baseline,
        estimated_saved_usd=saved,
        status=status,
    )


def test_stats_and_recent(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = RequestLogger(tmp_path / "router.db")
        await store.initialize()
        await store.log(
            _entry(
                "req-1",
                route="local",
                cost=0.0,
                baseline=0.001,
                saved=0.001,
            )
        )
        await store.log(
            _entry(
                "req-2",
                route="api",
                cost=0.002,
                baseline=0.002,
                saved=0.0,
                reason="high_complexity",
            )
        )
        await store.log(
            _entry(
                "req-3",
                route="api",
                cost=0.0,
                baseline=0.0,
                saved=0.0,
                status="error",
                reason="api_failed",
            )
        )
        stats = await store.stats()
        recent = await store.recent(2)

        assert stats["total_requests"] == 3
        assert stats["routed_local"] == 1
        assert stats["routed_api"] == 2
        assert stats["local_pct"] == 33.33
        assert stats["estimated_cost_saved_usd"] == 0.001
        assert stats["estimated_spend_usd"] == 0.002
        assert stats["escalations"] == 0
        assert stats["error_count"] == 1
        assert stats["by_reason"]["high_complexity"] == 1
        assert [row["request_id"] for row in recent] == ["req-3", "req-2"]
        await store.close()

    asyncio.run(scenario())


def test_empty_stats(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = RequestLogger(tmp_path / "empty.db")
        await store.initialize()
        stats = await store.stats()
        assert stats["total_requests"] == 0
        assert stats["local_pct"] == 0.0
        assert stats["estimated_cost_saved_usd"] == 0.0
        await store.close()

    asyncio.run(scenario())
