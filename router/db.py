"""SQLite routing ledger.

Every request writes one row containing the routing decision, complexity
signals, actual token usage, latency and cost.  The ledger is intentionally
free of prompt/response text: it is enough to tune unit economics without
retaining user content.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS routing_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    route TEXT NOT NULL,
    decision TEXT NOT NULL,
    would_route TEXT,
    model_requested TEXT,
    model_used TEXT,
    complexity_score REAL NOT NULL DEFAULT 0,
    entropy REAL NOT NULL DEFAULT 0,
    tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_hits INTEGER NOT NULL DEFAULT 0,
    simple_hits INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL,
    escalated INTEGER NOT NULL DEFAULT 0,
    shadow INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL NOT NULL DEFAULT 0,
    baseline_cost_usd REAL NOT NULL DEFAULT 0,
    estimated_saved_usd REAL NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'success',
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_routing_logs_created_at
    ON routing_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_routing_logs_route
    ON routing_logs(route);
CREATE INDEX IF NOT EXISTS idx_routing_logs_reason
    ON routing_logs(reason);
"""


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass(slots=True)
class RoutingLog:
    request_id: str
    route: str
    decision: str
    reason: str
    complexity_score: float
    entropy: float
    tokens: int
    reasoning_hits: int
    simple_hits: int
    latency_ms: int
    model_requested: str | None = None
    model_used: str | None = None
    would_route: str | None = None
    escalated: bool = False
    shadow: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    estimated_saved_usd: float = 0.0
    status: str = "success"
    error: str | None = None
    created_at: str = field(default_factory=utc_now_iso)


class RequestLogger:
    """Thread-safe async facade over a single SQLite connection."""

    def __init__(self, path: str | Path = "data/router.db") -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None

    async def initialize(self) -> None:
        await asyncio.to_thread(self._initialize_sync)

    def _initialize_sync(self) -> None:
        if self.path != ":memory:":
            Path(self.path).expanduser().resolve().parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        connection = sqlite3.connect(
            self.path,
            timeout=10.0,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        if self.path != ":memory:":
            connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
        connection.executescript(_SCHEMA)
        connection.commit()

        with self._lock:
            self._connection = connection

    def _require_connection(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError("RequestLogger.initialize() has not been called")
        return self._connection

    async def log(self, entry: RoutingLog) -> None:
        await asyncio.to_thread(self._log_sync, entry)

    def _log_sync(self, entry: RoutingLog) -> None:
        data = asdict(entry)
        columns = ", ".join(data)
        placeholders = ", ".join(f":{name}" for name in data)
        values = {
            **data,
            "escalated": int(entry.escalated),
            "shadow": int(entry.shadow),
        }
        with self._lock:
            connection = self._require_connection()
            connection.execute(
                f"INSERT INTO routing_logs ({columns}) VALUES ({placeholders})",
                values,
            )
            connection.commit()

    async def stats(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._stats_sync)

    def _stats_sync(self) -> dict[str, Any]:
        with self._lock:
            connection = self._require_connection()
            row = connection.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    COALESCE(SUM(CASE WHEN route = 'local' THEN 1 ELSE 0 END), 0)
                        AS routed_local,
                    COALESCE(SUM(CASE WHEN route = 'api' THEN 1 ELSE 0 END), 0)
                        AS routed_api,
                    COALESCE(SUM(estimated_cost_usd), 0) AS estimated_spend_usd,
                    COALESCE(SUM(baseline_cost_usd), 0) AS baseline_cost_usd,
                    COALESCE(SUM(estimated_saved_usd), 0) AS estimated_cost_saved_usd,
                    COALESCE(SUM(CASE WHEN escalated = 1 THEN 1 ELSE 0 END), 0)
                        AS escalations,
                    COALESCE(SUM(CASE WHEN shadow = 1 THEN 1 ELSE 0 END), 0)
                        AS shadow_requests,
                    COALESCE(SUM(CASE WHEN status != 'success' THEN 1 ELSE 0 END), 0)
                        AS error_count,
                    COALESCE(AVG(CASE WHEN status = 'success' THEN latency_ms END), 0)
                        AS avg_latency_ms
                FROM routing_logs
                """
            ).fetchone()

            reason_rows = connection.execute(
                """
                SELECT reason, COUNT(*) AS count
                FROM routing_logs
                GROUP BY reason
                ORDER BY count DESC, reason ASC
                """
            ).fetchall()

        total = int(row["total_requests"] or 0)
        local = int(row["routed_local"] or 0)
        api = int(row["routed_api"] or 0)
        local_pct = round((local / total * 100.0) if total else 0.0, 2)

        return {
            "total_requests": total,
            "routed_local": local,
            "routed_api": api,
            "local_pct": local_pct,
            "estimated_cost_saved_usd": round(
                float(row["estimated_cost_saved_usd"] or 0.0),
                6,
            ),
            "estimated_spend_usd": round(
                float(row["estimated_spend_usd"] or 0.0),
                6,
            ),
            "baseline_cost_usd": round(
                float(row["baseline_cost_usd"] or 0.0),
                6,
            ),
            "escalations": int(row["escalations"] or 0),
            "shadow_requests": int(row["shadow_requests"] or 0),
            "error_count": int(row["error_count"] or 0),
            "avg_latency_ms": round(float(row["avg_latency_ms"] or 0.0), 2),
            "by_reason": {
                str(reason_row["reason"]): int(reason_row["count"])
                for reason_row in reason_rows
            },
        }

    async def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._recent_sync, limit)

    def _recent_sync(self, limit: int) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 100))
        with self._lock:
            connection = self._require_connection()
            rows = connection.execute(
                """
                SELECT request_id, created_at, route, decision, would_route,
                       model_used, complexity_score, reason, escalated,
                       prompt_tokens, completion_tokens, estimated_cost_usd,
                       estimated_saved_usd, latency_ms, status
                FROM routing_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    async def close(self) -> None:
        await asyncio.to_thread(self._close_sync)

    def _close_sync(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
