"""Routing policy: turn a complexity score into a provider decision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RouteName = Literal["local", "api"]


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """The routing outcome plus enough context to explain it in logs."""

    route: RouteName
    reason: str
    score: float
    threshold: float
    shadow: bool = False
    would_route: RouteName | None = None

    @property
    def fallback_eligible(self) -> bool:
        return self.route == "local"


class Router:
    """Threshold router with optional shadow evaluation and local disable."""

    def __init__(
        self,
        *,
        threshold: float = 0.55,
        local_enabled: bool = True,
        shadow_mode: bool = False,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.threshold = threshold
        self.local_enabled = local_enabled
        self.shadow_mode = shadow_mode

    @classmethod
    def from_settings(cls, settings: object) -> Router:
        return cls(
            threshold=settings.threshold,  # type: ignore[attr-defined]
            local_enabled=settings.local_enabled,  # type: ignore[attr-defined]
            shadow_mode=settings.shadow_mode,  # type: ignore[attr-defined]
        )

    def decide(self, score: float) -> RouteDecision:
        """Route ``score >= threshold`` to the 70B API, everything else local.

        Shadow mode always executes locally while recording the route the
        production policy *would* have selected in ``would_route``.
        """

        score = max(0.0, min(1.0, float(score)))
        preferred: RouteName = "api" if score >= self.threshold else "local"

        if not self.local_enabled:
            return RouteDecision(
                route="api",
                reason="local_disabled",
                score=score,
                threshold=self.threshold,
                would_route=preferred,
            )

        if self.shadow_mode:
            return RouteDecision(
                route="local",
                reason=(
                    "shadow_high_complexity"
                    if preferred == "api"
                    else "shadow_low_complexity"
                ),
                score=score,
                threshold=self.threshold,
                shadow=True,
                would_route=preferred,
            )

        return RouteDecision(
            route=preferred,
            reason="high_complexity" if preferred == "api" else "low_complexity",
            score=score,
            threshold=self.threshold,
        )
