"""Token-based cost estimation shared by routing and evaluation code."""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings


@dataclass(frozen=True, slots=True)
class CostEstimate:
    prompt_usd: float
    completion_usd: float

    @property
    def total_usd(self) -> float:
        return self.prompt_usd + self.completion_usd


def estimate_api_cost(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    settings: Settings,
) -> CostEstimate:
    """Estimate the 70B API cost for one request.

    The counterfactual baseline (what the request *would* have cost on the 70B
    API) uses the same function, which keeps savings arithmetic honest when
    input/output token prices differ.
    """

    prompt_tokens = max(0, int(prompt_tokens))
    completion_tokens = max(0, int(completion_tokens))
    return CostEstimate(
        prompt_usd=prompt_tokens / 1_000_000 * settings.api_input_cost_per_1m_usd,
        completion_usd=(
            completion_tokens / 1_000_000 * settings.api_output_cost_per_1m_usd
        ),
    )
