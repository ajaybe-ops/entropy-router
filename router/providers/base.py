"""Provider contracts shared by Ollama and OpenAI-compatible 70B APIs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class ProviderError(RuntimeError):
    """A provider failure that can be translated into an OpenAI-style error."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "provider_error",
        status_code: int = 502,
        retryable: bool = False,
        provider: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.retryable = retryable
        self.provider = provider


@dataclass(slots=True)
class ProviderResult:
    """Normalised completion result independent of provider wire format."""

    message: dict[str, Any]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def content(self) -> str:
        content = self.message.get("content")
        return content if isinstance(content, str) else ""

    @property
    def tool_calls(self) -> list[dict[str, Any]] | None:
        tool_calls = self.message.get("tool_calls")
        return tool_calls if isinstance(tool_calls, list) else None


class BaseProvider(ABC):
    """Minimal interface the gateway needs from either provider."""

    name: str

    @property
    @abstractmethod
    def model(self) -> str:
        raise NotImplementedError

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
    ) -> ProviderResult:
        raise NotImplementedError

    async def aclose(self) -> None:  # noqa: B027
        """Release provider resources. Stateless providers may do nothing."""
