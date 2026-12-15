"""OpenAI-compatible client for the 70B API provider."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from ..config import Settings
from .base import BaseProvider, ProviderError, ProviderResult

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class APIProvider(BaseProvider):
    """Generic client for Together / Fireworks / OpenAI chat completions."""

    name = "api"

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._model = settings.api_model
        self._api_key = settings.api_key_value
        self._max_retries = settings.api_max_retries
        self._endpoint = f"{settings.api_base_url.rstrip('/')}/chat/completions"
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(
                settings.api_timeout_seconds,
                connect=settings.api_connect_timeout_seconds,
            ),
            headers={"Content-Type": "application/json"},
        )

    @property
    def model(self) -> str:
        return self._model

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
    ) -> ProviderResult:
        if not self._api_key:
            raise ProviderError(
                "70B API key is not configured (set API_KEY or TOGETHER_API_KEY)",
                code="api_key_missing",
                status_code=503,
                retryable=False,
                provider=self.name,
            )

        payload = {
            key: value
            for key, value in (params or {}).items()
            if key not in {"model", "messages", "stream", "routing"}
            and value is not None
        }
        payload.update(
            {
                "model": self._model,
                "messages": _normalise_messages(messages),
                "stream": False,
            }
        )
        headers = {"Authorization": f"Bearer {self._api_key}"}

        last_error: ProviderError | None = None
        for attempt in range(self._max_retries + 1):
            response: httpx.Response | None = None
            try:
                response = await self._client.post(
                    self._endpoint,
                    json=payload,
                    headers=headers,
                )
            except httpx.TimeoutException as exc:
                last_error = ProviderError(
                    f"70B API timed out after {self._client.timeout.read}s",
                    code="api_timeout",
                    status_code=504,
                    retryable=True,
                    provider=self.name,
                )
                last_error.__cause__ = exc
            except httpx.HTTPError as exc:
                last_error = ProviderError(
                    f"70B API connection failed: {exc}",
                    code="api_connection_error",
                    status_code=503,
                    retryable=True,
                    provider=self.name,
                )
                last_error.__cause__ = exc
            else:
                if response.status_code < 400:
                    return self._parse_response(response)

                detail = _extract_error(response)
                last_error = ProviderError(
                    f"70B API returned HTTP {response.status_code}: {detail}",
                    code="api_rate_limited"
                    if response.status_code == 429
                    else "api_error",
                    status_code=429 if response.status_code == 429 else 502,
                    retryable=response.status_code in _RETRYABLE_STATUS,
                    provider=self.name,
                )
                if response.status_code not in _RETRYABLE_STATUS:
                    raise last_error

            if attempt < self._max_retries and last_error and last_error.retryable:
                delay = _retry_delay(attempt, response)
                logger.warning(
                    "70B API attempt %s/%s failed (%s); retrying in %.2fs",
                    attempt + 1,
                    self._max_retries + 1,
                    last_error.code,
                    delay,
                )
                await asyncio.sleep(delay)
                continue
            break

        assert last_error is not None
        raise last_error

    def _parse_response(self, response: httpx.Response) -> ProviderResult:
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(
                "70B API returned a non-JSON response",
                code="api_invalid_response",
                status_code=502,
                retryable=True,
                provider=self.name,
            ) from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError(
                "70B API response did not contain choices",
                code="api_invalid_response",
                status_code=502,
                retryable=True,
                provider=self.name,
            )

        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ProviderError(
                "70B API response did not contain a message",
                code="api_invalid_response",
                status_code=502,
                retryable=True,
                provider=self.name,
            )

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return ProviderResult(
            message=message,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            prompt_tokens=_as_int(usage.get("prompt_tokens")),
            completion_tokens=_as_int(usage.get("completion_tokens")),
            model=str(data.get("model") or self._model),
            raw=data,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def _retry_delay(attempt: int, response: httpx.Response | None) -> float:
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return min(max(float(retry_after), 0.0), 8.0)
            except ValueError:
                pass
    return min(0.5 * (2**attempt), 4.0)


def _normalise_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {key: value for key, value in message.items() if value is not None}
        for message in messages
    ]


def _as_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _extract_error(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text[:500] or response.reason_phrase
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error)[:500]
        if error:
            return str(error)[:500]
        if data.get("message"):
            return str(data["message"])[:500]
    return str(data)[:500]
