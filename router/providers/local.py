"""Ollama client for the local 8B model."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from ..config import Settings
from .base import BaseProvider, ProviderError, ProviderResult

logger = logging.getLogger(__name__)


class OllamaProvider(BaseProvider):
    """Async client for Ollama's native ``/api/chat`` endpoint.

    The native endpoint exposes token accounting (``prompt_eval_count`` /
    ``eval_count``) and ``keep_alive``, which makes local cost and latency
    measurements more reliable than proxying through Ollama's OpenAI shim.
    """

    name = "local"

    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._model = settings.ollama_model
        self._base_url = settings.ollama_base_url.rstrip("/")
        self._keep_alive = settings.ollama_keep_alive
        self._client = client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(
                settings.ollama_timeout_seconds,
                connect=settings.ollama_connect_timeout_seconds,
            ),
            headers={"Content-Type": "application/json"},
        )

    @property
    def model(self) -> str:
        return self._model

    async def complete(
        self,
        messages: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
    ) -> ProviderResult:
        params = params or {}
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": _normalise_messages(messages),
            "stream": False,
            "keep_alive": self._keep_alive,
        }

        options: dict[str, Any] = {}
        for source, target in (
            ("temperature", "temperature"),
            ("top_p", "top_p"),
            ("presence_penalty", "presence_penalty"),
            ("frequency_penalty", "frequency_penalty"),
            ("seed", "seed"),
            ("num_ctx", "num_ctx"),
        ):
            value = params.get(source)
            if value is not None:
                options[target] = value

        max_tokens = params.get("max_tokens")
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        stop = params.get("stop")
        if stop is not None:
            options["stop"] = [stop] if isinstance(stop, str) else stop
        if options:
            payload["options"] = options

        if params.get("tools"):
            payload["tools"] = params["tools"]
        if params.get("tool_choice") is not None:
            payload["tool_choice"] = params["tool_choice"]
        response_format = params.get("response_format")
        if isinstance(response_format, dict) and response_format.get("type") == "json_object":
            payload["format"] = "json"

        try:
            response = await self._client.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Local model timed out after {self._client.timeout.read}s",
                code="local_timeout",
                status_code=504,
                retryable=True,
                provider=self.name,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Local model connection failed: {exc}",
                code="local_connection_error",
                status_code=503,
                retryable=True,
                provider=self.name,
            ) from exc

        if response.status_code >= 400:
            detail = _extract_error(response)
            code = "local_model_not_found" if response.status_code == 404 else "local_error"
            raise ProviderError(
                f"Local model returned HTTP {response.status_code}: {detail}",
                code=code,
                status_code=502,
                retryable=response.status_code >= 500,
                provider=self.name,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(
                "Local model returned a non-JSON response",
                code="local_invalid_response",
                status_code=502,
                retryable=True,
                provider=self.name,
            ) from exc

        message = data.get("message")
        if not isinstance(message, dict):
            raise ProviderError(
                "Local model response did not contain a message",
                code="local_invalid_response",
                status_code=502,
                retryable=True,
                provider=self.name,
            )

        content = message.get("content")
        tool_calls = message.get("tool_calls")
        if not content and not tool_calls:
            raise ProviderError(
                "Local model returned an empty completion",
                code="local_empty_completion",
                status_code=502,
                retryable=True,
                provider=self.name,
            )

        prompt_tokens = _as_int(data.get("prompt_eval_count"))
        completion_tokens = _as_int(data.get("eval_count"))
        finish_reason = str(data.get("done_reason") or "stop")

        return ProviderResult(
            message={
                "role": "assistant",
                "content": content or "",
                **({"tool_calls": tool_calls} if tool_calls else {}),
            },
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=str(data.get("model") or self._model),
            raw=data,
        )

    async def health(self) -> dict[str, Any]:
        """Best-effort readiness check used by ``/health``."""

        try:
            response = await self._client.get("/api/tags", timeout=3.0)
            response.raise_for_status()
            models = {
                item.get("name")
                for item in response.json().get("models", [])
                if isinstance(item, dict)
            }
            return {
                "ok": True,
                "model": self._model,
                "model_present": self._model in models,
            }
        except Exception as exc:  # noqa: BLE001 - health must never raise
            return {"ok": False, "model": self._model, "error": str(exc)}

    async def aclose(self) -> None:
        await self._client.aclose()


def _normalise_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalised: list[dict[str, Any]] = []
    for message in messages:
        item = {key: value for key, value in message.items() if value is not None}
        if item.get("role") == "developer":
            item["role"] = "system"
        content = item.get("content")
        if isinstance(content, list):
            text_parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") in {"text", "input_text"}
            ]
            item["content"] = "\n".join(str(part) for part in text_parts if part)
        normalised.append(item)
    return normalised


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
