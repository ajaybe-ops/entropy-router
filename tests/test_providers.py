from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from router.config import Settings
from router.providers.api import APIProvider
from router.providers.base import ProviderError
from router.providers.local import OllamaProvider


def settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "ollama_base_url": "http://ollama.test",
        "api_base_url": "https://api.test/v1",
        "api_key": "test-key",
        "api_max_retries": 0,
    }
    values.update(overrides)
    return Settings(**values)


def test_ollama_request_and_response() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "llama3.1:8b",
                "message": {"role": "assistant", "content": "local answer"},
                "done_reason": "stop",
                "prompt_eval_count": 5,
                "eval_count": 3,
            },
        )

    async def scenario() -> None:
        client = httpx.AsyncClient(
            base_url="http://ollama.test",
            transport=httpx.MockTransport(handler),
        )
        provider = OllamaProvider(settings(), client=client)
        result = await provider.complete(
            [{"role": "user", "content": "Hi"}],
            {"temperature": 0.2, "max_tokens": 64, "stop": "END"},
        )
        assert result.content == "local answer"
        assert result.prompt_tokens == 5
        assert result.completion_tokens == 3
        assert result.model == "llama3.1:8b"
        assert captured["path"] == "/api/chat"
        assert captured["body"]["stream"] is False
        assert captured["body"]["options"]["num_predict"] == 64
        assert captured["body"]["options"]["stop"] == ["END"]
        await provider.aclose()

    asyncio.run(scenario())


def test_api_request_response_and_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    authorization: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        authorization.append(request.headers.get("authorization", ""))
        if calls == 1:
            return httpx.Response(500, json={"error": {"message": "busy"}})
        return httpx.Response(
            200,
            json={
                "model": "70b-test",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "api answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 9, "completion_tokens": 4},
            },
        )

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("router.providers.api.asyncio.sleep", no_sleep)

    async def scenario() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = APIProvider(settings(api_max_retries=1), client=client)
        result = await provider.complete(
            [{"role": "user", "content": "Analyze this."}],
            {"temperature": 0.0, "max_tokens": 128},
        )
        assert result.content == "api answer"
        assert result.prompt_tokens == 9
        assert result.completion_tokens == 4
        assert calls == 2
        assert authorization == ["Bearer test-key", "Bearer test-key"]
        await provider.aclose()

    asyncio.run(scenario())


def test_api_missing_key() -> None:
    async def scenario() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: None))
        provider = APIProvider(settings(api_key=None), client=client)
        with pytest.raises(ProviderError) as raised:
            await provider.complete([{"role": "user", "content": "Hi"}])
        assert raised.value.code == "api_key_missing"
        await provider.aclose()

    asyncio.run(scenario())


def test_local_http_error_is_wrapped() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "model crashed"})

    async def scenario() -> None:
        client = httpx.AsyncClient(
            base_url="http://ollama.test",
            transport=httpx.MockTransport(handler),
        )
        provider = OllamaProvider(settings(), client=client)
        with pytest.raises(ProviderError) as raised:
            await provider.complete([{"role": "user", "content": "Hi"}])
        assert raised.value.code == "local_error"
        assert "model crashed" in raised.value.message
        await provider.aclose()

    asyncio.run(scenario())
