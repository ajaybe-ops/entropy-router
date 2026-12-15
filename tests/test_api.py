from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from router.config import Settings
from router.main import create_app
from router.providers.base import BaseProvider, ProviderError, ProviderResult


class FakeProvider(BaseProvider):
    name = "fake"

    def __init__(
        self,
        model: str,
        *,
        fail: bool = False,
        unexpected_fail: bool = False,
        prompt_tokens: int = 100,
        completion_tokens: int = 20,
    ) -> None:
        self._model = model
        self.fail = fail
        self.unexpected_fail = unexpected_fail
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[dict[str, Any]] = []

    @property
    def model(self) -> str:
        return self._model

    async def complete(
        self,
        messages: list[dict[str, Any]],
        params: dict[str, Any] | None = None,
    ) -> ProviderResult:
        self.calls.append({"messages": messages, "params": params})
        if self.unexpected_fail:
            raise RuntimeError("boom")
        if self.fail:
            raise ProviderError(
                f"{self._model} is unavailable",
                code="fake_unavailable",
                status_code=503,
                provider=self.name,
            )
        return ProviderResult(
            message={"role": "assistant", "content": f"answer from {self._model}"},
            finish_reason="stop",
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            model=self._model,
        )


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "db_path": tmp_path / "test.db",
        "log_level": "WARNING",
    }
    values.update(overrides)
    return Settings(**values)


def make_client(
    tmp_path: Path,
    *,
    threshold: float,
    local_fail: bool = False,
    local_unexpected_fail: bool = False,
    api_fail: bool = False,
    **settings_overrides: Any,
) -> tuple[TestClient, FakeProvider, FakeProvider]:
    settings = make_settings(tmp_path, threshold=threshold, **settings_overrides)
    local = FakeProvider(
        "fake-local",
        fail=local_fail,
        unexpected_fail=local_unexpected_fail,
    )
    api = FakeProvider("fake-api", fail=api_fail)
    app = create_app(
        settings=settings,
        local_provider=local,
        api_provider=api,
    )
    return TestClient(app), local, api


def test_local_route_and_stats(tmp_path: Path) -> None:
    client, local, api = make_client(tmp_path, threshold=1.0)

    with client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Hi!"}]},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["content"] == "answer from fake-local"
        routing = body["routing"]
        assert routing["model_used"] == "fake-local"
        assert routing["route"] == "local"
        assert routing["decision"] == "local"
        assert routing["reason"] == "low_complexity"
        assert routing["estimated_cost_usd"] == 0.0
        assert routing["estimated_saved_usd"] > 0
        assert routing["fallback"] is False
        assert routing["complexity_score"] < 1.0
        assert body["usage"]["total_tokens"] == 120
        assert api.calls == []
        assert len(local.calls) == 1

        stats = client.get("/v1/stats").json()
        assert stats["total_requests"] == 1
        assert stats["routed_local"] == 1
        assert stats["routed_api"] == 0
        assert stats["local_pct"] == 100.0
        assert stats["estimated_cost_saved_usd"] > 0
        assert stats["error_count"] == 0


def test_api_route(tmp_path: Path) -> None:
    client, local, api = make_client(tmp_path, threshold=0.0)

    with client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Analyze this deeply."}],
            },
        )
        assert response.status_code == 200
        routing = response.json()["routing"]
        assert routing["route"] == "api"
        assert routing["reason"] == "high_complexity"
        assert routing["estimated_cost_usd"] > 0
        assert routing["estimated_saved_usd"] == 0.0
        assert local.calls == []
        assert len(api.calls) == 1

        stats = client.get("/v1/stats").json()
        assert stats["routed_api"] == 1
        assert stats["routed_local"] == 0
        assert stats["estimated_spend_usd"] > 0


def test_local_failure_escalates_to_api(tmp_path: Path) -> None:
    client, _, api = make_client(tmp_path, threshold=1.0, local_fail=True)

    with client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi!"}]},
        )
        assert response.status_code == 200
        routing = response.json()["routing"]
        assert routing["route"] == "api"
        assert routing["decision"] == "local"
        assert routing["fallback"] is True
        assert routing["reason"] == "local_failed_escalated"
        assert routing["model_used"] == "fake-api"
        assert len(api.calls) == 1

        stats = client.get("/v1/stats").json()
        assert stats["escalations"] == 1
        assert stats["routed_api"] == 1
        assert stats["error_count"] == 0


def test_unexpected_local_failure_escalates(tmp_path: Path) -> None:
    client, _, api = make_client(
        tmp_path,
        threshold=1.0,
        local_unexpected_fail=True,
    )

    with client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi!"}]},
        )
        assert response.status_code == 200
        routing = response.json()["routing"]
        assert routing["route"] == "api"
        assert routing["fallback"] is True
        assert len(api.calls) == 1


def test_api_failure_returns_openai_error(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path, threshold=0.0, api_fail=True)

    with client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hello"}]},
        )
        assert response.status_code == 503
        error = response.json()["error"]
        assert error["type"] == "provider_error"
        assert error["code"] == "fake_unavailable"
        stats = client.get("/v1/stats").json()
        assert stats["error_count"] == 1


def test_streaming_is_rejected(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path, threshold=1.0)
    with client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "stream": True,
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "streaming_not_supported"


def test_gateway_auth(tmp_path: Path) -> None:
    client, _, _ = make_client(
        tmp_path,
        threshold=1.0,
        gateway_api_key="secret-key",
    )
    payload = {"messages": [{"role": "user", "content": "Hi"}]}

    with client:
        unauthorized = client.post("/v1/chat/completions", json=payload)
        assert unauthorized.status_code == 401
        assert unauthorized.json()["error"]["code"] == "invalid_api_key"

        authorized = client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"Authorization": "Bearer secret-key"},
        )
        assert authorized.status_code == 200


def test_prompt_limit(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path, threshold=1.0, max_prompt_tokens=2)
    with client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": "hello there my friend"}
                ]
            },
        )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "prompt_too_large"


def test_models_and_health(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path, threshold=1.0)
    with client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        models = client.get("/v1/models")
        assert models.status_code == 200
        ids = {item["id"] for item in models.json()["data"]}
        assert "auto" in ids
        assert "fake-local" in ids


def test_invalid_body(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path, threshold=1.0)
    with client:
        response = client.post("/v1/chat/completions", json={"messages": []})
        assert response.status_code == 422
        assert response.json()["error"]["type"] == "invalid_request_error"
