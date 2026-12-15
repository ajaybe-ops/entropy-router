"""FastAPI inference gateway.

Client -> /v1/chat/completions -> complexity analysis -> local 8B or 70B API
       -> response with routing metadata -> SQLite cost ledger.
"""

from __future__ import annotations

import logging
import secrets
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .analyzer import ComplexityAnalyzer
from .config import Settings, get_settings
from .costs import estimate_api_cost
from .db import RequestLogger, RoutingLog
from .observability import configure_logging
from .providers.api import APIProvider
from .providers.base import BaseProvider, ProviderError, ProviderResult
from .providers.local import OllamaProvider
from .router import RouteDecision, Router

logger = logging.getLogger("router.gateway")


class GatewayError(Exception):
    """An error that is rendered using the OpenAI error envelope."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_type: str = "gateway_error",
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.param = param


class ChatMessage(BaseModel):
    """OpenAI chat message, kept permissive for tools and multi-part content."""

    model_config = ConfigDict(extra="allow")

    role: str = Field(min_length=1)
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    """Subset of the OpenAI schema needed by the gateway.

    Unknown fields are accepted and forwarded so clients can use provider
    specific knobs without a gateway release.
    """

    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stop: str | list[str] | None = None
    stream: bool = False
    n: int = Field(default=1, ge=1, le=1)
    seed: int | None = None
    user: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _normalise_max_tokens(self) -> ChatCompletionRequest:
        if self.max_tokens is None and self.max_completion_tokens is not None:
            self.max_tokens = self.max_completion_tokens
        return self


def extract_prompt_text(messages: list[ChatMessage]) -> str:
    """Flatten all text content into the string that is scored."""

    chunks: list[str] = []
    for message in messages:
        content = message.content
        if isinstance(content, str):
            if content:
                chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                part_type = part.get("type")
                if part_type in {"text", "input_text"} and part.get("text"):
                    chunks.append(str(part["text"]))
                elif part_type == "image_url":
                    # Images make prompts harder to reason about locally. A
                    # marker gives the length/entropy signals a tiny amount of
                    # information without pretending to inspect the image.
                    chunks.append("[image]")
    return "\n".join(chunks)


def _provider_params(request: ChatCompletionRequest) -> dict[str, Any]:
    params = request.model_dump(
        exclude={
            "messages",
            "model",
            "stream",
            "max_completion_tokens",
            "n",
        },
        exclude_none=True,
    )
    return params


def _make_auth_dependency(settings: Settings) -> Callable[[Request], Any]:
    async def require_api_key(request: Request) -> None:
        expected = settings.gateway_key_value
        if not expected:
            return
        authorization = request.headers.get("authorization", "")
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(token, expected):
            raise GatewayError(
                "Invalid or missing gateway API key",
                status_code=401,
                error_type="authentication_error",
                code="invalid_api_key",
            )

    return require_api_key


def create_app(
    settings: Settings | None = None,
    *,
    local_provider: BaseProvider | None = None,
    api_provider: BaseProvider | None = None,
    request_logger: RequestLogger | None = None,
) -> FastAPI:
    """Application factory, with injectable providers for tests and embedding."""

    settings = settings or get_settings()
    owns_local = local_provider is None
    owns_api = api_provider is None
    owns_logger = request_logger is None
    auth_dependency = _make_auth_dependency(settings)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level, json_logs=settings.json_logs)

        local = local_provider or OllamaProvider(settings)
        api = api_provider or APIProvider(settings)
        store = request_logger or RequestLogger(settings.db_path)
        analyzer = ComplexityAnalyzer.from_settings(settings)
        decision_router = Router.from_settings(settings)

        await store.initialize()

        application.state.settings = settings
        application.state.local = local
        application.state.api = api
        application.state.store = store
        application.state.analyzer = analyzer
        application.state.router = decision_router
        application.state.started_at = datetime.now(UTC)

        logger.info(
            "gateway_started",
            extra={
                "route": "startup",
                "complexity_score": settings.threshold,
            },
        )
        try:
            yield
        finally:
            if owns_local:
                await local.aclose()
            if owns_api:
                await api.aclose()
            if owns_logger:
                await store.close()
            logger.info("gateway_stopped")

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description=(
            "OpenAI-compatible inference gateway that routes prompts by "
            "complexity to a local 8B model or a 70B API."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings

    # ------------------------------------------------------------------
    # Middleware
    # ------------------------------------------------------------------
    @app.middleware("http")
    async def request_context(request: Request, call_next: Callable[..., Any]) -> Any:
        request_id = request.headers.get("x-request-id") or f"req_{uuid.uuid4().hex}"
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "%s %s -> %s (%sms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            extra={
                "request_id": request_id,
                "latency_ms": elapsed_ms,
            },
        )
        return response

    # ------------------------------------------------------------------
    # Error envelopes
    # ------------------------------------------------------------------
    @app.exception_handler(GatewayError)
    async def gateway_error_handler(
        request: Request,
        exc: GatewayError,
    ) -> JSONResponse:
        headers = (
            {"WWW-Authenticate": "Bearer"} if exc.status_code == 401 else None
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "message": exc.message,
                    "type": exc.error_type,
                    "param": exc.param,
                    "code": exc.code,
                }
            },
            headers=headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        errors = exc.errors()
        first = errors[0] if errors else {}
        location = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": str(first.get("msg", "Invalid request")),
                    "type": "invalid_request_error",
                    "param": location or None,
                    "code": "validation_error",
                }
            },
        )

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------
    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        payload: ChatCompletionRequest,
        request: Request,
        _: None = Depends(auth_dependency),
    ) -> dict[str, Any]:
        if payload.stream:
            raise GatewayError(
                "Streaming is not enabled in this gateway release. "
                "Set stream=false.",
                status_code=400,
                error_type="invalid_request_error",
                code="streaming_not_supported",
                param="stream",
            )

        application = request.app
        state = application.state
        config: Settings = state.settings
        analyzer: ComplexityAnalyzer = state.analyzer
        decision_router: Router = state.router
        local: BaseProvider = state.local
        api: BaseProvider = state.api
        store: RequestLogger = state.store

        request_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex}")
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        started = time.perf_counter()

        prompt_text = extract_prompt_text(payload.messages)
        analysis = analyzer.score(prompt_text)

        if analysis["tokens"] > config.max_prompt_tokens:
            raise GatewayError(
                f"Prompt has {analysis['tokens']} tokens; limit is "
                f"{config.max_prompt_tokens}",
                status_code=413,
                error_type="invalid_request_error",
                code="prompt_too_large",
                param="messages",
            )

        decision: RouteDecision = decision_router.decide(analysis["score"])
        params = _provider_params(payload)
        messages = [message.model_dump(exclude_none=True) for message in payload.messages]

        fallback = False
        escalated = False
        served_route = decision.route
        result: ProviderResult | None = None

        try:
            if decision.route == "local":
                try:
                    try:
                        result = await local.complete(messages, params)
                    except ProviderError:
                        raise
                    except Exception as local_unexpected:
                        raise ProviderError(
                            "Local model failed unexpectedly: "
                            f"{local_unexpected}",
                            code="local_unexpected_error",
                            status_code=503,
                            retryable=True,
                            provider="local",
                        ) from local_unexpected
                except ProviderError as local_error:
                    if not config.fallback_enabled:
                        raise
                    logger.warning(
                        "local provider failed; escalating to 70B: %s",
                        local_error.message,
                        extra={
                            "request_id": request_id,
                            "route": "local",
                            "model": local.model,
                            "complexity_score": analysis["score"],
                        },
                    )
                    fallback = True
                    escalated = True
                    served_route = "api"
                    try:
                        result = await api.complete(messages, params)
                    except ProviderError as api_error:
                        raise ProviderError(
                            "Local model failed and 70B escalation also failed. "
                            f"Local: {local_error.message}. API: {api_error.message}",
                            code=api_error.code,
                            status_code=api_error.status_code,
                            retryable=False,
                            provider="local+api",
                        ) from api_error
            else:
                result = await api.complete(messages, params)
        except ProviderError as exc:
            latency_ms = int((time.perf_counter() - started) * 1000)
            failed_model = api.model if served_route == "api" else local.model
            await _safe_log(
                store,
                RoutingLog(
                    request_id=request_id,
                    route=served_route,
                    decision=decision.route,
                    would_route=decision.would_route,
                    model_requested=payload.model,
                    model_used=failed_model,
                    complexity_score=analysis["score"],
                    entropy=analysis["entropy"],
                    tokens=analysis["tokens"],
                    reasoning_hits=analysis["reasoning_hits"],
                    simple_hits=analysis["simple_hits"],
                    reason=_failure_reason(decision, fallback),
                    escalated=escalated,
                    shadow=decision.shadow,
                    latency_ms=latency_ms,
                    status="error",
                    error=exc.message[:1000],
                ),
            )
            logger.error(
                "provider request failed: %s",
                exc.message,
                extra={
                    "request_id": request_id,
                    "route": served_route,
                    "model": failed_model,
                    "complexity_score": analysis["score"],
                    "latency_ms": latency_ms,
                },
            )
            raise GatewayError(
                exc.message,
                status_code=exc.status_code,
                error_type="provider_error",
                code=exc.code,
            ) from exc
        except Exception as exc:  # noqa: BLE001 - convert unexpected errors cleanly
            latency_ms = int((time.perf_counter() - started) * 1000)
            await _safe_log(
                store,
                RoutingLog(
                    request_id=request_id,
                    route=served_route,
                    decision=decision.route,
                    would_route=decision.would_route,
                    model_requested=payload.model,
                    model_used=None,
                    complexity_score=analysis["score"],
                    entropy=analysis["entropy"],
                    tokens=analysis["tokens"],
                    reasoning_hits=analysis["reasoning_hits"],
                    simple_hits=analysis["simple_hits"],
                    reason="internal_error",
                    escalated=escalated,
                    shadow=decision.shadow,
                    latency_ms=latency_ms,
                    status="error",
                    error=str(exc)[:1000],
                ),
            )
            logger.exception(
                "unexpected gateway failure",
                extra={"request_id": request_id, "latency_ms": latency_ms},
            )
            raise GatewayError(
                "Internal gateway error",
                status_code=500,
                error_type="internal_error",
                code="internal_error",
            ) from exc

        assert result is not None

        prompt_tokens = result.prompt_tokens or analysis["tokens"]
        completion_tokens = result.completion_tokens or analyzer.count_tokens(
            result.content
        )
        total_tokens = prompt_tokens + completion_tokens
        baseline = estimate_api_cost(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            settings=config,
        )
        # Local inference is treated as zero marginal cost. For API requests,
        # actual and counterfactual are the same, so savings are zero.
        actual_cost = 0.0 if served_route == "local" else baseline.total_usd
        saved_usd = max(0.0, baseline.total_usd - actual_cost)
        latency_ms = int((time.perf_counter() - started) * 1000)
        reason = _success_reason(decision, fallback)

        routing = {
            "model_used": result.model,
            "complexity_score": analysis["score"],
            "reason": reason,
            "estimated_cost_usd": round(actual_cost, 8),
            "latency_ms": latency_ms,
            "route": served_route,
            "decision": decision.route,
            "estimated_saved_usd": round(saved_usd, 8),
            "fallback": fallback,
            "shadow": decision.shadow,
            "would_route": decision.would_route,
            "tokens": {
                "entropy": analysis["entropy"],
                "prompt": prompt_tokens,
                "completion": completion_tokens,
                "reasoning_hits": analysis["reasoning_hits"],
                "simple_hits": analysis["simple_hits"],
            },
        }

        await _safe_log(
            store,
            RoutingLog(
                request_id=request_id,
                route=served_route,
                decision=decision.route,
                would_route=decision.would_route,
                model_requested=payload.model,
                model_used=result.model,
                complexity_score=analysis["score"],
                entropy=analysis["entropy"],
                tokens=analysis["tokens"],
                reasoning_hits=analysis["reasoning_hits"],
                simple_hits=analysis["simple_hits"],
                reason=reason,
                escalated=escalated,
                shadow=decision.shadow,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=actual_cost,
                baseline_cost_usd=baseline.total_usd,
                estimated_saved_usd=saved_usd,
                latency_ms=latency_ms,
                status="success",
            ),
        )

        message = dict(result.message)
        message.setdefault("role", "assistant")
        if message.get("content") is None:
            message["content"] = ""

        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": result.model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": result.finish_reason,
                    "logprobs": None,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
            "routing": routing,
        }

    @app.get("/v1/stats")
    async def stats(
        request: Request,
        _: None = Depends(auth_dependency),
    ) -> dict[str, Any]:
        store: RequestLogger = request.app.state.store
        return await store.stats()

    @app.get("/v1/routing/recent")
    async def recent_routing(
        request: Request,
        limit: int = 20,
        _: None = Depends(auth_dependency),
    ) -> dict[str, Any]:
        store: RequestLogger = request.app.state.store
        return {"items": await store.recent(limit)}

    @app.get("/v1/models")
    async def models(
        request: Request,
        _: None = Depends(auth_dependency),
    ) -> dict[str, Any]:
        state = request.app.state
        config: Settings = state.settings
        created = int(state.started_at.timestamp())
        data = [
            {
                "id": "auto",
                "object": "model",
                "created": created,
                "owned_by": "entropy-router",
            }
        ]
        if config.local_enabled:
            data.append(
                {
                    "id": state.local.model,
                    "object": "model",
                    "created": created,
                    "owned_by": "local",
                }
            )
        if config.api_configured:
            data.append(
                {
                    "id": state.api.model,
                    "object": "model",
                    "created": created,
                    "owned_by": "api",
                }
            )
        return {"object": "list", "data": data}

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        state = request.app.state
        config: Settings = state.settings
        local_health: dict[str, Any] | None = None
        if config.local_enabled:
            local = state.local
            local_health = (
                await local.health()
                if hasattr(local, "health")
                else {"ok": True, "model": local.model}
            )
        ok = bool(
            (local_health is None or local_health.get("ok"))
            and (config.local_enabled or config.api_configured)
        )
        return {
            "status": "ok" if ok else "degraded",
            "local": local_health,
            "api_configured": config.api_configured,
            "api_model": config.api_model,
            "threshold": config.threshold,
            "shadow_mode": config.shadow_mode,
            "fallback_enabled": config.fallback_enabled,
        }

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/")
    async def root() -> dict[str, Any]:
        return {
            "name": settings.app_name,
            "version": "1.0.0",
            "docs": "/docs",
            "chat_completions": "/v1/chat/completions",
            "stats": "/v1/stats",
        }

    return app


def _success_reason(decision: RouteDecision, fallback: bool) -> str:
    if fallback:
        return (
            "shadow_local_failed_escalated"
            if decision.shadow
            else "local_failed_escalated"
        )
    return decision.reason


def _failure_reason(decision: RouteDecision, fallback: bool) -> str:
    if fallback:
        return "local_and_api_failed"
    if decision.route == "api":
        return "api_failed"
    return "local_failed"


async def _safe_log(store: RequestLogger, entry: RoutingLog) -> None:
    try:
        await store.log(entry)
    except Exception:  # noqa: BLE001 - observability must not break serving
        logger.exception(
            "failed to write routing ledger entry",
            extra={"request_id": entry.request_id, "route": entry.route},
        )


app = create_app()
