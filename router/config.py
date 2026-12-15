"""Application configuration.

All settings can be supplied through environment variables or a local ``.env``
file.  The names follow the deployment contract in the README; the most
important one is ``ROUTER_THRESHOLD``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the gateway.

    Environment variables intentionally do not share a single prefix: provider
    credentials use their native names (``OLLAMA_BASE_URL``, ``TOGETHER_API_KEY``)
    while gateway policy uses ``ROUTER_*``.  ``populate_by_name`` keeps the
    settings easy to construct in tests and embedding applications.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
        validate_assignment=True,
    )

    # ------------------------------------------------------------------
    # HTTP server / observability
    # ------------------------------------------------------------------
    app_name: str = Field(
        default="Entropy Router",
        validation_alias=AliasChoices("ROUTER_APP_NAME", "APP_NAME"),
    )
    environment: str = Field(
        default="development",
        validation_alias=AliasChoices("ROUTER_ENVIRONMENT", "ENVIRONMENT"),
    )
    host: str = Field(default="0.0.0.0", validation_alias="ROUTER_HOST")
    port: int = Field(default=8000, ge=1, le=65535, validation_alias="ROUTER_PORT")
    log_level: str = Field(default="INFO", validation_alias="ROUTER_LOG_LEVEL")
    json_logs: bool = Field(default=False, validation_alias="ROUTER_JSON_LOGS")
    gateway_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ROUTER_GATEWAY_API_KEY", "GATEWAY_API_KEY"),
    )

    # ------------------------------------------------------------------
    # Routing policy
    # ------------------------------------------------------------------
    threshold: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("ROUTER_THRESHOLD", "THRESHOLD"),
    )
    shadow_mode: bool = Field(
        default=False,
        validation_alias=AliasChoices("ROUTER_SHADOW_MODE", "SHADOW_MODE"),
    )
    local_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("ROUTER_LOCAL_ENABLED", "LOCAL_ENABLED"),
    )
    fallback_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "ROUTER_FALLBACK_ENABLED",
            "FALLBACK_ENABLED",
        ),
    )
    length_cap_tokens: int = Field(
        default=500,
        ge=1,
        validation_alias="ROUTER_LENGTH_CAP_TOKENS",
    )
    max_prompt_tokens: int = Field(
        default=32_000,
        ge=1,
        validation_alias="ROUTER_MAX_PROMPT_TOKENS",
    )
    tiktoken_encoding: str = Field(
        default="cl100k_base",
        validation_alias="ROUTER_TIKTOKEN_ENCODING",
    )
    weight_entropy: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        validation_alias="ROUTER_WEIGHT_ENTROPY",
    )
    weight_length: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        validation_alias="ROUTER_WEIGHT_LENGTH",
    )
    weight_cues: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
        validation_alias="ROUTER_WEIGHT_CUES",
    )

    # ------------------------------------------------------------------
    # Local 8B provider (Ollama)
    # ------------------------------------------------------------------
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        validation_alias=AliasChoices(
            "OLLAMA_BASE_URL",
            "LOCAL_BASE_URL",
            "ROUTER_OLLAMA_BASE_URL",
        ),
    )
    ollama_model: str = Field(
        default="llama3.1:8b",
        validation_alias=AliasChoices(
            "OLLAMA_MODEL",
            "LOCAL_MODEL",
            "ROUTER_OLLAMA_MODEL",
        ),
    )
    ollama_timeout_seconds: float = Field(
        default=120.0,
        gt=0,
        validation_alias="OLLAMA_TIMEOUT_SECONDS",
    )
    ollama_connect_timeout_seconds: float = Field(
        default=5.0,
        gt=0,
        validation_alias="OLLAMA_CONNECT_TIMEOUT_SECONDS",
    )
    ollama_keep_alive: str = Field(
        default="30m",
        validation_alias="OLLAMA_KEEP_ALIVE",
    )

    # ------------------------------------------------------------------
    # 70B API provider (Together, Fireworks, OpenAI-compatible)
    # ------------------------------------------------------------------
    api_base_url: str = Field(
        default="https://api.together.xyz/v1",
        validation_alias=AliasChoices(
            "API_BASE_URL",
            "TOGETHER_BASE_URL",
            "ROUTER_API_BASE_URL",
        ),
    )
    api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "API_KEY",
            "TOGETHER_API_KEY",
            "FIREWORKS_API_KEY",
            "OPENAI_API_KEY",
            "ROUTER_API_KEY",
        ),
    )
    api_model: str = Field(
        default="meta-llama/Llama-3.3-70B-Instruct-Turbo",
        validation_alias=AliasChoices(
            "API_MODEL",
            "TOGETHER_MODEL",
            "ROUTER_API_MODEL",
        ),
    )
    api_timeout_seconds: float = Field(
        default=90.0,
        gt=0,
        validation_alias="API_TIMEOUT_SECONDS",
    )
    api_connect_timeout_seconds: float = Field(
        default=10.0,
        gt=0,
        validation_alias="API_CONNECT_TIMEOUT_SECONDS",
    )
    api_max_retries: int = Field(
        default=1,
        ge=0,
        le=5,
        validation_alias="API_MAX_RETRIES",
    )
    api_input_cost_per_1m_usd: float = Field(
        default=0.90,
        ge=0,
        validation_alias=AliasChoices(
            "API_INPUT_COST_PER_1M_USD",
            "ROUTER_API_INPUT_COST_PER_1M_USD",
        ),
    )
    api_output_cost_per_1m_usd: float = Field(
        default=0.90,
        ge=0,
        validation_alias=AliasChoices(
            "API_OUTPUT_COST_PER_1M_USD",
            "ROUTER_API_OUTPUT_COST_PER_1M_USD",
        ),
    )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    db_path: Path = Field(
        default=Path("data/router.db"),
        validation_alias=AliasChoices("ROUTER_DB_PATH", "DB_PATH"),
    )

    @model_validator(mode="after")
    def _validate_weights(self) -> Settings:
        total = self.weight_entropy + self.weight_length + self.weight_cues
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                "ROUTER_WEIGHT_ENTROPY + ROUTER_WEIGHT_LENGTH + "
                f"ROUTER_WEIGHT_CUES must equal 1.0 (got {total:.6f})"
            )
        return self

    @property
    def api_key_value(self) -> str | None:
        """Return the API key as plain text for provider clients."""

        return self.api_key.get_secret_value() if self.api_key else None

    @property
    def gateway_key_value(self) -> str | None:
        return (
            self.gateway_api_key.get_secret_value()
            if self.gateway_api_key
            else None
        )

    @property
    def api_configured(self) -> bool:
        return bool(self.api_key_value)

    @property
    def ollama_configured(self) -> bool:
        return bool(self.ollama_base_url and self.ollama_model)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return process-wide settings (safe to cache in a long-running server)."""

    return Settings()
