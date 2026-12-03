"""Settings loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from .errors import ConfigError

EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
RETRIEVAL_MODES = ("hybrid", "bm25")

# USD per million tokens. Source: Anthropic pricing, checked 2026-12-01.
# cache_write is the 5-minute TTL rate (1.25x input). Opus 5.5 and Sonnet 5.5 cache-read
# rates are published; the others assume the standard 0.1x-of-input multiplier.
PRICING: dict[str, dict[str, float]] = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00},
    "claude-opus-5": {"input": 5.00, "output": 25.00, "cache_read": 0.50, "cache_write": 6.25},
    "claude-opus-4-8": {"input": 5.00, "output": 25.00, "cache_read": 0.50, "cache_write": 6.25},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
    "mock": {"input": 0.0, "output": 0.0, "cache_read": 0.0, "cache_write": 0.0},
}


def _env(name: str, default: str) -> str:
    value = os.getenv(name, default)
    # allow inline comments in .env ("medium   # note")
    return value.split("#", 1)[0].strip() or default


def _int(name: str, default: int, minimum: int = 1) -> int:
    raw = _env(name, str(default))
    try:
        value = int(raw)
    except ValueError as e:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from e
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


def _bool(name: str, default: bool) -> bool:
    raw = _env(name, "true" if default else "false").lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} must be true/false, got {raw!r}")


@dataclass(frozen=True)
class Settings:
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    max_tokens: int = 16000
    refusal_fallback: bool = True
    timeout_s: int = 120
    max_retries: int = 2
    max_file_mb: int = 10
    max_doc_chars: int = 600_000
    max_tool_calls: int = 8
    retrieval: str = "hybrid"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    log_dir: Path = field(default_factory=lambda: Path("logs"))
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env_file: str | os.PathLike | None = ".env") -> "Settings":
        if env_file and Path(env_file).exists():
            load_dotenv(env_file, override=False)
        effort = _env("CI_EFFORT", "medium").lower()
        if effort not in EFFORT_LEVELS:
            raise ConfigError(f"CI_EFFORT must be one of {EFFORT_LEVELS}, got {effort!r}")
        retrieval = _env("CI_RETRIEVAL", "hybrid").lower()
        if retrieval not in RETRIEVAL_MODES:
            raise ConfigError(f"CI_RETRIEVAL must be one of {RETRIEVAL_MODES}, got {retrieval!r}")
        log_level = _env("CI_LOG_LEVEL", "INFO").upper()
        if log_level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            raise ConfigError(f"CI_LOG_LEVEL invalid: {log_level!r}")
        return cls(
            model=_env("CI_MODEL", "claude-opus-5-5"),
            effort=effort,
            max_tokens=_int("CI_MAX_TOKENS", 16000, minimum=256),
            refusal_fallback=_bool("CI_REFUSAL_FALLBACK", True),
            timeout_s=_int("CI_TIMEOUT_S", 120),
            max_retries=_int("CI_MAX_RETRIES", 2, minimum=0),
            max_file_mb=_int("CI_MAX_FILE_MB", 10),
            max_doc_chars=_int("CI_MAX_DOC_CHARS", 600_000, minimum=1000),
            max_tool_calls=_int("CI_MAX_TOOL_CALLS", 8),
            retrieval=retrieval,
            embedding_model=_env("CI_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            log_dir=Path(_env("CI_LOG_DIR", "logs")),
            log_level=log_level,
        )


def cost_usd(model: str, usage: dict[str, int]) -> float:
    """Dollar cost of one call from its token usage. Unknown models cost NaN, not 0."""
    price = PRICING.get(model)
    if price is None:
        return float("nan")
    return (
        usage.get("input_tokens", 0) * price["input"]
        + usage.get("output_tokens", 0) * price["output"]
        + usage.get("cache_read_input_tokens", 0) * price["cache_read"]
        + usage.get("cache_creation_input_tokens", 0) * price["cache_write"]
    ) / 1_000_000
