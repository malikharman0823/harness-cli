"""Centralized configuration management for Harness."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "ollama": {"model_name": "qwen3:4b", "base_url": "http://127.0.0.1:11434/v1"},
    "qwen": {
        "model_name": "qwen-plus",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    },
    "deepseek": {
        "model_name": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
    },
}


@dataclass(frozen=True)
class HarnessConfig:
    """Application configuration loaded from environment variables."""

    app_name: str
    app_version: str
    model_provider: str
    model_name: str
    model_api_key: str
    model_base_url: str
    model_timeout: int
    model_temperature: float
    model_max_tokens: int
    max_prompt_chars: int
    model_context_window: int
    log_level: str
    log_dir: Path

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "HarnessConfig":
        """Load configuration from .env and environment variables."""
        if env_path is not None:
            load_dotenv(dotenv_path=env_path, override=False)
        else:
            load_dotenv(override=False)

        provider = os.getenv("MODEL_PROVIDER", "qwen").strip().lower()
        defaults = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["qwen"])

        model_name = os.getenv("MODEL_NAME", "").strip() or defaults["model_name"]
        model_base_url = os.getenv("MODEL_BASE_URL", "").strip() or defaults["base_url"]

        return cls(
            app_name=os.getenv("APP_NAME", "Harness").strip(),
            app_version=os.getenv("APP_VERSION", "0.1.0").strip(),
            model_provider=provider,
            model_name=model_name,
            model_api_key=""
            if provider == "ollama"
            else os.getenv("MODEL_API_KEY", "").strip(),
            model_base_url=model_base_url,
            model_timeout=int(
                os.getenv("MODEL_TIMEOUT", "180" if provider == "ollama" else "60")
            ),
            model_temperature=float(os.getenv("MODEL_TEMPERATURE", "0")),
            model_max_tokens=int(os.getenv("MODEL_MAX_TOKENS", "4096")),
            max_prompt_chars=int(os.getenv("MAX_PROMPT_CHARS", "100000")),
            model_context_window=int(
                os.getenv(
                    "MODEL_CONTEXT_WINDOW", "4096" if provider == "ollama" else "128000"
                )
            ),
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
            log_dir=Path(os.getenv("LOG_DIR", "logs").strip()),
        )

    def masked_api_key(self) -> str:
        """Return a safely masked representation of the API key."""
        if self.model_provider == "ollama":
            return "Not required (local)"
        if not self.model_api_key:
            return "<not set>"
        if len(self.model_api_key) <= 8:
            return "****"
        return f"{self.model_api_key[:4]}...{self.model_api_key[-4:]}"
