"""Centralized Model Gateway for all LLM communication."""

from __future__ import annotations

import logging
import time
from enum import Enum
from typing import Any, Type, TypeVar

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from shared.config import HarnessConfig
from shared.logging import log_event
from shared.token_utils import extract_provider_token_usage

T = TypeVar("T", bound=BaseModel)


class ModelProvider(str, Enum):
    """Supported LLM providers."""

    OLLAMA = "ollama"
    QWEN = "qwen"
    DEEPSEEK = "deepseek"


class ModelInfo(BaseModel):
    """Public metadata about the configured model."""

    provider: str
    model_name: str
    base_url: str
    temperature: float
    max_tokens: int
    timeout: int
    context_window: int
    is_initialized: bool = False
    api_key_configured: bool = False


class ModelInvocationResult(BaseModel):
    """Standardized result from a Model Gateway invocation."""

    content: str | None = None
    structured_output: object | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float = 0.0
    model_name: str = ""
    provider: str = ""


class ModelGatewayError(Exception):
    """Raised when the Model Gateway encounters a configuration or provider error."""


class ModelGateway:
    """Centralized gateway for initializing and invoking LLMs."""

    def __init__(
        self, config: HarnessConfig, logger: logging.Logger | None = None
    ) -> None:
        self._config = config
        self._logger = logger or logging.getLogger("harness")
        self._model: ChatOpenAI | None = None
        self._initialized = False

    def validate_config(self) -> tuple[bool, str | None]:
        """Validate model configuration without making network calls."""
        valid_providers = {p.value for p in ModelProvider}
        if self._config.model_provider not in valid_providers:
            return (
                False,
                f"Unsupported MODEL_PROVIDER '{self._config.model_provider}'. "
                f"Supported providers: {', '.join(sorted(valid_providers))}.",
            )
        if self._config.model_provider == "ollama":
            from urllib.parse import urlsplit

            url = urlsplit(self._config.model_base_url)
            if (
                url.scheme != "http"
                or url.hostname not in {"127.0.0.1", "localhost", "::1"}
                or url.username
                or url.path.rstrip("/") != "/v1"
            ):
                return False, "Use a loopback Ollama URL ending in /v1."
        elif not self._config.model_api_key:
            return (
                False,
                f"MODEL_API_KEY is not set for provider '{self._config.model_provider}'. "
                "Please set MODEL_API_KEY in your .env file.",
            )
        if not self._config.model_name:
            return False, "MODEL_NAME is not configured."
        if not self._config.model_base_url:
            return False, "MODEL_BASE_URL is not configured."
        return True, None

    def initialize_model(self) -> ChatOpenAI:
        """Initialize the LangChain chat model for the configured provider."""
        is_valid, err = self.validate_config()
        if not is_valid:
            raise ModelGatewayError(err or "Invalid model configuration.")

        local = self._config.model_provider == "ollama"
        self._model = ChatOpenAI(
            model=self._config.model_name,
            api_key=SecretStr("ollama" if local else self._config.model_api_key),
            **({"reasoning_effort": "none", "max_retries": 0} if local else {}),
            base_url=self._config.model_base_url,
            temperature=self._config.model_temperature,
            max_tokens=self._config.model_max_tokens,
            timeout=self._config.model_timeout,
        )
        self._initialized = True
        return self._model

    def get_model(self) -> ChatOpenAI:
        """Return the initialized chat model, initializing if needed."""
        if self._model is None or not self._initialized:
            return self.initialize_model()
        return self._model

    def get_model_info(self) -> ModelInfo:
        """Return non-sensitive metadata about the configured model."""
        return ModelInfo(
            provider=self._config.model_provider,
            model_name=self._config.model_name,
            base_url=self._config.model_base_url,
            temperature=self._config.model_temperature,
            max_tokens=self._config.model_max_tokens,
            timeout=self._config.model_timeout,
            context_window=self._config.model_context_window,
            is_initialized=self._initialized,
            api_key_configured=bool(self._config.model_api_key),
        )

    async def invoke_model(
        self,
        messages: list[BaseMessage] | str,
        *,
        session_id: str | None = None,
        request_id: str | None = None,
    ) -> ModelInvocationResult:
        """Invoke the configured LLM asynchronously and return standardized result."""
        model = self.get_model()
        start = time.perf_counter()
        try:
            response = await model.ainvoke(messages)
            latency_ms = (time.perf_counter() - start) * 1000.0
            usage = extract_provider_token_usage(response)
            content = (
                response.content
                if isinstance(response.content, str)
                else str(response.content)
            )
            return ModelInvocationResult(
                content=content,
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                total_tokens=usage["total_tokens"],
                latency_ms=round(latency_ms, 2),
                model_name=self._config.model_name,
                provider=self._config.model_provider,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                logging.ERROR,
                f"Model invocation failed: {type(exc).__name__}",
                session_id=session_id,
                request_id=request_id,
                node_name="model_gateway",
                status="error",
                duration_ms=latency_ms,
                error_type=type(exc).__name__,
            )
            raise ModelGatewayError(
                f"Provider '{self._config.model_provider}' error: {exc}"
            ) from exc

    async def invoke_structured(
        self,
        schema: Type[T],
        messages: list[BaseMessage] | str,
        *,
        session_id: str | None = None,
        request_id: str | None = None,
    ) -> ModelInvocationResult:
        """Invoke the configured LLM with structured Pydantic output."""
        model = self.get_model()
        structured_llm = model.with_structured_output(schema, include_raw=True)
        start = time.perf_counter()
        try:
            result: dict[str, Any] = await structured_llm.ainvoke(messages)
            latency_ms = (time.perf_counter() - start) * 1000.0

            parsed = result.get("parsed")
            raw = result.get("raw")
            parsing_error = result.get("parsing_error")

            if parsing_error is not None or parsed is None:
                raise ModelGatewayError(
                    f"Structured output parsing failed: {parsing_error}"
                )

            usage = extract_provider_token_usage(raw)
            return ModelInvocationResult(
                structured_output=parsed,
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                total_tokens=usage["total_tokens"],
                latency_ms=round(latency_ms, 2),
                model_name=self._config.model_name,
                provider=self._config.model_provider,
            )
        except ModelGatewayError:
            raise
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                logging.ERROR,
                f"Structured model invocation failed: {type(exc).__name__}",
                session_id=session_id,
                request_id=request_id,
                node_name="model_gateway",
                status="error",
                duration_ms=latency_ms,
                error_type=type(exc).__name__,
            )
            raise ModelGatewayError(
                f"Provider '{self._config.model_provider}' error: {exc}"
            ) from exc
