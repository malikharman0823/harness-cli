"""Token estimation and provider usage extraction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None  # type: ignore[assignment]


@dataclass
class TokenUsageReport:
    """Tracks estimated and provider-reported token usage."""

    estimated_input_tokens: int
    actual_input_tokens: int | None = None
    actual_output_tokens: int | None = None
    actual_total_tokens: int | None = None
    context_window: int = 128000

    @property
    def effective_input_tokens(self) -> int:
        """Return actual input tokens if available, otherwise estimated."""
        return (
            self.actual_input_tokens
            if self.actual_input_tokens is not None
            else self.estimated_input_tokens
        )

    @property
    def context_usage_percent(self) -> float:
        """Approximate percentage of context window used."""
        if self.context_window <= 0:
            return 0.0
        total = self.actual_total_tokens or self.effective_input_tokens
        return round((total / self.context_window) * 100.0, 2)

    @property
    def remaining_context_tokens(self) -> int:
        """Remaining estimated context capacity."""
        total = self.actual_total_tokens or self.effective_input_tokens
        return max(0, self.context_window - total)


def estimate_tokens(text: str, model_name: str = "gpt-4o") -> int:
    """Estimate token count for a text string using tiktoken or char fallback."""
    if not text:
        return 0
    if tiktoken is not None:
        try:
            encoding = tiktoken.encoding_for_model(model_name)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text, disallowed_special=()))
    # Fallback: ~4 characters per token
    return max(1, len(text) // 4)


def extract_provider_token_usage(response: Any) -> dict[str, int | None]:
    """Extract actual token usage from a LangChain AIMessage or response metadata."""
    usage: dict[str, int | None] = {
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
    }
    if response is None:
        return usage

    usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        usage["input_tokens"] = usage_meta.get("input_tokens")
        usage["output_tokens"] = usage_meta.get("output_tokens")
        usage["total_tokens"] = usage_meta.get("total_tokens")
        return usage

    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(token_usage, dict):
            usage["input_tokens"] = token_usage.get("prompt_tokens") or token_usage.get("input_tokens")
            usage["output_tokens"] = token_usage.get("completion_tokens") or token_usage.get("output_tokens")
            usage["total_tokens"] = token_usage.get("total_tokens")
    return usage
