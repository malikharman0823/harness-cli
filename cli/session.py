"""Live terminal session and token counters. ContextEngine stores conversation records."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from ai.models import AnalysisResponse
from shared.ids import generate_message_id, generate_session_id


@dataclass
class ConversationMessage:
    """A single message in the conversation history."""

    message_id: str
    session_id: str
    request_id: str
    role: str
    content: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class SessionManager:
    """Manages in-memory session state, conversation history, and token totals."""

    def __init__(self, session_id: str | None = None) -> None:
        self.session_id: str = session_id or generate_session_id()
        self._messages: list[ConversationMessage] = []
        self._last_analysis: AnalysisResponse | None = None
        self.total_estimated_input_tokens: int = 0
        self.total_actual_input_tokens: int = 0
        self.total_actual_output_tokens: int = 0
        self.total_actual_tokens: int = 0
        self.request_count: int = 0

    def add_message(self, request_id: str, role: str, content: str) -> ConversationMessage:
        """Append a message to the current session history."""
        msg = ConversationMessage(
            message_id=generate_message_id(),
            session_id=self.session_id,
            request_id=request_id,
            role=role,
            content=content,
        )
        self._messages.append(msg)
        return msg

    def get_messages(self) -> list[ConversationMessage]:
        """Return all messages in the current session."""
        return list(self._messages)

    def clear_history(self) -> None:
        """Clear conversation messages while keeping the session ID."""
        self._messages.clear()

    def set_last_analysis(self, response: AnalysisResponse, estimated_input_tokens: int) -> None:
        """Store the most recent analysis and update session token counters."""
        self._last_analysis = response
        self.request_count += 1
        self.total_estimated_input_tokens += estimated_input_tokens

        usage = response.token_usage or {}
        if usage.get("input_tokens") is not None:
            self.total_actual_input_tokens += int(usage["input_tokens"])
        if usage.get("output_tokens") is not None:
            self.total_actual_output_tokens += int(usage["output_tokens"])
        if usage.get("total_tokens") is not None:
            self.total_actual_tokens += int(usage["total_tokens"])

    def get_last_analysis(self) -> AnalysisResponse | None:
        """Return the most recent AnalysisResponse, if any."""
        return self._last_analysis

    def reset_session(self) -> str:
        """Reset conversation history, analysis state, and generate a new session ID."""
        self.session_id = generate_session_id()
        self._messages.clear()
        self._last_analysis = None
        self.total_estimated_input_tokens = 0
        self.total_actual_input_tokens = 0
        self.total_actual_output_tokens = 0
        self.total_actual_tokens = 0
        self.request_count = 0
        return self.session_id
