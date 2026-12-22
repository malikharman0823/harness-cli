"""Unique identifier generation utilities for Harness."""

from __future__ import annotations

import uuid


def generate_session_id() -> str:
    """Generate a unique session identifier."""
    return f"session_{uuid.uuid4().hex[:8]}"


def generate_request_id() -> str:
    """Generate a unique request identifier."""
    return f"req_{uuid.uuid4().hex[:10]}"


def generate_message_id() -> str:
    """Generate a unique message identifier."""
    return f"msg_{uuid.uuid4().hex[:10]}"


def generate_operation_id(index: int) -> str:
    """Generate a deterministic operation identifier within a request."""
    return f"op_{index:03d}"
