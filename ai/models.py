"""Pydantic v2 models for the Request Analyzer."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class IntentCategory(str, Enum):
    """Supported user intent categories."""

    CREATE = "CREATE"
    READ = "READ"
    UNDERSTAND = "UNDERSTAND"
    EXPLAIN = "EXPLAIN"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    DEBUG = "DEBUG"
    REVIEW = "REVIEW"
    EXECUTE = "EXECUTE"
    INSTALL = "INSTALL"
    CONFIGURE = "CONFIGURE"
    RESEARCH = "RESEARCH"
    PLAN = "PLAN"
    GENERAL_QUERY = "GENERAL_QUERY"
    MIXED = "MIXED"


class ComplexityLevel(str, Enum):
    """Task complexity classification."""

    SIMPLE = "SIMPLE"
    MODERATE = "MODERATE"
    COMPLEX = "COMPLEX"
    HIGHLY_COMPLEX = "HIGHLY_COMPLEX"


class AnalysisStatus(str, Enum):
    """Lifecycle status of a request analysis."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class RequestInput(BaseModel):
    """Incoming user request payload."""

    prompt: str = Field(..., min_length=1, description="Raw natural-language user prompt.")
    session_id: str = Field(..., description="Active session identifier.")


class RequestMetadata(BaseModel):
    """Metadata associated with a single request."""

    request_id: str = Field(..., description="Unique request identifier.")
    session_id: str = Field(..., description="Active session identifier.")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    raw_char_count: int = Field(..., ge=0)
    normalized_char_count: int = Field(default=0, ge=0)
    estimated_input_tokens: int = Field(default=0, ge=0)
    chunked: bool = Field(default=False, description="Whether large-prompt chunking was used.")


class IntentAnalysis(BaseModel):
    """Structured intent classification output."""

    primary_intent: IntentCategory = Field(..., description="Primary user objective.")
    secondary_intents: list[IntentCategory] = Field(
        default_factory=list, description="Additional supporting or secondary intents."
    )
    explanation: str = Field(..., description="Reasoning behind the intent classification.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0 and 1.")
    ambiguities: list[str] = Field(
        default_factory=list, description="Unclear or underspecified aspects of the request."
    )


class ExtractedEntities(BaseModel):
    """Structured entities extracted from the user prompt."""

    projects: list[str] = Field(default_factory=list)
    repositories: list[str] = Field(default_factory=list)
    directories: list[str] = Field(default_factory=list)
    files: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    frameworks: list[str] = Field(default_factory=list)
    libraries: list[str] = Field(default_factory=list)
    databases: list[str] = Field(default_factory=list)
    model_providers: list[str] = Field(default_factory=list)
    apis_and_protocols: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    services: list[str] = Field(default_factory=list)


class Operation(BaseModel):
    """A single logical operation planned (not executed) from the request."""

    operation_id: str = Field(..., description="Unique operation identifier, e.g. op_001.")
    action: IntentCategory = Field(..., description="Action category for this operation.")
    target: str = Field(..., description="Target file, component, or system.")
    description: str = Field(..., description="Clear description of what needs to be done.")
    priority: int = Field(default=1, ge=1, description="Execution priority (1 = highest).")
    dependencies: list[str] = Field(
        default_factory=list, description="List of operation_ids this operation depends on."
    )
    required_capabilities: list[str] = Field(
        default_factory=list, description="Capabilities needed (e.g. file_read, llm_analysis)."
    )
    modifies_environment: bool = Field(
        default=False, description="Whether this operation would modify files or environment."
    )
    requires_approval: bool = Field(
        default=False, description="Whether user approval is recommended before execution."
    )


class OperationList(BaseModel):
    """Wrapper model for structured LLM output of operations."""

    operations: list[Operation] = Field(default_factory=list)


class ComplexityAnalysis(BaseModel):
    """Complexity assessment of the request."""

    level: ComplexityLevel = Field(..., description="Overall complexity classification.")
    explanation: str = Field(..., description="Factors contributing to the complexity level.")


class RequestConstraints(BaseModel):
    """Requirements, restrictions, and assumptions extracted from the prompt."""

    functional_requirements: list[str] = Field(default_factory=list)
    technical_requirements: list[str] = Field(default_factory=list)
    user_preferences: list[str] = Field(default_factory=list)
    explicit_restrictions: list[str] = Field(default_factory=list)
    expected_outputs: list[str] = Field(default_factory=list)
    performance_requirements: list[str] = Field(default_factory=list)
    security_requirements: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class RequestAnalysis(BaseModel):
    """Complete structured analysis ready for future Agent Orchestrator consumption."""

    metadata: RequestMetadata
    raw_prompt: str
    normalized_prompt: str
    intent: IntentAnalysis
    entities: ExtractedEntities
    operations: list[Operation] = Field(default_factory=list)
    complexity: ComplexityAnalysis
    constraints: RequestConstraints
    ambiguities: list[str] = Field(default_factory=list)
    recommended_next_action: str = Field(
        ..., description="Recommended next step for the orchestrator or user."
    )


class AnalysisResponse(BaseModel):
    """Final response returned to the CLI."""

    success: bool
    status: AnalysisStatus
    analysis: RequestAnalysis | None = None
    error_message: str | None = None
    validation_errors: list[str] = Field(default_factory=list)
    token_usage: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
