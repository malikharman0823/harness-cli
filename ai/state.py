"""LangGraph state definition for the Request Analyzer workflow."""

from __future__ import annotations

from typing import Any, TypedDict

from ai.models import (
    AnalysisResponse,
    AnalysisStatus,
    ComplexityAnalysis,
    ExtractedEntities,
    IntentAnalysis,
    Operation,
    RequestConstraints,
    RequestMetadata,
)


class RequestAnalyzerState(TypedDict, total=False):
    """Typed state passed between LangGraph nodes in the Request Analyzer."""

    request_id: str
    session_id: str
    raw_prompt: str
    normalized_prompt: str
    input_token_estimate: int
    metadata: RequestMetadata
    intent_analysis: IntentAnalysis | None
    extracted_entities: ExtractedEntities | None
    identified_operations: list[Operation]
    complexity_analysis: ComplexityAnalysis | None
    constraints: RequestConstraints | None
    ambiguities: list[str]
    validation_errors: list[str]
    validation_retries: int
    analysis_status: AnalysisStatus
    model_usage: dict[str, Any]
    execution_metadata: dict[str, Any]
    final_response: AnalysisResponse | None
