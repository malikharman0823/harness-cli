"""LangGraph node implementations for the Request Analyzer workflow."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from typing import Any

from ai.gateway import ModelGateway, ModelGatewayError
from ai.models import (
    AnalysisResponse,
    AnalysisStatus,
    ComplexityAnalysis,
    ExtractedEntities,
    IntentAnalysis,
    IntentCategory,
    Operation,
    OperationList,
    RequestAnalysis,
    RequestConstraints,
    RequestMetadata,
)
from ai.prompts import (
    COMPLEXITY_ANALYSIS_PROMPT,
    CONSTRAINT_EXTRACTION_PROMPT,
    ENTITY_EXTRACTION_PROMPT,
    INTENT_ANALYSIS_PROMPT,
    OPERATION_IDENTIFICATION_PROMPT,
)
from ai.state import RequestAnalyzerState
from shared.config import HarnessConfig
from shared.logging import log_event
from shared.token_utils import estimate_tokens


def _accumulate_usage(current: dict[str, Any], result: Any) -> dict[str, Any]:
    """Accumulate provider-reported token usage without inventing missing values."""
    updated = dict(current)
    for key, attr in (
        ("input_tokens", "input_tokens"),
        ("output_tokens", "output_tokens"),
        ("total_tokens", "total_tokens"),
    ):
        val = getattr(result, attr, None)
        if val is not None:
            updated[key] = (updated.get(key) or 0) + val
    return updated


class RequestAnalyzerNodes:
    """Container for all Request Analyzer LangGraph nodes."""

    def __init__(
        self,
        gateway: ModelGateway,
        config: HarnessConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        self._gateway = gateway
        self._config = config
        self._logger = logger or logging.getLogger("harness")

    async def receive_prompt(self, state: RequestAnalyzerState) -> dict[str, Any]:
        """Node 1: Accept raw prompt, initialize metadata and state."""
        start = time.perf_counter()
        raw_prompt = state.get("raw_prompt", "")
        request_id = state.get("request_id", "")
        session_id = state.get("session_id", "")
        token_est = estimate_tokens(raw_prompt, self._config.model_name)

        metadata = RequestMetadata(
            request_id=request_id,
            session_id=session_id,
            timestamp=datetime.now(timezone.utc),
            raw_char_count=len(raw_prompt),
            estimated_input_tokens=token_est,
        )

        duration = (time.perf_counter() - start) * 1000.0
        log_event(
            self._logger,
            logging.INFO,
            "Request received",
            session_id=session_id,
            request_id=request_id,
            node_name="receive_prompt",
            status="completed",
            duration_ms=duration,
        )

        return {
            "input_token_estimate": token_est,
            "metadata": metadata,
            "validation_errors": [],
            "validation_retries": 0,
            "analysis_status": AnalysisStatus.PROCESSING,
            "model_usage": {"input_tokens": None, "output_tokens": None, "total_tokens": None},
            "execution_metadata": {"start_time": time.perf_counter()},
        }

    async def normalize_prompt(self, state: RequestAnalyzerState) -> dict[str, Any]:
        """Node 2: Deterministic Python normalization preserving code, paths, and constraints."""
        start = time.perf_counter()
        raw_prompt = state.get("raw_prompt", "")
        request_id = state.get("request_id", "")
        session_id = state.get("session_id", "")

        # Normalize line endings and collapse excessive blank lines (>2) while preserving indentation & code
        normalized = raw_prompt.replace("\r\n", "\n").replace("\r", "\n")
        normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()

        metadata = state.get("metadata")
        if metadata is not None:
            metadata = metadata.model_copy(update={"normalized_char_count": len(normalized)})

        duration = (time.perf_counter() - start) * 1000.0
        log_event(
            self._logger,
            logging.INFO,
            "Prompt normalized",
            session_id=session_id,
            request_id=request_id,
            node_name="normalize_prompt",
            status="completed",
            duration_ms=duration,
        )

        return {
            "normalized_prompt": normalized,
            "metadata": metadata,
        }

    async def analyze_intent(self, state: RequestAnalyzerState) -> dict[str, Any]:
        """Node 3: Use LLM to classify primary/secondary intents and ambiguities."""
        start = time.perf_counter()
        prompt_text = state.get("normalized_prompt") or state.get("raw_prompt", "")
        request_id = state.get("request_id", "")
        session_id = state.get("session_id", "")

        messages = INTENT_ANALYSIS_PROMPT.format_messages(prompt=prompt_text)
        try:
            result = await self._gateway.invoke_structured(
                IntentAnalysis,
                messages,
                session_id=session_id,
                request_id=request_id,
            )
            intent: IntentAnalysis = result.structured_output  # type: ignore[assignment]
            usage = _accumulate_usage(state.get("model_usage", {}), result)
            duration = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                logging.INFO,
                "Intent analysis completed",
                session_id=session_id,
                request_id=request_id,
                node_name="analyze_intent",
                status="completed",
                duration_ms=duration,
            )
            return {
                "intent_analysis": intent,
                "ambiguities": list(intent.ambiguities),
                "model_usage": usage,
            }
        except ModelGatewayError as exc:
            duration = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                logging.ERROR,
                f"Intent analysis failed: {exc}",
                session_id=session_id,
                request_id=request_id,
                node_name="analyze_intent",
                status="error",
                duration_ms=duration,
                error_type=type(exc).__name__,
            )
            return {
                "validation_errors": state.get("validation_errors", []) + [str(exc)],
                "analysis_status": AnalysisStatus.FAILED,
            }

    async def extract_entities(self, state: RequestAnalyzerState) -> dict[str, Any]:
        """Node 4: Extract project, technology, and operation entities."""
        if state.get("analysis_status") == AnalysisStatus.FAILED:
            return {}

        start = time.perf_counter()
        prompt_text = state.get("normalized_prompt") or state.get("raw_prompt", "")
        request_id = state.get("request_id", "")
        session_id = state.get("session_id", "")

        messages = ENTITY_EXTRACTION_PROMPT.format_messages(prompt=prompt_text)
        try:
            result = await self._gateway.invoke_structured(
                ExtractedEntities,
                messages,
                session_id=session_id,
                request_id=request_id,
            )
            entities: ExtractedEntities = result.structured_output  # type: ignore[assignment]
            usage = _accumulate_usage(state.get("model_usage", {}), result)
            duration = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                logging.INFO,
                "Entity extraction completed",
                session_id=session_id,
                request_id=request_id,
                node_name="extract_entities",
                status="completed",
                duration_ms=duration,
            )
            return {"extracted_entities": entities, "model_usage": usage}
        except ModelGatewayError as exc:
            duration = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                logging.ERROR,
                f"Entity extraction failed: {exc}",
                session_id=session_id,
                request_id=request_id,
                node_name="extract_entities",
                status="error",
                duration_ms=duration,
                error_type=type(exc).__name__,
            )
            return {
                "validation_errors": state.get("validation_errors", []) + [str(exc)],
                "analysis_status": AnalysisStatus.FAILED,
            }

    async def identify_operations(self, state: RequestAnalyzerState) -> dict[str, Any]:
        """Node 5: Break request into ordered logical operations with dependencies."""
        if state.get("analysis_status") == AnalysisStatus.FAILED:
            return {}

        start = time.perf_counter()
        prompt_text = state.get("normalized_prompt") or state.get("raw_prompt", "")
        request_id = state.get("request_id", "")
        session_id = state.get("session_id", "")
        intent = state.get("intent_analysis")
        primary_intent = intent.primary_intent.value if intent else IntentCategory.GENERAL_QUERY.value

        messages = OPERATION_IDENTIFICATION_PROMPT.format_messages(
            primary_intent=primary_intent,
            prompt=prompt_text,
        )
        try:
            result = await self._gateway.invoke_structured(
                OperationList,
                messages,
                session_id=session_id,
                request_id=request_id,
            )
            op_list: OperationList = result.structured_output  # type: ignore[assignment]
            usage = _accumulate_usage(state.get("model_usage", {}), result)
            duration = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                logging.INFO,
                "Operations identified",
                session_id=session_id,
                request_id=request_id,
                node_name="identify_operations",
                status="completed",
                duration_ms=duration,
            )
            return {"identified_operations": op_list.operations, "model_usage": usage}
        except ModelGatewayError as exc:
            duration = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                logging.ERROR,
                f"Operation identification failed: {exc}",
                session_id=session_id,
                request_id=request_id,
                node_name="identify_operations",
                status="error",
                duration_ms=duration,
                error_type=type(exc).__name__,
            )
            return {
                "validation_errors": state.get("validation_errors", []) + [str(exc)],
                "analysis_status": AnalysisStatus.FAILED,
            }

    async def analyze_complexity(self, state: RequestAnalyzerState) -> dict[str, Any]:
        """Node 6: Classify request complexity."""
        if state.get("analysis_status") == AnalysisStatus.FAILED:
            return {}

        start = time.perf_counter()
        prompt_text = state.get("normalized_prompt") or state.get("raw_prompt", "")
        request_id = state.get("request_id", "")
        session_id = state.get("session_id", "")
        ops = state.get("identified_operations", [])
        ambiguities = state.get("ambiguities", [])

        messages = COMPLEXITY_ANALYSIS_PROMPT.format_messages(
            operations_count=len(ops),
            ambiguities=", ".join(ambiguities) if ambiguities else "None",
            prompt=prompt_text,
        )
        try:
            result = await self._gateway.invoke_structured(
                ComplexityAnalysis,
                messages,
                session_id=session_id,
                request_id=request_id,
            )
            complexity: ComplexityAnalysis = result.structured_output  # type: ignore[assignment]
            usage = _accumulate_usage(state.get("model_usage", {}), result)
            duration = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                logging.INFO,
                "Complexity analyzed",
                session_id=session_id,
                request_id=request_id,
                node_name="analyze_complexity",
                status="completed",
                duration_ms=duration,
            )
            return {"complexity_analysis": complexity, "model_usage": usage}
        except ModelGatewayError as exc:
            duration = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                logging.ERROR,
                f"Complexity analysis failed: {exc}",
                session_id=session_id,
                request_id=request_id,
                node_name="analyze_complexity",
                status="error",
                duration_ms=duration,
                error_type=type(exc).__name__,
            )
            return {
                "validation_errors": state.get("validation_errors", []) + [str(exc)],
                "analysis_status": AnalysisStatus.FAILED,
            }

    async def identify_constraints(self, state: RequestAnalyzerState) -> dict[str, Any]:
        """Node 7: Extract requirements, preferences, and negative constraints."""
        if state.get("analysis_status") == AnalysisStatus.FAILED:
            return {}

        start = time.perf_counter()
        prompt_text = state.get("normalized_prompt") or state.get("raw_prompt", "")
        request_id = state.get("request_id", "")
        session_id = state.get("session_id", "")

        messages = CONSTRAINT_EXTRACTION_PROMPT.format_messages(prompt=prompt_text)
        try:
            result = await self._gateway.invoke_structured(
                RequestConstraints,
                messages,
                session_id=session_id,
                request_id=request_id,
            )
            constraints: RequestConstraints = result.structured_output  # type: ignore[assignment]
            usage = _accumulate_usage(state.get("model_usage", {}), result)
            duration = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                logging.INFO,
                "Constraints extracted",
                session_id=session_id,
                request_id=request_id,
                node_name="identify_constraints",
                status="completed",
                duration_ms=duration,
            )
            return {"constraints": constraints, "model_usage": usage}
        except ModelGatewayError as exc:
            duration = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                logging.ERROR,
                f"Constraint extraction failed: {exc}",
                session_id=session_id,
                request_id=request_id,
                node_name="identify_constraints",
                status="error",
                duration_ms=duration,
                error_type=type(exc).__name__,
            )
            return {
                "validation_errors": state.get("validation_errors", []) + [str(exc)],
                "analysis_status": AnalysisStatus.FAILED,
            }

    async def validate_analysis(self, state: RequestAnalyzerState) -> dict[str, Any]:
        """Node 8: Validate completeness, types, and operation dependency references."""
        start = time.perf_counter()
        request_id = state.get("request_id", "")
        session_id = state.get("session_id", "")
        errors = list(state.get("validation_errors", []))

        if state.get("analysis_status") != AnalysisStatus.FAILED:
            if state.get("intent_analysis") is None:
                errors.append("Missing intent_analysis.")
            if state.get("extracted_entities") is None:
                errors.append("Missing extracted_entities.")
            if state.get("complexity_analysis") is None:
                errors.append("Missing complexity_analysis.")
            if state.get("constraints") is None:
                errors.append("Missing constraints.")

            # Validate operation dependency references
            ops: list[Operation] = state.get("identified_operations", [])
            op_ids = {op.operation_id for op in ops}
            for op in ops:
                for dep in op.dependencies:
                    if dep not in op_ids:
                        errors.append(
                            f"Operation '{op.operation_id}' references unknown dependency '{dep}'."
                        )

        duration = (time.perf_counter() - start) * 1000.0
        status = "failed" if errors else "completed"
        log_event(
            self._logger,
            logging.WARNING if errors else logging.INFO,
            "Validation completed",
            session_id=session_id,
            request_id=request_id,
            node_name="validate_analysis",
            status=status,
            duration_ms=duration,
        )

        return {
            "validation_errors": errors,
            "analysis_status": AnalysisStatus.FAILED if errors else AnalysisStatus.COMPLETED,
        }

    async def finalize_request(self, state: RequestAnalyzerState) -> dict[str, Any]:
        """Node 9: Assemble final RequestAnalysis and AnalysisResponse."""
        start = time.perf_counter()
        request_id = state.get("request_id", "")
        session_id = state.get("session_id", "")
        exec_meta = state.get("execution_metadata", {})
        total_latency = (time.perf_counter() - exec_meta.get("start_time", start)) * 1000.0
        errors = state.get("validation_errors", [])
        usage = state.get("model_usage", {})

        if state.get("analysis_status") == AnalysisStatus.FAILED or errors:
            response = AnalysisResponse(
                success=False,
                status=AnalysisStatus.FAILED,
                analysis=None,
                error_message="; ".join(errors) if errors else "Request analysis failed.",
                validation_errors=errors,
                token_usage=usage,
                latency_ms=round(total_latency, 2),
            )
        else:
            intent = state["intent_analysis"]  # type: ignore[typeddict-item]
            ops = state.get("identified_operations", [])
            next_action = (
                f"Proceed to Orchestrator with {len(ops)} planned operation(s) "
                f"(Primary intent: {intent.primary_intent.value})."
                if ops
                else f"Respond directly to {intent.primary_intent.value} request."
            )

            analysis = RequestAnalysis(
                metadata=state["metadata"],  # type: ignore[typeddict-item]
                raw_prompt=state.get("raw_prompt", ""),
                normalized_prompt=state.get("normalized_prompt", ""),
                intent=intent,
                entities=state["extracted_entities"],  # type: ignore[typeddict-item]
                operations=ops,
                complexity=state["complexity_analysis"],  # type: ignore[typeddict-item]
                constraints=state["constraints"],  # type: ignore[typeddict-item]
                ambiguities=state.get("ambiguities", []),
                recommended_next_action=next_action,
            )
            response = AnalysisResponse(
                success=True,
                status=AnalysisStatus.COMPLETED,
                analysis=analysis,
                token_usage=usage,
                latency_ms=round(total_latency, 2),
            )

        duration = (time.perf_counter() - start) * 1000.0
        log_event(
            self._logger,
            logging.INFO,
            "Analysis finalized",
            session_id=session_id,
            request_id=request_id,
            node_name="finalize_request",
            status=response.status.value.lower(),
            duration_ms=duration,
        )

        return {"final_response": response}
