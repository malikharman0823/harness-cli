"""Public Request Analyzer interface."""

from __future__ import annotations

import logging
import re

from langgraph.graph import END, StateGraph

from ai import models
from ai.gateway import ModelGateway
from ai.models import AnalysisResponse, AnalysisStatus
from ai.nodes import RequestAnalyzerNodes
from ai.state import RequestAnalyzerState
from shared.config import HarnessConfig
from shared.ids import generate_request_id
from shared.logging import log_event
from shared.token_utils import estimate_tokens


class RequestAnalyzer:
    """High-level interface for analyzing natural-language user requests."""

    def __init__(
        self,
        gateway: ModelGateway,
        config: HarnessConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        self._config = config
        self._logger = logger or logging.getLogger("harness")
        nodes = RequestAnalyzerNodes(
            gateway=gateway, config=config, logger=self._logger
        )
        steps = (
            nodes.receive_prompt,
            nodes.normalize_prompt,
            nodes.analyze_intent,
            nodes.extract_entities,
            nodes.identify_operations,
            nodes.analyze_complexity,
            nodes.identify_constraints,
            nodes.validate_analysis,
            nodes.finalize_request,
        )
        graph = StateGraph(RequestAnalyzerState)
        for step in steps:
            graph.add_node(step.__name__, step)
        graph.set_entry_point(steps[0].__name__)
        for current, following in zip(steps, steps[1:]):
            graph.add_edge(current.__name__, following.__name__)
        graph.add_edge(steps[-1].__name__, END)
        self._graph = graph.compile()

    async def analyze(
        self,
        prompt: str,
        session_id: str,
        *,
        request_id: str | None = None,
    ) -> AnalysisResponse:
        """Analyze a user prompt and return a structured AnalysisResponse."""
        req_id = request_id or generate_request_id()

        if not prompt or not prompt.strip():
            return AnalysisResponse(
                success=False,
                status=AnalysisStatus.FAILED,
                error_message="Prompt cannot be empty.",
            )

        if len(prompt) > self._config.max_prompt_chars:
            return AnalysisResponse(
                success=False,
                status=AnalysisStatus.FAILED,
                error_message=(
                    f"Prompt length ({len(prompt):,} chars) exceeds configured limit "
                    f"of {self._config.max_prompt_chars:,} chars."
                ),
            )

        # A single explicit relative filename needs no model interpretation.
        match = re.fullmatch(
            r"(?i:(read|explain))[ \t]+(?:(?:[Tt]he[ \t]+)?[Ff]ile[ \t]+)?((?:[\w-]+[\\/])*[\w-]+(?:\.[\w-]+)+)",
            prompt.strip(),
        )
        if match:
            verb, path = match.groups()
            action = verb.upper()
            description = f"{verb.capitalize()} {path} from the workspace."
            return AnalysisResponse(
                success=True,
                status=AnalysisStatus.COMPLETED,
                analysis=models.RequestAnalysis(
                    metadata=models.RequestMetadata(
                        request_id=req_id,
                        session_id=session_id,
                        raw_char_count=len(prompt),
                        normalized_char_count=len(prompt.strip()),
                        estimated_input_tokens=estimate_tokens(
                            prompt, self._config.model_name
                        ),
                    ),
                    raw_prompt=prompt,
                    normalized_prompt=prompt.strip(),
                    intent=models.IntentAnalysis(
                        primary_intent=action, confidence=1, explanation=description
                    ),
                    entities=models.ExtractedEntities(files=[path]),
                    operations=[
                        models.Operation(
                            operation_id=verb.lower(),
                            action=action,
                            target=path,
                            description=description,
                            required_capabilities=["file_read", "llm_analysis"]
                            if action == "EXPLAIN"
                            else ["file_read"],
                        )
                    ],
                    complexity=models.ComplexityAnalysis(
                        level="SIMPLE", explanation="One workspace file."
                    ),
                    constraints=models.RequestConstraints(),
                    recommended_next_action=description,
                ),
            )

        try:
            final_state = await self._graph.ainvoke(
                {"request_id": req_id, "session_id": session_id, "raw_prompt": prompt}
            )
            response = final_state.get("final_response")
            if response is None:
                return AnalysisResponse(
                    success=False,
                    status=AnalysisStatus.FAILED,
                    error_message="Workflow completed without producing a final response.",
                )
            return response
        except Exception as exc:
            log_event(
                self._logger,
                logging.ERROR,
                f"Unexpected workflow error: {exc}",
                session_id=session_id,
                request_id=req_id,
                node_name="request_analyzer",
                status="error",
                error_type=type(exc).__name__,
            )
            return AnalysisResponse(
                success=False,
                status=AnalysisStatus.FAILED,
                error_message=f"Unexpected analyzer error: {exc}",
            )
