"""Test suite for Harness Stage 1 Request Analyzer and CLI components."""

from __future__ import annotations

from typing import Any, Type
from unittest.mock import AsyncMock

import pytest

from ai.analyzer import RequestAnalyzer
from ai.gateway import ModelGateway, ModelGatewayError, ModelInvocationResult
from ai.models import (
    AnalysisStatus,
    ComplexityAnalysis,
    ComplexityLevel,
    ExtractedEntities,
    IntentAnalysis,
    IntentCategory,
    Operation,
    OperationList,
    RequestConstraints,
)
from cli.session import SessionManager
from shared.config import HarnessConfig


def _make_config(**overrides: Any) -> HarnessConfig:
    defaults = dict(
        app_name="Harness",
        app_version="0.1.0",
        model_provider="qwen",
        model_name="qwen-plus",
        model_api_key="test-key-1234",
        model_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model_timeout=60,
        model_temperature=0.0,
        model_max_tokens=4096,
        max_prompt_chars=100000,
        model_context_window=128000,
        log_level="INFO",
        log_dir="logs",
    )
    defaults.update(overrides)
    return HarnessConfig(**defaults)  # type: ignore[arg-type]


def _mock_gateway(responses_by_schema: dict[Type[Any], Any]) -> ModelGateway:
    config = _make_config()
    gateway = ModelGateway(config=config)

    async def fake_invoke_structured(schema: Type[Any], messages: Any, **kwargs: Any) -> ModelInvocationResult:
        obj = responses_by_schema[schema]
        if isinstance(obj, Exception):
            raise obj
        return ModelInvocationResult(
            structured_output=obj,
            input_tokens=50,
            output_tokens=30,
            total_tokens=80,
            latency_ms=10.0,
            model_name=config.model_name,
            provider=config.model_provider,
        )

    gateway.invoke_structured = AsyncMock(side_effect=fake_invoke_structured)  # type: ignore[method-assign]
    return gateway


@pytest.mark.asyncio
async def test_1_simple_request() -> None:
    """Test 1: Simple request -> EXPLAIN, SIMPLE."""
    gateway = _mock_gateway({
        IntentAnalysis: IntentAnalysis(
            primary_intent=IntentCategory.EXPLAIN,
            secondary_intents=[],
            explanation="User asks for an explanation of Python.",
            confidence=0.98,
            ambiguities=[],
        ),
        ExtractedEntities: ExtractedEntities(languages=["Python"]),
        OperationList: OperationList(operations=[]),
        ComplexityAnalysis: ComplexityAnalysis(
            level=ComplexityLevel.SIMPLE,
            explanation="Single conceptual question.",
        ),
        RequestConstraints: RequestConstraints(),
    })
    analyzer = RequestAnalyzer(gateway=gateway, config=_make_config())
    res = await analyzer.analyze("Explain what Python is.", session_id="session_test1")

    assert res.success is True
    assert res.status == AnalysisStatus.COMPLETED
    assert res.analysis is not None
    assert res.analysis.intent.primary_intent == IntentCategory.EXPLAIN
    assert res.analysis.complexity.level == ComplexityLevel.SIMPLE


@pytest.mark.asyncio
async def test_2_file_operation_request() -> None:
    """Test 2: File operation request -> UNDERSTAND, READ+EXPLAIN, target main.go."""
    gateway = _mock_gateway({
        IntentAnalysis: IntentAnalysis(
            primary_intent=IntentCategory.UNDERSTAND,
            secondary_intents=[IntentCategory.READ, IntentCategory.EXPLAIN],
            explanation="User wants to read main.go and understand its functions.",
            confidence=0.95,
        ),
        ExtractedEntities: ExtractedEntities(files=["main.go"], languages=["Go"]),
        OperationList: OperationList(operations=[
            Operation(
                operation_id="op_001",
                action=IntentCategory.READ,
                target="main.go",
                description="Read main.go",
                priority=1,
            ),
            Operation(
                operation_id="op_002",
                action=IntentCategory.EXPLAIN,
                target="main.go",
                description="Explain functions in main.go",
                priority=2,
                dependencies=["op_001"],
            ),
        ]),
        ComplexityAnalysis: ComplexityAnalysis(
            level=ComplexityLevel.SIMPLE,
            explanation="Single file read and explanation.",
        ),
        RequestConstraints: RequestConstraints(),
    })
    analyzer = RequestAnalyzer(gateway=gateway, config=_make_config())
    res = await analyzer.analyze("Read main.go and explain its functions.", session_id="session_test2")

    assert res.success is True
    assert res.analysis is not None
    assert res.analysis.intent.primary_intent == IntentCategory.UNDERSTAND
    assert "main.go" in res.analysis.entities.files
    assert [op.action for op in res.analysis.operations] == [IntentCategory.READ, IntentCategory.EXPLAIN]


@pytest.mark.asyncio
async def test_3_multiple_dependent_operations() -> None:
    """Test 3: Multiple operations -> DEBUG primary, READ/UNDERSTAND/UPDATE secondary."""
    gateway = _mock_gateway({
        IntentAnalysis: IntentAnalysis(
            primary_intent=IntentCategory.DEBUG,
            secondary_intents=[IntentCategory.READ, IntentCategory.UNDERSTAND, IntentCategory.UPDATE],
            explanation="User wants to debug and fix a Go database connection error.",
            confidence=0.94,
        ),
        ExtractedEntities: ExtractedEntities(languages=["Go"]),
        OperationList: OperationList(operations=[
            Operation(operation_id="op_001", action=IntentCategory.READ, target="Go project", description="Read project", priority=1),
            Operation(operation_id="op_002", action=IntentCategory.DEBUG, target="Database connection", description="Find error", priority=2, dependencies=["op_001"]),
            Operation(operation_id="op_003", action=IntentCategory.UPDATE, target="Source file", description="Fix code", priority=3, dependencies=["op_002"], modifies_environment=True, requires_approval=True),
        ]),
        ComplexityAnalysis: ComplexityAnalysis(level=ComplexityLevel.MODERATE, explanation="Multi-step debugging."),
        RequestConstraints: RequestConstraints(),
    })
    analyzer = RequestAnalyzer(gateway=gateway, config=_make_config())
    res = await analyzer.analyze(
        "Read my Go project, find the database connection error and fix the code.",
        session_id="session_test3",
    )

    assert res.success is True
    assert res.analysis is not None
    assert res.analysis.intent.primary_intent == IntentCategory.DEBUG
    assert len(res.analysis.operations) == 3
    assert res.analysis.operations[2].dependencies == ["op_002"]


@pytest.mark.asyncio
async def test_4_technology_constraints() -> None:
    """Test 4: Technology constraints and negative constraints."""
    gateway = _mock_gateway({
        IntentAnalysis: IntentAnalysis(
            primary_intent=IntentCategory.CREATE,
            secondary_intents=[],
            explanation="Build AI system with specific tech stack.",
            confidence=0.92,
        ),
        ExtractedEntities: ExtractedEntities(
            languages=["Python", "Go"],
            databases=["Supabase"],
        ),
        OperationList: OperationList(operations=[
            Operation(operation_id="op_001", action=IntentCategory.CREATE, target="AI system", description="Build in Python", priority=1),
        ]),
        ComplexityAnalysis: ComplexityAnalysis(level=ComplexityLevel.COMPLEX, explanation="Multi-language architecture."),
        RequestConstraints: RequestConstraints(
            technical_requirements=["AI system in Python", "CLI in Go", "Database in Supabase"],
            explicit_restrictions=["Do not use Docker"],
        ),
    })
    analyzer = RequestAnalyzer(gateway=gateway, config=_make_config())
    res = await analyzer.analyze(
        "Build the AI system in Python, use Go for the CLI and Supabase for the database. Do not use Docker.",
        session_id="session_test4",
    )

    assert res.success is True
    assert res.analysis is not None
    assert "Do not use Docker" in res.analysis.constraints.explicit_restrictions
    assert "Python" in res.analysis.entities.languages


@pytest.mark.asyncio
async def test_5_long_prompt_preserved() -> None:
    """Test 5: Long prompt is preserved without silent truncation."""
    long_prompt = "# Spec\n" + ("Requirement: preserve all details.\n" * 200) + "```python\nprint('ok')\n```"
    gateway = _mock_gateway({
        IntentAnalysis: IntentAnalysis(
            primary_intent=IntentCategory.PLAN,
            secondary_intents=[],
            explanation="Long specification.",
            confidence=0.9,
        ),
        ExtractedEntities: ExtractedEntities(languages=["Python"]),
        OperationList: OperationList(operations=[]),
        ComplexityAnalysis: ComplexityAnalysis(level=ComplexityLevel.COMPLEX, explanation="Large spec."),
        RequestConstraints: RequestConstraints(functional_requirements=["Preserve all details"]),
    })
    analyzer = RequestAnalyzer(gateway=gateway, config=_make_config())
    res = await analyzer.analyze(long_prompt, session_id="session_test5")

    assert res.success is True
    assert res.analysis is not None
    assert res.analysis.raw_prompt == long_prompt
    assert "print('ok')" in res.analysis.normalized_prompt


@pytest.mark.asyncio
async def test_6_ambiguous_request() -> None:
    """Test 6: Ambiguous request reports ambiguities without inventing files."""
    gateway = _mock_gateway({
        IntentAnalysis: IntentAnalysis(
            primary_intent=IntentCategory.DEBUG,
            secondary_intents=[],
            explanation="Request is too vague.",
            confidence=0.45,
            ambiguities=["Which project or language?", "What error is occurring?"],
        ),
        ExtractedEntities: ExtractedEntities(),
        OperationList: OperationList(operations=[]),
        ComplexityAnalysis: ComplexityAnalysis(level=ComplexityLevel.SIMPLE, explanation="Unclear scope."),
        RequestConstraints: RequestConstraints(),
    })
    analyzer = RequestAnalyzer(gateway=gateway, config=_make_config())
    res = await analyzer.analyze("Fix my project.", session_id="session_test6")

    assert res.success is True
    assert res.analysis is not None
    assert len(res.analysis.ambiguities) >= 1
    assert res.analysis.entities.files == []


@pytest.mark.asyncio
async def test_7_invalid_llm_response_controlled_failure() -> None:
    """Test 7: Malformed structured output results in controlled failure."""
    gateway = _mock_gateway({
        IntentAnalysis: ModelGatewayError("Structured output parsing failed: invalid JSON"),
    })
    analyzer = RequestAnalyzer(gateway=gateway, config=_make_config())
    res = await analyzer.analyze("Explain Python.", session_id="session_test7")

    assert res.success is False
    assert res.status == AnalysisStatus.FAILED
    assert res.error_message is not None
    assert "Structured output parsing failed" in res.error_message


def test_session_manager_history_and_reset() -> None:
    """Verify SessionManager message storage and reset."""
    session = SessionManager()
    orig_id = session.session_id
    session.add_message("req_1", "user", "Hello")
    assert len(session.get_messages()) == 1
    new_id = session.reset_session()
    assert new_id != orig_id
    assert len(session.get_messages()) == 0
