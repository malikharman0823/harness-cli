"""Offline Stage 2 integration tests. No provider, subprocess or filesystem tools."""

import asyncio
from contextlib import nullcontext
from unittest.mock import AsyncMock, patch

import pytest

import main
from ai import models as m
from ai.agents import Agent, AgentCapability, AgentMessage, MessageBus
from ai.gateway import ModelInvocationResult
from ai.orchestrator import Orchestrator
from ai.processes import Process, ProcessManager

pytestmark = pytest.mark.asyncio


def op(key, *deps, action="READ", caps=(), priority=1):
    return m.Operation(
        operation_id=key,
        target=key,
        description="Do " + key,
        action=action,
        dependencies=deps,
        required_capabilities=caps,
        priority=priority,
    )


def request(*ops, level="SIMPLE"):
    return m.AnalysisResponse(
        success=True,
        status="COMPLETED",
        analysis=m.RequestAnalysis(
            metadata=m.RequestMetadata(
                request_id="r", session_id="s", raw_char_count=4
            ),
            raw_prompt="demo",
            normalized_prompt="demo",
            intent=m.IntentAnalysis(
                primary_intent="REVIEW", explanation="Review Go", confidence=1
            ),
            entities=m.ExtractedEntities(languages=["Go"]),
            operations=ops,
            complexity=m.ComplexityAnalysis(level=level, explanation="fixture"),
            constraints=m.RequestConstraints(),
            recommended_next_action="Review",
        ),
    )


@pytest.mark.parametrize(
    "ops",
    [
        [op("a"), op("a")],
        [op("a", "missing")],
        [op("a", "b"), op("b", "a")],
        [op("a", "a")],
        [op("a"), op("b", "a", "a")],
    ],
)
async def test_invalid_plans(ops):
    demo = Orchestrator()
    with pytest.raises(ValueError):
        demo.create_plan(request(*ops))
    state = (await demo.submit_request(request(*ops))).execution
    assert state.status == "FAILED" and state.errors[0].error_type == "PLANNING_ERROR"
    assert not state.assignments


async def test_registration_and_private_mail():
    demo = Orchestrator(max_depth=1, max_children=1, max_agents=11)
    demo.initialize()
    reg = demo.registry
    assert len(reg.list_agents()) == 9
    parent = reg.find_agents_by_capability(["go", "code_review", "static_analysis"])[
        0
    ].agent_id
    child = Agent(
        agent_name="Assistant",
        parent_agent_id=parent,
        capabilities=[AgentCapability(name="special")],
    )
    key = reg.register_agent(child)
    with pytest.raises(ValueError):
        reg.register_agent(child)
    with pytest.raises(ValueError):
        reg.register_agent(
            child.model_copy(update={"agent_id": "deep", "parent_agent_id": key})
        )
    with pytest.raises(ValueError):
        reg.unregister_agent(parent)
    with pytest.raises(ValueError):
        reg.update_agent_status(key, "RUNNING")
    bus = MessageBus("e", reg, demo.event)
    for k in (parent, key):
        bus.subscribe(k, "a")
    msg = AgentMessage(
        execution_id="e",
        sender_agent_id=parent,
        receiver_agent_id=key,
        task_id="a",
        conversation_id="thread",
        content="demo",
        message_type="HANDOFF",
        parent_agent_id=parent,
    )
    for change in (
        {"execution_id": "wrong"},
        {"receiver_agent_id": reg.list_agents()[0].agent_id},
    ):
        with pytest.raises(ValueError):
            await bus.send_message(msg.model_copy(update=change))
    await bus.send_message(msg)
    assert (await bus.receive_message(key, "a")).status == "RECEIVED"
    assert bus.get_message_history(parent)[0].message_id == msg.message_id
    with pytest.raises(ValueError):
        await bus.send_message(msg)
    await bus.broadcast_message(msg)
    assert (await bus.receive_message(key, "a")).content == "demo"
    bus.unsubscribe(key, "a")
    reg.unregister_agent(key)


async def test_diamond_and_assignment():
    started = set()
    both = asyncio.Event()

    async def run(task):
        key = task.task_id
        if key in ("b", "c"):
            assert "a" in started
            started.add(key)
            if {"b", "c"} <= started:
                both.set()
            await asyncio.wait_for(both.wait(), 2)
        if key == "d":
            assert both.is_set()
        started.add(key)
        return key

    demo = Orchestrator(runner=run)
    state = (
        await demo.submit_request(
            request(
                op("a"),
                op("b", "a", caps=["go", "code_review", "static_analysis"]),
                op("c", "a", caps=["testing"]),
                op("d", "b", "c"),
            )
        )
    ).execution
    messages = demo.runs[state.execution_id].bus.history.values()
    assert any(m.message_type == "HANDOFF" and m.status == "RECEIVED" for m in messages)
    assert state.plan.parallel_groups == [["a"], ["b", "c"], ["d"]]
    assert state.status == "COMPLETED" and len(state.assignments) == 4
    assert (
        demo.registry.get_agent(state.tasks["b"].agent_id).agent_name == "Code Review"
    )
    assert all(
        p.operating_system_pid is None and p.duration >= 0 and p.status == "COMPLETED"
        for p in demo.list_processes()
    )


async def test_priority_and_serial_dependencies():
    runner = AsyncMock(return_value="done")
    demo = Orchestrator(runner=runner)
    state = (
        await demo.submit_request(
            request(op("a", priority=4), op("b", "a"), op("c", "b"), op("x"))
        )
    ).execution
    assert [x.task_id for x in state.assignments] == ["x", "a", "b", "c"]
    assert runner.await_count == 4


async def test_blocked():
    demo = Orchestrator()
    state = (
        await demo.submit_request(request(op("a", caps=["unknown"]), op("b", "a")))
    ).execution
    assert state.status == "BLOCKED"
    assert [e.error_type for e in state.errors] == ["AGENT_ERROR", "DEPENDENCY_ERROR"]
    assert demo.get_task_status("b") == "BLOCKED"


@pytest.mark.parametrize(
    "action,attempts,status", [("READ", 2, "COMPLETED"), ("DELETE", 1, "FAILED")]
)
async def test_retries(action, attempts, status, caplog):
    runner = AsyncMock(side_effect=[ConnectionError("secret-value"), "ok"])
    demo = Orchestrator(runner=runner)
    response = request(op("a", action=action))
    if action == "DELETE":
        assert (await demo.submit_request(response)).execution.status == "BLOCKED"
        runner.assert_not_called()
    state = (await demo.submit_request(response, approved=True)).execution
    assert runner.await_count == attempts and state.status == status
    assert (
        state.errors[0].process_id
        and "ConnectionError" in state.errors[0].traceback_reference
    )
    assert "secret-value" not in caplog.text
    assert demo.list_processes()[0].status == "FAILED"


async def test_process_tree():
    manager = ProcessManager("e", lambda *args, **kw: None)
    parent = manager.register_process(
        Process(
            execution_id="e",
            agent_id="a",
            task_id="a",
            process_type="os",
            operating_system_pid=123,
        )
    )
    assert not manager.terminate_process(parent)
    child = manager.register_process(
        Process(execution_id="e", agent_id="b", task_id="b", parent_process_id=parent)
    )
    assert manager.get_process_tree() == {parent: {child: {}}}
    with pytest.raises(ValueError):
        manager.update_process_status(child, "COMPLETED")
    await manager.monitor_process(child, AsyncMock(return_value="ok"), None)
    assert manager.get_process(child).exit_code == 0


@pytest.mark.parametrize("cancel", [True, False])
async def test_stop(cancel):
    started = asyncio.Event()

    async def slow(task):
        started.set()
        await asyncio.Event().wait()

    demo = Orchestrator(runner=slow, timeout=3 if cancel else 0.3)
    job = demo.start(request(op("a"), op("b", "a")))
    await asyncio.wait_for(started.wait(), 2)
    assert not demo.cancel_execution("wrong")
    if cancel:
        assert demo.cancel_execution(demo.current_id)
    state = (await asyncio.wait_for(job, 2)).execution
    assert state.status == ("CANCELLED" if cancel else "FAILED")
    assert not demo.cancel_execution(state.execution_id)
    assert demo.list_processes()[0].status == "STOPPED"
    assert len(demo.registry.get_available_agents()) == 9
    assert state.tasks["b"].status == ("CANCELLED" if cancel else "BLOCKED")
    if not cancel:
        assert state.errors[0].error_type == "TIMEOUT_ERROR"


@pytest.mark.parametrize("approval", ["yes", "no", "cancel"])
async def test_cli_analysis_to_demo(approval, tmp_path, capsys):
    a = request(
        op("read"), op("fix", "read", action="UPDATE"), level="COMPLEX"
    ).analysis
    answers = {
        type(x): x
        for x in (
            a.intent,
            a.entities,
            m.OperationList(operations=a.operations),
            a.complexity,
            a.constraints,
        )
    }

    async def invoke(schema, messages, **kwargs):
        return ModelInvocationResult(structured_output=answers[schema])

    prompts = iter(
        [
            "review and fix",
            *(["yes", "/cancel"] if approval == "cancel" else [approval]),
            "/execution",
            "/plan",
            "/tasks",
            "/agents",
            "/processes",
            "/errors",
            "/exit",
        ]
    )

    async def keyboard(prompt):
        value = next(prompts)
        if value == "/execution":
            await asyncio.wait_for(demo.active, 4)
        return value

    demo = Orchestrator(runner=AsyncMock(return_value="simulated"))
    with (
        patch.dict(
            "os.environ",
            {"MODEL_API_KEY": "synthetic", "COLUMNS": "140", "LOG_DIR": str(tmp_path)},
            clear=True,
        ),
        patch("shared.config.load_dotenv"),
        patch("main.setup_logging", return_value=main.logging.getLogger("test")),
        patch("cli.terminal.Orchestrator", return_value=demo),
        patch("cli.terminal.patch_stdout", nullcontext),
        patch("cli.terminal.PromptSession") as session,
        patch.object(main.ModelGateway, "initialize_model"),
        patch.object(main.ModelGateway, "invoke_structured", side_effect=invoke),
    ):
        session.return_value.prompt_async = keyboard
        await main.async_main()
    out = capsys.readouterr().out
    assert "SIMULATION ONLY" in out and "inspect-fix" in out
    assert "Exiting Harness" in out
    assert (
        demo.get_execution_status()
        == {"yes": "COMPLETED", "no": "BLOCKED", "cancel": "CANCELLED"}[approval]
    )
    assert len(demo.list_processes()) == (3 if approval == "yes" else 0)


async def test_explicit_order_wins_over_target_inference():
    first = op("write", "read", action="UPDATE")
    second = op("read")
    first.target = second.target = "main.go"
    assert Orchestrator.create_plan(request(first, second)).execution_order == [
        "read",
        "write",
    ]


async def test_approval_for_write_capability_even_when_miscategorized():
    response = request(op("a", caps=["file_write"]))
    assert Orchestrator.create_plan(response).approval_requirements == ["a"]


async def test_structured_events_exclude_exception_content():
    import json
    import logging
    from io import StringIO
    from shared.logging import StructuredFormatter

    output = StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(StructuredFormatter())
    logger = logging.Logger("isolated", level=logging.INFO)
    logger.addHandler(handler)
    demo = Orchestrator(
        logger, runner=AsyncMock(side_effect=RuntimeError("private-test-key"))
    )
    state = (await demo.submit_request(request(op("review")))).execution
    events = [json.loads(line) for line in output.getvalue().splitlines()]
    error = next(e for e in events if e["message"] == "Error registered")
    assert error["execution_id"] == state.execution_id
    assert error["task_id"] == "review" and error["agent_id"] and error["process_id"]
    assert error["session_id"] == "s" and error["request_id"] == "r"
    assert "RuntimeError" in error["traceback_reference"]
    assert "private-test-key" not in output.getvalue()
