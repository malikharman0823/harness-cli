import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest

from ai.context import ContextEngine
from ai.environment import Environment
from ai.files import FileManager
from ai.guardrails import ApprovalManager, Recovery, evaluate
from ai.review import Regression, review
from ai.tools import ToolDefinition, ToolExecutionRequest
from ai.verification import Report, VerificationEngine, analyze, syntax
from ai.verification import TestEngine as Suite
from cli.terminal import HarnessTerminal


def test_effect(tmp_path):
    engine = VerificationEngine(NS(files=FileManager(tmp_path)))
    r = NS(tool_name="create_file", arguments=dict(path="a.py", content="x"))
    path = tmp_path / "a.py"
    for value in ["y", "x"]:
        path.write_text(value)
        assert asyncio.run(engine._check_file_changes(r, None, None)) == (value == "x")
    engine.publish(Report(execution_id="x"))
    assert asyncio.run(engine.verify_execution("x")).status == "SKIPPED"


def test_checks(tmp_path):
    for path in ("test.py", "foo_test.go", "a.test.ts"):
        (tmp_path / path).touch()
    assert len(Suite(FileManager(tmp_path), None).discover_tests()) == 3
    for ext in ("py", "json", "yaml"):
        assert syntax("a." + ext, "[")[0] == "FAILED"
    for output, status in [
        ("", "BLOCKED"),
        ("1 passed", "PASSED"),
        ("1 failed", "FAILED"),
        ("no tests ran", "SKIPPED"),
    ]:
        assert (
            Suite.collect_test_results(
                "pytest", dict(stdout=output, stderr="", exit_code=0)
            ).status
            == status
        )


def test_review(tmp_path):
    file = tmp_path / "example.py"
    file.write_text("pass")
    invoke = AsyncMock(
        return_value=NS(
            structured_output=dict(
                summary="ok", findings=[], suggestions=["add tests"]
            ),
            model_name="fake",
        )
    )
    files = FileManager(tmp_path, NS(invoke_structured=invoke))
    assert asyncio.run(review(files, "id", file.name)).suggestions == ["add tests"]
    invoke.return_value.structured_output = {}
    with pytest.raises(ValueError):
        asyncio.run(review(files, "id", file.name))
    invoke.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        asyncio.run(review(files, "id", file.name))
    assert file.read_text() == "pass"


def test_regression(tmp_path):
    a = tmp_path / "maths.py"
    a.write_text("def add():pass")
    (tmp_path / "test_a.py").write_text("import maths")
    reg = Regression(FileManager(tmp_path))
    before = reg.capture_baseline()
    a.write_text("def add():return 2")
    data = reg.generate_regression_report(before, [a.name])
    assert data["affected_tests"] == ["test_a.py"] and not data["removed_interfaces"]
    a.write_text("def plus():return 2")
    assert reg.generate_regression_report(before, [a.name])["removed_interfaces"] == [
        "maths.py:add"
    ]


def test_consent(tmp_path):
    tool = ToolDefinition(
        name="delete_file",
        permissions=("file_delete",),
        category="file",
        description="remove",
        input_schema={},
    )
    req = ToolExecutionRequest(
        tool_name=tool.name,
        arguments={"path": "file"},
        agent_id="agent",
        request_id="r",
        task_id="t",
        workflow_id="w",
    )
    policy = evaluate(req, tool, FileManager(tmp_path))
    assert policy.risk_level == "HIGH" and policy.approval_required
    for actor, ttl, status in [
        ("agent", 60, "REJECTED"),
        ("user", 0, "EXPIRED"),
        ("user", 60, "APPROVED"),
    ]:
        manager = ApprovalManager(("user", "p"), tmp_path)
        manager.create_approval(req, tool, policy, ttl)
        assert manager.approve_operation(req, tool, actor).decision == status
    req.arguments["path"] = "id_rsa"
    assert not evaluate(req, tool, FileManager(tmp_path)).allowed


def test_recovery():
    rec = Recovery()
    req = ToolExecutionRequest(
        tool_name="read_file",
        agent_id="a",
        request_id="r",
        task_id="t",
        workflow_id="w",
    )
    out = NS(
        security={},
        error="timeout",
        stderr="",
        verification={},
        artifacts=[],
        status="FAILED",
    )
    assert rec.plan(req, out).category == "TIMEOUT"
    env = NS(execute=AsyncMock(return_value=NS(execution_id="retry")))
    asyncio.run(rec.retry(env, req.execution_id, "file restored"))
    retry = env.execute.call_args.args[0]
    assert retry.approval_required and not rec.plan(retry, out).retry_allowed
    with pytest.raises(ValueError):
        asyncio.run(rec.retry(env, req.execution_id, "again"))
    assert not rec.plan(
        req.model_copy(update={"tool_name": "delete_file"}), out
    ).retry_allowed


def request(tool, **args):
    return ToolExecutionRequest(
        tool_name=tool,
        arguments=args,
        request_id="r",
        task_id="t",
        workflow_id="w",
        agent_id="operator",
    )


@pytest.mark.asyncio
async def test_effects_and_recovery(tmp_path):
    approve = AsyncMock(return_value=True)
    env = Environment(tmp_path, ContextEngine(), approve)
    store = env.context.store
    first = await env.execute(request("read_file", path="lost.txt"))
    assert first.status == "FAILED" and first.recovery["retry_allowed"]
    (tmp_path / "lost.txt").write_text("found")
    retry = await env.executor.recovery.retry(env, first.execution_id, "restored file")
    assert retry.status == "COMPLETED" and retry.approval == "APPROVED"
    assert (await store.get("recovery_attempts", retry.execution_id))["parent"][
        "original"
    ] == first.execution_id
    created = await env.execute(
        request("create_file", path="app.py", content="print(42)")
    )
    assert created.verification["checks"]["tests"] == "SKIPPED"

    async def pretend(path: str, content: str):
        return {"path": path}

    definition, _ = env.registry.entries["update_file"]
    env.registry.entries["update_file"] = (definition, pretend)
    change = await env.execute(request("update_file", path="app.py", content="pass"))
    assert (
        change.status == "FAILED"
        and change.verification["checks"]["update_file"] == "FAILED"
    )
    assert (await store.get("verification_runs", change.execution_id))[
        "status"
    ] == "FAILED"
    for r in [
        request("execute_command", command=["rm", "file"]),
        request("read_file", path="../bad"),
        request("create_file", path="bad", content="password=neverwrite"),
    ]:
        denied = await env.execute(r)
        assert denied.security["outcome"] == "DENY"
    assert "neverwrite" not in str(store.data)
    assert not (tmp_path / "bad").exists()


@pytest.mark.asyncio
async def test_server_and_install(tmp_path):
    env = Environment(tmp_path, ContextEngine(), AsyncMock(return_value=True))
    (tmp_path / "index.html").write_text("ready")
    try:
        server = await env.execute(request("start_server"))
        assert server.verification["checks"]["start_server"] == "PASSED"
        await env.servers.stop_server(server.result["server_id"])
        assert not await env.checks._check_server(request("start_server"), server, None)
    finally:
        await env.close()
    probe = env.dependencies.report = AsyncMock()
    out = NS(result={"before": "[]"})
    for inventory in ['[{"name":"a","version":"1"}]', "[]"]:
        probe.return_value = {"exit_code": 0, "stdout": inventory}
        assert await env.checks._check_dependencies(
            request("install_dependency", manager="pip", name="a"), out, None
        ) == (inventory != "[]")


@pytest.mark.asyncio
async def test_static_diagnostics():
    box = NS(
        execute_in_sandbox=AsyncMock(
            side_effect=[
                dict(stdout="a.py:1:2: F401 unused", stderr="", exit_code=1),
                dict(
                    stdout="a.py:3:4: error: incompatible types", stderr="", exit_code=1
                ),
            ]
        )
    )
    checks, errors = await analyze("a.py", "pass", box)
    assert checks == {"syntax": "PASSED", "ruff": "FAILED", "mypy": "FAILED"}
    assert errors[0].code == "F401" and errors[1].line == 3


@pytest.mark.asyncio
async def test_cli_and_test_history(tmp_path):
    env = Environment(tmp_path, ContextEngine(), AsyncMock(return_value=True))
    fixture = tmp_path / "test_me.py"
    fixture.write_text("pass")
    box = NS(execute_in_sandbox=AsyncMock(), close=AsyncMock())
    env.checks.fresh = lambda: box
    cli = HarnessTerminal.__new__(HarnessTerminal)
    cli.tools = env
    cli._display = Mock()
    for state in ["PASSED", "FAILED", "FAILED"]:
        box.execute_in_sandbox.return_value = dict(
            stdout=f"test_me.py::test_me {state}\nTOTAL 2 0 100%",
            stderr="",
            exit_code=int(state == "FAILED"),
        )
        await cli._tool_command("/test pytest test_me.py")
        last = list(env.executor.history.values())[-1]
        assert last.verification["status"] == state
        assert last.result["tests"]["coverage"] == 100
    reports = await env.context.store.rows("verification_runs")
    assert reports[1]["details"]["regression"]["new_failures"] == [
        "test_me.py::test_me"
    ]
    assert reports[2]["details"]["regression"]["preexisting"] == ["test_me.py::test_me"]
    box.execute_in_sandbox.side_effect = TimeoutError
    await cli._tool_command("/test-all unittest")
    assert (await env.context.store.rows("test_runs"))[-1]["status"] == "FAILED"
    for cmd in [
        "/verify",
        "/security",
        "/approvals",
        "/pending-approvals",
        "/regressions",
        "/recovery",
        "/review",
    ]:
        await cli._tool_command(cmd)
    assert cli._display.console.print.call_count == 7


@pytest.mark.parametrize(
    "runner,stdout",
    [
        ("unittest", "test_it (tests.T) ... ok\nRan 1 test in 0.1s\nOK"),
        ("go", '{"Test":"TestAdd","Action":"pass"}'),
        (
            "jest",
            '{"testResults":[{"assertionResults":[{"fullName":"adds","status":"passed"}]}]}',
        ),
        (
            "vitest",
            '{"testResults":[{"assertionResults":[{"fullName":"adds","status":"passed"}]}]}',
        ),
    ],
)
def test_formats(runner, stdout):
    assert (
        Suite.collect_test_results(
            runner, dict(stdout=stdout, stderr="", exit_code=0)
        ).passed
        == 1
    )


@pytest.mark.asyncio
async def test_update_with_approved_suite(tmp_path):
    approve = AsyncMock(return_value=True)
    env = Environment(tmp_path, ContextEngine(), approve)
    path = tmp_path / "module.py"
    path.write_text("x=1")
    (tmp_path / "test_module.py").write_text("import module")
    box = NS(
        execute_in_sandbox=AsyncMock(
            return_value=dict(
                stdout="test_module.py::test_x PASSED", stderr="", exit_code=0
            )
        ),
        close=AsyncMock(),
    )
    env.checks.fresh = lambda: box
    invalid = await env.execute(request("update_file", path=path.name, content="if"))
    assert invalid.verification["status"] == "FAILED" and path.read_text() == "x=1"
    assert await env.context.store.rows(
        "verification_findings", execution_id=invalid.execution_id
    )
    result = await env.execute(request("update_file", path=path.name, content="x=2"))
    assert result.verification["checks"]["tests"] == "PASSED"
    assert (await env.checks.verify_tests(result.execution_id)).status == "PASSED"
    assert approve.await_args.args[0].tool_name == "verify_tests"
    assert result.verification["details"]["tests"]["passed"] == 1
    approve.side_effect = [True, False]
    denied = await env.execute(request("update_file", path=path.name, content="x=3"))
    assert denied.verification["checks"]["tests"] == "BLOCKED"
    assert denied.status == "FAILED" and path.read_text() == "x=3"
    box.execute_in_sandbox.assert_awaited_once()


@pytest.mark.asyncio
async def test_review_findings(tmp_path):
    path = tmp_path / "a.py"
    path.write_text("x=123")
    finding = dict(
        file_path=path.name,
        line_range="1",
        severity="LOW",
        category="style",
        description="unclear name",
        reason="unexplained value",
        suggested_correction="use a meaningful name",
        confidence=0.8,
        evidence="potential",
    )
    gateway = NS(
        invoke_structured=AsyncMock(
            return_value=NS(
                model_name="fixture",
                structured_output=dict(
                    summary="one issue",
                    findings=[finding],
                    suggestions=["document units"],
                ),
            )
        )
    )
    env = Environment(tmp_path, ContextEngine(), AsyncMock(return_value=True), gateway)
    out = await env.execute(request("review_code", path=path.name))
    assert out.status == "COMPLETED"
    row = await env.context.store.get("code_reviews", out.execution_id)
    assert row["findings"][0]["evidence"] == "potential" and row["suggestions"] == [
        "document units"
    ]
    assert path.read_text() == "x=123"


@pytest.mark.asyncio
async def test_stopped_record_with_live_listener(tmp_path):
    env = Environment(tmp_path, ContextEngine(), AsyncMock(return_value=True))
    (tmp_path / "index.html").write_text("ready")
    server = await env.servers.start_server()
    key = server["server_id"]
    try:
        env.servers.servers[key]["status"] = "STOPPED"
        report = await env.checks.check(
            request("stop_server", server_id=key),
            NS(result=dict(server, status="STOPPED"), exit_code=None),
        )
        assert report.checks["stopped"] == "FAILED"
    finally:
        await env.servers.stop_server(key)
        await env.close()


def test_mixed_suite_baseline(tmp_path):
    regression = Regression(FileManager(tmp_path))

    def run(states):
        output = "\n".join(
            f"test_demo.py::{name} {state}" for name, state in zip("abc", states)
        )
        summary = Suite.collect_test_results(
            "pytest", dict(stdout=output, stderr="", exit_code=1)
        )
        return regression.compare_test_results("suite", summary)

    run(["PASSED", "FAILED", "SKIPPED"])
    result = run(["FAILED", "FAILED", "FAILED"])
    assert result["new_failures"] == ["test_demo.py::a"]
    assert result["preexisting"] == ["test_demo.py::b"]
