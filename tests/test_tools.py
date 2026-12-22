import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ai.context import ContextEngine
from ai.tools import ToolError, ToolExecutionRequest, ToolExecutor, ToolRegistry

pytestmark = pytest.mark.asyncio


def request(name, **args):
    return ToolExecutionRequest(
        request_id="r",
        agent_id="operator",
        workflow_id="w",
        task_id="t",
        tool_name=name,
        arguments=args,
    )


def executor(registry, workspace, permissions):
    return ToolExecutor(
        registry,
        ContextEngine(),
        workspace,
        user=permissions,
        project=permissions,
        agents={"operator": permissions},
        approve=AsyncMock(return_value=True),
    )


async def test_policy():
    calls = []

    async def write(path: str):
        calls.append(path)
        return {"ok": True}

    registry = ToolRegistry()
    registry.bind(write, "file_write")
    with pytest.raises(ValueError):
        registry.bind(write, "file_write")
    e = executor(registry, SimpleNamespace(directory=lambda x: None), {"file_write"})
    assert (await e.execute(request("write", path=3))).status == "FAILED"
    registry.disable_tool("write")
    assert (await e.execute(request("write", path="a"))).status == "FAILED"
    registry.enable_tool("write")
    r = request("write", path="b")
    assert (await e.execute(r)).status == "COMPLETED"
    assert (await e.execute(r)).status == "FAILED"
    e.approve.return_value = False
    assert (await e.execute(request("write", path="c"))).approval == "REJECTED"
    e.project.clear()
    assert (await e.execute(request("write", path="d"))).status == "FAILED"
    assert calls == ["b"]
    assert e.get_execution_metrics()["successful"] == 1


async def test_files(tmp_path):
    from ai.files import FileManager

    f = FileManager(tmp_path)
    reg = ToolRegistry()
    f.register(reg)
    e = executor(reg, f, {"file_read", "file_write", "file_delete"})

    async def call(name, path, **args):
        return await e.execute(request(name, path=path, **args))

    assert (
        await call("create_file", "a.py", content="import os")
    ).status == "COMPLETED"
    assert (await call("inspect_file", "a.py")).result["imports"] == ["os"]
    result = await call("update_file", "a.py", content="print(1)")
    assert (tmp_path / result.artifacts[0]).read_text() == "import os"
    assert (await call("rename_file", "a.py", destination="b.py")).status == "COMPLETED"
    assert (await call("delete_file", "b.py")).status == "COMPLETED"
    assert not (tmp_path / "b.py").exists()
    for path in (
        "../x",
        ".env",
        "C:\\Windows\\a",
        "a:ads",
        ".git/config",
        "NUL",
        "a/../b",
    ):
        assert (await call("read_file", path)).status == "FAILED"
    for data in (b"abc\0", b"\x80"):
        (tmp_path / "x").write_bytes(data)
        assert (await call("read_file", "x")).status == "FAILED"


async def test_commands(tmp_path):
    import sys

    from ai.files import FileManager
    from ai.terminal import TerminalManager

    t = TerminalManager(FileManager(tmp_path))
    assert (await t.execute_command(["python", "--version"]))["exit_code"] == 0
    with pytest.raises(ToolError):
        await t.execute_command(["powershell", "-Command", "echo hello"])
    out = await t.run(
        [sys.executable, "-I", "-c", "import sys;print('ok');sys.exit('bad')"]
    )
    assert out["exit_code"] == 1 and "bad" in out["stderr"] and "ok" in out["stdout"]
    slow = [sys.executable, "-I", "-c", "import time;time.sleep(20)"]
    with pytest.raises(TimeoutError):
        await t.run(slow, timeout=0.1)
    job = asyncio.create_task(t.run(slow))
    await asyncio.sleep(0)
    assert t.terminate_process(t.list_processes()[-1]["process_id"])
    with pytest.raises(asyncio.CancelledError):
        await job


async def test_development(tmp_path):
    from ai.development import CodeExecutor, DependencyManager, ServerManager
    from ai.files import FileManager

    files = FileManager(tmp_path)
    (tmp_path / "requirements.txt").write_text("pytest>=8")
    (tmp_path / "package.json").write_text('{"dependencies":{"vite":"6"}}')
    (tmp_path / "go.mod").write_text("module example")
    provider = AsyncMock()
    provider.execute_in_sandbox.return_value = {"exit_code": 0, "stdout": "ok"}
    provider.manifests.return_value = {}
    deps = DependencyManager(files, provider)
    assert set(await deps.detect_dependencies()) == {"pip", "go", "npm"}
    with pytest.raises(ToolError):
        await deps.install_dependency("pip", "--target=outside")
    assert (await deps.install_dependency("npm", "vite"))["exit_code"] == 0
    provider.execute_in_sandbox.return_value = {"exit_code": 1, "stdout": "bad"}
    assert (await deps.install_dependency("pip", "bad"))["exit_code"] == 1
    code = CodeExecutor(files, provider)
    for suffix, exe in [
        ("py", "python"),
        ("go", "go"),
        ("js", "node"),
        ("ts", "tsx"),
        ("c", "cc"),
        ("cpp", "c++"),
    ]:
        path = "test." + suffix
        (tmp_path / path).touch()
        assert (await code.execute_file(path))["exit_code"] == 1
        assert provider.execute_in_sandbox.call_args.args[0][0] == exe
    (tmp_path / "index.html").write_text("test")
    servers = ServerManager(files, provider, "local")
    server = await servers.start_server()
    try:
        assert server["status"] == "RUNNING"
        with pytest.raises(ToolError):
            await servers.start_server(server["port"])
        assert (await servers.get_server_logs(server["server_id"]))["logs"]
    finally:
        await servers.close()
    assert not (await servers.check_server_health(server["server_id"]))["healthy"]


async def test_podman_outside_path(tmp_path, monkeypatch):
    from ai.terminal import TerminalManager

    exe = tmp_path / "RedHat" / "Podman" / "podman.exe"
    exe.parent.mkdir(parents=True)
    exe.touch()
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr("ai.terminal.sys.platform", "win32")
    assert TerminalManager.podman_executable() == str(exe)


async def test_podman_policy(tmp_path, monkeypatch):
    from ai.files import FileManager
    from ai.sandbox import Podman
    from ai.terminal import TerminalManager

    (tmp_path / ".env").write_text("SECRET")
    (tmp_path / "main.py").write_text("print(1)")
    provider = Podman(TerminalManager(FileManager(tmp_path)), "trusted")
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setattr("ai.terminal.shutil.which", lambda _: None)
    with pytest.raises(ToolError, match="Podman unavailable"):
        await provider.execute_in_sandbox(["python", "main.py"])
    provider.cli = AsyncMock(
        side_effect=lambda *args, **kw: {
            "exit_code": 0,
            "stdout": "true" if args[0] == "info" else "a" * 64,
        }
    )
    result = await provider.execute_in_sandbox(["python", "main.py"])
    key = result["sandbox_id"]
    command = provider.cli.call_args_list[1].args
    assert {
        "--network=none",
        "--memory=512m",
        "--pids-limit=128",
        "--cpus=1",
        "--cap-drop=all",
    } <= set(command)
    from pathlib import Path

    assert [
        p.name for p in (Path(provider.folders[key].name) / "source").iterdir()
    ] == ["main.py"]
    with pytest.raises(ToolError):
        await provider.stop_sandbox("foreign")
    await provider.stop_sandbox(key)
    await provider.close()
    assert provider.records[key]["status"] == "REMOVED"


async def test_external(tmp_path):
    import httpx

    from ai.files import FileManager
    from ai.integrations import APIManager, MCPManager

    http = APIManager(
        {"fixture": ("https://example.invalid", {"Authorization": "Bearer synthetic"})},
        httpx.MockTransport(lambda r: httpx.Response(200, json={"ok": True})),
    )
    assert (await http.http_request("fixture"))["data"]["ok"]
    with pytest.raises(ToolError):
        await http.http_request("unknown")
    reg = ToolRegistry()
    manager = MCPManager(reg)
    session = AsyncMock()
    session.call_tool.return_value = SimpleNamespace(
        isError=False, content=[SimpleNamespace(type="text", text="hello")]
    )
    manager.sessions["fixture"] = (session, AsyncMock())
    key = manager.register(
        "fixture", SimpleNamespace(name="hello", inputSchema={"type": "object"})
    )
    e = executor(reg, FileManager(tmp_path), {"mcp", "network"})
    assert (await e.execute(request(key))).status == "FAILED"
    session.call_tool.assert_not_called()
    reg.enable_tool(key)
    assert (await e.execute(request(key))).result["content"] == ["hello"]
    await manager.disconnect("fixture")


@pytest.mark.parametrize("verb", ["Read", "Explain"])
async def test_cli_real_read(tmp_path, capsys, verb):
    from contextlib import nullcontext
    from unittest.mock import patch

    import main
    from ai.orchestrator import Orchestrator

    demo = Orchestrator()
    folder = tmp_path if verb == "Read" else tmp_path / "src"
    folder.mkdir(exist_ok=True)
    (folder / "hello.py").write_text("print('tool fixture')")
    with (
        patch.dict(
            "os.environ",
            {
                "HARNESS_WORKSPACE": str(tmp_path),
                "MODEL_API_KEY": "synthetic",
                "COLUMNS": "140",
            },
            clear=True,
        ),
        patch("shared.config.load_dotenv"),
        patch("main.setup_logging", return_value=main.logging.getLogger("test")),
        patch("cli.terminal.Orchestrator", return_value=demo),
        patch("cli.terminal.patch_stdout", nullcontext),
        patch("cli.terminal.PromptSession") as session,
        patch.object(main.ModelGateway, "initialize_model"),
        patch.object(main.ModelGateway, "invoke_structured") as invoke,
        patch.object(
            main.ModelGateway,
            "invoke_model",
            return_value=SimpleNamespace(content="Explains the tool fixture"),
        ) as model,
    ):
        session.return_value.prompt_async = AsyncMock(
            side_effect=[
                f"/run {verb} hello.py",
                "yes",
                "/executions",
                "/tool-history",
                "/exit",
            ]
        )
        await main.async_main()
    out = capsys.readouterr().out
    state = demo.get_execution()
    assert state.status == "COMPLETED" and not state.simulated, (
        state.errors,
        out[-600:],
    )
    invoke.assert_not_awaited()
    assert "INSTALL" not in out and "file_read" in out
    assert "tool fixture" in out and "APPROVED" in out
    if verb == "Explain":
        assert "tool fixture" in model.await_args.args[0]
        assert "src" in out and "llm_analysis" in out
    key = state.tasks[verb.lower()].tool_execution_id
    row = await demo.context.store.get("tool_executions", key)
    assert row["workflow_id"] == state.execution_id and row["status"] == "COMPLETED"
    assert (await demo.context.states.checkpoints(state.execution_id))[0].metadata[
        "demo"
    ] is False


async def test_artifacts_and_approval(tmp_path):
    from ai.environment import Environment

    env = Environment(tmp_path, ContextEngine(), AsyncMock(return_value=True))
    payload = "a" * 10000
    done = await env.execute(request("create_file", path="notes", content=payload))
    assert done.status == "COMPLETED"
    read = await env.execute(request("read_file", path="notes"))
    assert read.artifacts and "preview" in read.result
    assert payload not in str(env.executor.get_execution_logs(done.execution_id))
    env.executor.approve.return_value = False
    assert (await env.execute(request("delete_file", path="notes"))).status == "FAILED"
    assert (tmp_path / "notes").exists()
    assert (
        await env.execute(
            request("read_file", path="notes").model_copy(
                update={"sandbox_required": True}
            )
        )
    ).status == "FAILED"


# A fixture-only adapter: commands and file bytes are pinned here, outside the production registry.
@pytest.mark.parametrize(
    ("name", "source", "prefix", "exit_ok"),
    [
        ("sample.py", "print('fixture')", ["python"], True),
        ("sample.js", "console.log('fixture')", ["node"], True),
        (
            "sample.go",
            'package main\nfunc main(){println("fixture")}',
            ["go", "run"],
            True,
        ),
        ("broken.go", "package main\nfunc main(", ["go", "run"], False),
        ("broken.py", "raise ValueError('fixture')", ["python"], False),
    ],
)
async def test_local_fixtures(tmp_path, name, source, prefix, exit_ok, monkeypatch):
    import shutil

    from ai.development import CodeExecutor
    from ai.files import FileManager
    from ai.terminal import TerminalManager

    if not shutil.which(prefix[0]):
        pytest.skip("Fixture runtime unavailable")
    files = FileManager(tmp_path)
    terminal = TerminalManager(files)
    monkeypatch.setenv("GOCACHE", str(tmp_path / "go-cache"))
    (tmp_path / name).write_text(source)

    async def fixture(argv):
        assert (
            argv == prefix + ["./" + name] and (tmp_path / name).read_text() == source
        )
        return await terminal.run(argv, timeout=90)

    code = CodeExecutor(files, SimpleNamespace(execute_in_sandbox=fixture))
    result = await code.execute_file(name)
    assert (result["exit_code"] == 0) == exit_ok, result
    if exit_ok:
        assert "fixture" in result["stdout"] + result["stderr"]
    else:
        assert "syntax error" in result["stderr"] or "ValueError" in result["stderr"]


async def test_local_package(tmp_path):
    import sys
    import zipfile

    from ai.development import DependencyManager
    from ai.files import FileManager
    from ai.terminal import TerminalManager

    files = FileManager(tmp_path)
    terminal = TerminalManager(files)
    wheel = "harness_fixture-1.0-py3-none-any.whl"
    with zipfile.ZipFile(tmp_path / wheel, "w") as z:
        z.writestr("harness_fixture.py", "VERSION='1.0'\n")
        z.writestr(
            "harness_fixture-1.0.dist-info/WHEEL",
            "Wheel-Version: 1.0\nGenerator: fixture\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        z.writestr(
            "harness_fixture-1.0.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: harness-fixture\nVersion: 1.0\n",
        )
        z.writestr("harness_fixture-1.0.dist-info/RECORD", "")

    async def fixture(argv):
        if argv[-2:] == ["list", "--format=json"]:
            return {
                "exit_code": 0,
                "stdout": str((tmp_path / "packages/harness_fixture.py").exists()),
            }
        assert argv == ["python", "-m", "pip", "install", "harness-fixture"]
        return await terminal.run(
            [
                sys.executable,
                "-I",
                "-m",
                "pip",
                "--isolated",
                "install",
                "--no-index",
                "--no-deps",
                "--target",
                "packages",
                wheel,
            ]
        )

    manager = DependencyManager(
        files,
        SimpleNamespace(
            execute_in_sandbox=fixture, manifests=AsyncMock(return_value={})
        ),
    )
    result = await manager.install_dependency("pip", "harness-fixture")
    assert (
        result["exit_code"] == 0
        and result["before"] == "False"
        and result["after"] == "True"
    ), result


async def test_approval_binding_and_revocation(tmp_path):
    from ai.environment import Environment

    env = Environment(tmp_path, ContextEngine())

    async def changed(r):
        r.arguments["path"] = "different"
        return True

    env.executor.approve = changed
    result = await env.execute(request("create_file", path="first", content="ok"))
    assert result.approval == "REJECTED"

    async def revoked(r):
        env.registry.disable_tool(r.tool_name)
        return True

    env.executor.approve = revoked
    assert (
        await env.execute(request("create_file", path="second", content="ok"))
    ).status == "FAILED"
    assert not list(tmp_path.iterdir())


async def test_timeouts_and_cancellation(tmp_path):
    from ai.files import FileManager

    start = asyncio.Event()

    async def wait():
        start.set()
        await asyncio.Event().wait()

    reg = ToolRegistry()
    reg.bind(wait, "file_read", approval=False)
    engine = executor(reg, FileManager(tmp_path), {"file_read"})
    result = await engine.execute(request("wait").model_copy(update={"timeout": 0.03}))
    assert result.status == "TIMED_OUT"
    start.clear()
    req = request("wait")
    future = asyncio.create_task(engine.execute(req))
    await asyncio.wait_for(start.wait(), 3)
    assert engine.cancel(req.execution_id)
    assert (await future).status == "CANCELLED"
    assert (await engine.context.store.get("tool_executions", req.execution_id))[
        "status"
    ] == "CANCELLED"


async def test_denied_host_commands(tmp_path):
    from ai.environment import Environment

    env = Environment(tmp_path, ContextEngine())
    for args in [
        ["sudo"],
        ["rm", "-r", "foo"],
        ["npm", "install"],
        ["python", "-c", "print(1)"],
        ["cmd", "/c", "dir"],
    ]:
        assert (
            await env.execute(request("execute_command", command=args))
        ).status == "FAILED"
    assert not env.terminal.list_processes()


async def test_link_rejection(tmp_path):
    import os

    from ai.files import FileManager

    first = tmp_path / "original"
    first.write_text("sensitive")
    os.link(first, tmp_path / "alias")
    with pytest.raises(ToolError):
        await FileManager(tmp_path).read_file("alias")


async def test_compound_permissions(tmp_path):
    from ai.environment import Environment

    approve = AsyncMock(return_value=True)
    e = Environment(
        tmp_path,
        ContextEngine(),
        approve,
        permissions={"network", "file_write", "code"},
    )
    for name, args in (
        ("copy_file", dict(path="a", destination="b")),
        ("explain_file", dict(path="a")),
        ("execute_file", dict(path="a.py")),
    ):
        assert (await e.execute(request(name, **args))).error == "Permission denied"
    approve.assert_not_called()


async def test_database_tools(tmp_path):
    import os
    import sys

    from ai.environment import Environment
    from ai.storage import Store

    if not os.getenv("HARNESS_TEST_DSN"):
        pytest.skip("Dedicated PostgreSQL fixture not configured")

    async def run():
        store = await Store.connect(os.environ["HARNESS_TEST_DSN"])
        env = Environment(tmp_path, ContextEngine(store), AsyncMock(return_value=True))
        try:
            result = await env.execute(
                request("create_file", path="db.txt", content="fixture" * 2000)
            )
            assert result.status == "COMPLETED"
            assert (await store.get("tool_approvals", result.execution_id))[
                "decision"
            ] == "APPROVED"
            read = await env.execute(request("read_file", path="db.txt"))
            assert (await store.get("execution_artifacts", read.artifacts[0]))[
                "execution_id"
            ] == read.execution_id
            assert (await store.get("tool_executions", read.execution_id))[
                "status"
            ] == "COMPLETED"
        finally:
            await env.close()
            await store.close()

    if sys.platform == "win32":

        def windows():
            with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
                runner.run(run())

        await asyncio.to_thread(windows)
    else:
        await run()


@pytest.mark.asyncio
async def test_stop_server_requires_current_server_id(tmp_path):
    from ai.environment import Environment

    (tmp_path / "index.html").write_text("ready")
    env = Environment(tmp_path, ContextEngine(), AsyncMock(return_value=True))
    try:
        started = await env.execute(request("start_server"))
        server = started.result
        wrong = await env.execute(
            request("stop_server", server_id=started.execution_id)
        )
        assert wrong.status == "FAILED"
        assert "/servers" in wrong.error
        assert wrong.recovery["recommendation"].find("/servers") >= 0
        key = server["server_id"]
        assert (await env.servers.check_server_health(key))["healthy"]
        stopped = await env.execute(request("stop_server", server_id=key))
        assert stopped.status == "COMPLETED"
        assert stopped.verification["checks"]["stopped"] == "PASSED"
        with pytest.raises(ConnectionRefusedError):
            await asyncio.open_connection("127.0.0.1", server["port"])
    finally:
        await env.close()


async def test_workspace_file_selection(tmp_path):
    from ai.files import FileManager
    from cli.terminal import HarnessTerminal
    from ai.models import Operation
    from unittest.mock import Mock

    files = FileManager(tmp_path)
    for folder in ("a", "b", ".hidden"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "hello.py").write_text(folder)
    assert files.find_file("hello.py") == ["a/hello.py", "b/hello.py"]
    assert files.find_file("b/hello.py") == ["b/hello.py"]
    for name in ("missing/hello.py", "../hello.py", ".hidden/hello.py", "missing.py"):
        with pytest.raises(ToolError):
            files.find_file(name)
    cli = HarnessTerminal.__new__(HarnessTerminal)
    cli.tools = SimpleNamespace(files=files)
    cli._display = Mock()
    cli._prompt_session = SimpleNamespace(prompt_async=AsyncMock(side_effect=["", "2"]))
    op = Operation(
        operation_id="op_001",
        action="EXPLAIN",
        target="hello.py",
        description="Explain hello.py",
        required_capabilities=["file_reading", "code_analysis"],
    )
    analysis = SimpleNamespace(
        operations=[op], entities=SimpleNamespace(files=["hello.py"])
    )
    with pytest.raises(ToolError, match="cancelled"):
        await cli._resolve_files(analysis)
    await cli._resolve_files(analysis)
    assert op.target == "b/hello.py"
    assert op.required_capabilities == ["file_read", "llm_analysis"]
    (tmp_path / "hello.py").write_text("root")
    assert files.find_file("hello.py") == ["hello.py"]
