"""Stage 3 contracts. The database case uses a dedicated test login only."""

import asyncio
import os
import sys
from contextlib import nullcontext
from datetime import timedelta
from unittest.mock import AsyncMock, patch

import pytest

import main
from ai.agents import now
from ai.context import ContextEngine
from ai.orchestrator import Orchestrator
from ai.planner import ExecutionPlan, PlannedTask, uid
from ai.storage import Conflict, Embeddings, Store
from cli.session import SessionManager

pytestmark = pytest.mark.asyncio


def plan():
    return ExecutionPlan(
        request_id=uid(),
        session_id=uid(),
        plan_description="Review",
        estimated_complexity="SIMPLE",
        tasks=[
            PlannedTask(
                task_id=k,
                description="Review database",
                required_capabilities=["file_read"],
                dependencies=d,
            )
            for k, d in [("read", []), ("review", ["read"])]
        ],
    )


async def test_conversation_lifecycle():
    engine = ContextEngine()
    session = SessionManager()
    for role in ("system", "user", "assistant", "agent", "tool"):
        msg = session.add_message("request", role, role + " content")
        await engine.add_message(
            msg, {"input_tokens": 7} if role == "assistant" else {}, task_id="read"
        )
    other = ContextEngine(engine.store)
    history = await other.get_conversation_history(session.session_id)
    assert [m.role for m in history] == ["SYSTEM", "USER", "ASSISTANT", "AGENT", "TOOL"]
    assert history[2].actual_token_usage == {"input_tokens": 7}
    assert history[1].actual_token_usage == {} and history[1].token_estimate > 0
    assert history[0].metadata == {"task_id": "read"}
    assert (
        len(await other.get_conversation_history(session.session_id, "assistant")) == 1
    )
    await other.archive_conversation(session.session_id)
    with pytest.raises(ValueError):
        await engine.add_message(msg)
    with pytest.raises(PermissionError):
        await other.delete_conversation(session.session_id)
    await other.delete_conversation(session.session_id, confirm=True)
    assert not await engine.get_conversation_history(session.session_id)


async def test_memory_scopes_and_expiry():
    store = Store()
    engine = ContextEngine(store)
    opts = dict(session_id="s", source_request_id="r")
    m = await engine.create_memory("draft", execution_id="e", **opts)
    assert not await engine.list_memories("s", "wrong")
    assert not await engine.list_memories("other", "e")
    assert (
        await engine.retrieve_memory(m.memory_id, session_id="s", execution_id="e")
    ).last_accessed_at
    await engine.update_memory(m.memory_id, expiration_at=now() - timedelta(seconds=1))
    assert not await engine.list_memories("s", "e")
    with pytest.raises(PermissionError):
        await engine.create_memory("permanent", memory_type="long", **opts)
    m = await engine.save_memory(
        "Use pytest", tags=["testing"], memory_type="long", approved=True, **opts
    )
    await engine.update_importance(m.memory_id, 0.99)
    assert (
        len(
            await ContextEngine(store).list_memories(
                "other", importance=0.9, tags=["testing"]
            )
        )
        == 1
    )
    for user, project in [("other", "default"), ("local", "other")]:
        other = ContextEngine(Store(user, project, data=store.data))
        with pytest.raises(KeyError):
            await other.retrieve_memory(m.memory_id)
        assert not await other.search_memory("pytest")
    await engine.archive_memory(m.memory_id)
    assert not await engine.list_memories()
    await engine.delete_memory(m.memory_id, confirm=True)


@pytest.mark.parametrize(
    "text",
    ["api_key=1234567", "Bearer xyz", "postgresql://user:pw@host", "password: example"],
)
async def test_secret_filter(text):
    e = ContextEngine()
    with pytest.raises(ValueError):
        await e.save_memory(text, session_id="s", source_request_id="r")
    msg = await e.add_message(SessionManager().add_message("r", "user", text))
    assert text not in msg.content


async def semantic(store, dims):
    provider = AsyncMock()
    provider.aembed_query.return_value = [1.0] + [0.0] * (dims - 1)
    e = ContextEngine(store, Embeddings(provider, "fixture", "1", dims))
    m = await e.save_memory(
        "automobile",
        session_id="s",
        source_request_id="r",
        memory_type="long",
        approved=True,
    )
    assert m.memory_id in [x.memory_id for x in await e.search_memory("car")]
    e.embeddings = Embeddings(provider, "fixture", "2", dims)
    assert not await e.search_memory("car")
    await e.delete_memory(m.memory_id, confirm=True)


async def test_semantic_isolation():
    await semantic(Store(), 2)


async def test_task_selection_compression_and_access():
    e = ContextEngine(budget=600)
    session = SessionManager()
    for text in ["pizza", "Never modify config.ini"] + [
        f"database note {i}. " + "details " * 300 for i in range(10)
    ]:
        await e.add_message(session.add_message("old", "user", text))
    p = await e.build_context(
        session_id=session.session_id,
        request_id="r",
        execution_id="e",
        agent_id="a",
        task=plan().tasks[1],
        constraints=["Keep backups"],
        results={"read": "ok", "other": "private"},
    )
    assert p.previous_results == {"read": "ok"} and p.compressed
    assert p.context_token_estimate <= 600 and p.tokens() == p.context_token_estimate
    assert (
        "Never modify config.ini" in p.constraints and "Keep backups" in p.constraints
    )
    assert "pizza" not in p.model_dump_json()
    assert session.get_messages()[1].message_id in p.available_references
    with pytest.raises(PermissionError):
        e.retrieve_context(p.context_id, "other")
    e.budget = 10
    with pytest.raises(ValueError):
        e.compress_context(p)


async def test_state_versions():
    e = ContextEngine()
    await e.update_execution_state("e", "workflow", "e", "INITIALIZED", "start")
    with pytest.raises(ValueError):
        await e.update_execution_state("e", "workflow", "e", "COMPLETED", "skip")
    with pytest.raises(Conflict):
        await e.update_execution_state(
            "e", "workflow", "e", "PLANNING", "stale", expected=0
        )
    await e.update_execution_state("e", "workflow", "e", "PLANNING", "plan", expected=1)
    assert (await e.get_execution_state("e"))[0]["version"] == 2
    assert len(await e.states.history("e")) == 2


async def test_agent_receives_context():
    tasks = []

    async def runner(task):
        tasks.append(task)
        return "database findings"

    demo = Orchestrator(runner=runner)
    state = (await demo.execute_plan(plan())).execution
    assert state.status == "COMPLETED"
    assert tasks[1].context.previous_results == {"read": "database findings"}
    assert tasks[1].context.agent_id == state.tasks["review"].agent_id
    assert (
        len(await demo.context.list_memories(state.session_id, state.execution_id)) == 2
    )
    assert not await demo.context.states.inspect(state.execution_id)


async def pause(store):
    demo = Orchestrator(context=ContextEngine(store), pause_after_wave=True)
    state = (await demo.execute_plan(plan())).execution
    assert state.status == "RUNNING" and state.tasks["read"].status == "COMPLETED"
    records = await demo.context.states.checkpoints(state.execution_id)
    assert records[0].metadata["next"] == ["monitor"]
    return state.execution_id


async def recover(store, key):
    demo = Orchestrator(context=ContextEngine(store))
    state = (await demo.resume_execution(key)).execution
    assert state.status == "COMPLETED", state.errors
    assert [a.task_id for a in state.assignments] == ["read", "review"]
    assert len(demo.list_processes()) == 2
    with pytest.raises(ValueError):
        await demo.resume_execution(key)


async def test_recovery():
    store = Store()
    await recover(store, await pause(store))


async def test_corrupt_metadata_blocks_replay():
    store = Store()
    key = await pause(store)
    cp = (await ContextEngine(store).states.checkpoints(key))[0]
    store.data[store.scope, "workflow_checkpoints", cp.checkpoint_id]["thread_id"] = (
        "wrong"
    )
    with pytest.raises(ValueError):
        await Orchestrator(context=ContextEngine(store)).resume_execution(key)


async def test_cli_commands(tmp_path, capsys):
    prompts = [
        "/memory save Keep backups",
        "/memory",
        "/context",
        "/state",
        "/conversations",
        "/checkpoints",
        "/resume",
        "/exit",
    ]
    with (
        patch.dict("os.environ", {"LOG_DIR": str(tmp_path)}, clear=True),
        patch("shared.config.load_dotenv"),
        patch("cli.terminal.patch_stdout", nullcontext),
        patch("cli.terminal.PromptSession") as session,
    ):
        session.return_value.prompt_async = AsyncMock(side_effect=prompts)
        await main.async_main()
    output = capsys.readouterr().out
    for text in (
        "Keep backups",
        "No workflow",
        "Conversations",
        "Workflow checkpoints",
        "Review demos",
        "Goodbye",
    ):
        assert text in output


@pytest.mark.skipif(
    not os.getenv("HARNESS_TEST_DSN"),
    reason="Dedicated PostgreSQL fixture not configured",
)
async def test_database_restart():
    async def check():
        dsn = os.environ["HARNESS_TEST_DSN"]
        store = await Store.connect(dsn)
        try:
            await semantic(store, 1536)
            session = SessionManager()
            for role in ("user", "assistant"):
                await ContextEngine(store).add_message(
                    session.add_message("r", role, role)
                )
            long = await ContextEngine(store).save_memory(
                "local convention",
                memory_type="long",
                approved=True,
                session_id=session.session_id,
                source_request_id="r",
            )
            key = await pause(store)
        finally:
            await store.close()
        store = await Store.connect(dsn)
        try:
            engine = ContextEngine(store)
            assert [
                m.role
                for m in await engine.get_conversation_history(session.session_id)
            ] == ["USER", "ASSISTANT"]
            assert (
                await engine.retrieve_memory(long.memory_id)
            ).content == "local convention"
            await engine.delete_conversation(session.session_id, confirm=True)
            await engine.delete_memory(long.memory_id, confirm=True)
            await recover(store, key)
        finally:
            await store.close()

    if sys.platform == "win32":

        def windows():
            with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
                runner.run(check())

        await asyncio.to_thread(windows)
    else:
        await check()
