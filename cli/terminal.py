"""Interactive CLI input and main chat loop."""

from __future__ import annotations

import asyncio
import json
import logging
import os

from prompt_toolkit import PromptSession
from prompt_toolkit.patch_stdout import patch_stdout
from rich.text import Text

from ai.analyzer import RequestAnalyzer
from ai.context import ContextEngine
from ai.environment import Environment, select_operations
from ai.gateway import ModelGateway
from ai.memory import clean
from ai.orchestrator import Orchestrator
from ai.planner import uid
from ai.storage import Embeddings, Store
from ai.tools import ToolError, ToolExecutionRequest
from cli.commands import CommandHandler
from cli.display import HarnessDisplay
from cli.session import SessionManager
from shared.config import HarnessConfig
from shared.ids import generate_request_id
from shared.logging import log_event
from shared.token_utils import estimate_tokens


class HarnessTerminal:
    """Interactive terminal interface for Harness."""

    def __init__(
        self,
        config: HarnessConfig,
        session: SessionManager,
        gateway: ModelGateway,
        analyzer: RequestAnalyzer,
        display: HarnessDisplay,
        connected: bool,
        logger: logging.Logger | None = None,
    ) -> None:
        self._config = config
        self._session = session
        self._gateway = gateway
        self._analyzer = analyzer
        self._display = display
        self._connected = connected
        self._logger = logger or logging.getLogger("harness")
        self._demo = Orchestrator(self._logger)
        self._demo.initialize()
        self._commands = CommandHandler(
            config=config,
            session=session,
            gateway=gateway,
            display=display,
            connected=connected,
        )
        self._prompt_session: PromptSession[str] = PromptSession()

    async def _read_multiline(self) -> str | None:
        """Read multiline input until '/end' on its own line."""
        self._display.render_info(
            "Multiline mode active. Enter your prompt and type '/end' on a new line to submit (or '/cancel' to abort)."
        )
        lines: list[str] = []
        while True:
            try:
                with patch_stdout():
                    line = await self._prompt_session.prompt_async("... ")
            except (EOFError, KeyboardInterrupt):
                self._display.render_info("Multiline input cancelled.")
                return None

            if line.strip().lower() == "/end":
                return "\n".join(lines)
            if line.strip().lower() == "/cancel":
                self._display.render_info("Multiline input cancelled.")
                return None
            lines.append(line)

    async def run(self, status_note: str | None = None) -> None:
        dsn = os.getenv("HARNESS_DB_DSN")
        try:
            embeddings = Embeddings.configured()
            store = await Store.connect(dsn) if dsn else self._demo.context.store
        except Exception:
            self._display.render_error(
                "Context setup failed. Check the restricted database login and embedding configuration."
            )
            return
        self._demo.context = ContextEngine(
            store,
            embeddings,
            budget=min(4096, self._config.model_context_window),
            gateway=self._gateway,
        )
        self.tools = Environment(
            os.getenv("HARNESS_WORKSPACE") or ".",
            self._demo.context,
            self._approve_tool,
            self._gateway,
        )
        self.tools.notify = self._tool_progress
        try:
            await self._loop(status_note)
        finally:
            try:
                await self._demo.shutdown()
            finally:
                try:
                    await self.tools.close()
                finally:
                    await store.close()

    async def _resolve_files(self, analysis):
        capabilities = {
            "READ": ["file_read"],
            "UNDERSTAND": ["file_read"],
            "EXPLAIN": ["file_read", "llm_analysis"],
            "REVIEW": ["file_read", "code_review"],
        }
        for op in analysis.operations:
            if op.action not in capabilities:
                continue
            files = self.tools.files
            self._display.console.print(Text(f"Workspace  {files.root}", style="dim"))
            matches = await asyncio.to_thread(files.find_file, op.target)
            selected = matches[0]
            if len(matches) > 1:
                for index, path in enumerate(matches, 1):
                    self._display.console.print(Text(f"  {index}. {path}"))
                try:
                    answer = await self._prompt_session.prompt_async(
                        "Choose a file number [Enter to cancel]  "
                    )
                except (KeyboardInterrupt, EOFError):
                    answer = ""
                if answer not in {str(i) for i in range(1, len(matches) + 1)}:
                    raise ToolError("No file selected. Request cancelled.")
                selected = matches[int(answer) - 1]
            if selected != op.target:
                op.description = (
                    f"{op.action.value.capitalize()} {selected} from the workspace."
                )
                analysis.entities.files = [
                    selected if name == op.target else name
                    for name in analysis.entities.files
                ]
                if len(analysis.operations) == 1:
                    analysis.recommended_next_action = op.description
            op.target = selected
            op.required_capabilities = capabilities[op.action]
            self._display.console.print(
                Text(f"File       {selected}", style="bold cyan")
            )

    async def _approve_tool(self, request):
        policy = self.tools.executor.history[request.execution_id].security
        details = json.dumps(request.arguments, ensure_ascii=True, sort_keys=True)
        if clean(details) != details or len(details) > 24000:
            return False
        self._display.render_approval(request, policy, self.tools.files.root)
        try:
            with patch_stdout():
                answer = await self._prompt_session.prompt_async(
                    "Approve this exact operation? [y/N] "
                )
        except (EOFError, KeyboardInterrupt):
            return False
        return answer.strip().lower() in ("y", "yes")

    def _tool_progress(self, request, result):
        if result is None:
            self._display.console.print(
                Text(f"\n  Selected  {request.tool_name}", style="bold cyan")
            )
            self._display.console.print(
                Text(f"  Execution  {request.execution_id}\n", style="dim")
            )
            return
        self._display.render_tool_result(result)

    async def _tool_command(self, line):
        parts = line.split(maxsplit=2)
        cmd = parts[0].lower()
        e = self.tools.executor
        if cmd in ("/verify", "/review") and len(parts) > 1:
            name = "verify_code" if cmd == "/verify" else "review_code"
            return await self._tool_command(
                "/tool " + name + " " + json.dumps({"path": line.split(maxsplit=1)[1]})
            )
        if cmd in ("/test", "/test-all"):
            runner = parts[1] if len(parts) > 1 else "pytest"
            args = {"runner": runner}
            if len(parts) > 2:
                if cmd == "/test-all":
                    raise ValueError("Unexpected selector")
                args["path"] = parts[2]
            return await self._tool_command("/tool verify_tests " + json.dumps(args))
        if cmd == "/recovery" and len(parts) == 3:
            return await e.recovery.retry(self.tools, parts[1], parts[2])
        history = {
            "/verify": "verification_runs",
            "/security": "security_decisions",
            "/approvals": "tool_approvals",
            "/review": "code_reviews",
            "/regressions": "verification_runs",
            "/recovery": "recovery_attempts",
        }
        if cmd in history or cmd == "/pending-approvals":
            if cmd == "/pending-approvals":
                rows = [
                    a.model_dump(mode="json")
                    for a in e.approvals.list_pending_approvals()
                ]
            else:
                rows = await e.context.store.rows(history[cmd])
                if cmd == "/regressions":
                    rows = [
                        dict(
                            execution_id=row["execution_id"],
                            **row["details"]["regression"],
                        )
                        for row in rows
                        if "regression" in row["details"]
                    ]
            title = cmd[1:].replace("-", " ").title()
            output = Text(f"\n{title}\n", style="bold cyan")
            if not rows:
                output.append("\n  No records yet.", style="dim")
            for row in rows[-10:]:
                output.append("\n  " + row.get("execution_id", "") + "\n", style="bold")
                for key, value in row.items():
                    if key == "execution_id":
                        continue
                    label = key.replace("_", " ").capitalize()
                    output.append(f"    {label}  ", style="dim")
                    output.append(
                        (
                            value
                            if isinstance(value, str) and value.isprintable()
                            else json.dumps(value, ensure_ascii=True)
                        )
                        + "\n",
                        style="default",
                    )
                if len(output) > 12000:
                    output = output[:12000]
                    output.append("\n[preview truncated]")
                    break
            self._display.console.print(output)
            return
        if cmd == "/tools":
            self._display.render_tools(
                self.tools.registry.list_tools(), parts[1] if len(parts) > 1 else None
            )
            return
        if cmd == "/tool":
            if len(parts) < 2:
                raise ValueError("Missing tool")
            args = json.loads(parts[2]) if len(parts) > 2 else {}
            await self.tools.execute(
                ToolExecutionRequest(
                    request_id=generate_request_id(),
                    workflow_id=uid(),
                    task_id=uid(),
                    agent_id="operator",
                    tool_name=parts[1],
                    arguments=args,
                )
            )
            return
        if cmd == "/dependencies":
            return await self._tool_command("/tool list_dependencies")
        if cmd == "/servers":
            return await self._tool_command("/tool list_servers")
        if cmd == "/tool-history":
            records = await e.context.store.rows("tool_executions")
            data = [
                {
                    k: r.get(k)
                    for k in (
                        "tool_name",
                        "status",
                        "duration",
                        "execution_id",
                        "error",
                    )
                }
                for r in records[-10:]
            ]
        elif cmd == "/executions":
            data = e.get_execution_metrics()
        elif cmd == "/processes":
            data = [
                {k: r.get(k) for k in ("process_id", "pid", "status", "exit_code")}
                for r in self.tools.terminal.list_processes()
            ]
        else:
            data = self.tools.sandbox.records
        self._display.console.print(Text(json.dumps(data, indent=2)))

    async def _context_command(self, parts):
        engine = self._demo.context
        sid = self._session.session_id
        key = self._demo.current_id
        command = parts[0].lower()

        def show(line):
            self._display.console.print(Text(line))

        if command == "/memory":
            if len(parts) > 2 and parts[1] == "save":
                await engine.save_memory(
                    " ".join(parts[2:]),
                    session_id=sid,
                    source_request_id=generate_request_id(),
                    memory_type="long",
                    approved=True,
                )
                show("Saved approved project memory.")
            memories = await engine.list_memories(sid, key)
            show(f"Visible memories: {len(memories)}")
            for m in memories[-10:]:
                show(
                    f"{m.memory_type} | {m.memory_id} | {clean(m.summary or m.content)[:80]}"
                )
        elif command == "/conversations":
            conversations = await engine.conversations()
            show(f"Conversations: {len(conversations)}")
            for c in conversations[-10:]:
                show(f"{c.session_id} | {c.status} | {c.created_at:%Y-%m-%d}")
            for msg in (
                await engine.get_conversation_history(
                    parts[1] if len(parts) > 1 else sid
                )
            )[-8:]:
                show(f"{msg.role} | {clean(msg.content)[:100]}")
        elif command == "/context":
            self._display.render_context_usage(self._config, self._session)
            for package in [
                p for p in engine.packages.values() if p.execution_id == key
            ][-5:]:
                show(
                    f"{package.task_id} | ~{package.context_token_estimate} tokens | {len(package.relevant_history)} history, {len(package.relevant_memories)} memories, {len(package.available_references)} references | compressed={package.compressed}"
                )
        elif command == "/state":
            if not key:
                show("No workflow in this session.")
                return
            for row in await engine.get_execution_state(key):
                if row["entity_type"] == "request":
                    show(f"Request {row['entity_id']} | {row['status']}")
            for view in ("/execution", "/tasks", "/agents"):
                self._display.render_demo(self._demo, view)
        elif command == "/resume" and len(parts) == 2:
            result = await engine.resume_execution(self._demo, parts[1])
            show(f"Resumed demo {parts[1]} | {result.execution.status}")
        else:
            records = await engine.states.checkpoints()
            show(
                "Workflow checkpoints"
                if command == "/checkpoints"
                else "Review demos with /resume <execution-id>"
            )
            seen = set()
            for cp in records[:10] if command == "/checkpoints" else records:
                if command == "/resume":
                    if cp.execution_id in seen:
                        continue
                    seen.add(cp.execution_id)
                    try:
                        saved = await engine.states.recover(cp.execution_id)
                    except (KeyError, ValueError):
                        continue
                    if any(
                        t["requires_approval"]
                        for t in saved["snapshot"]["plan"]["tasks"]
                    ):
                        continue
                show(
                    f"{cp.execution_id} | {cp.checkpoint_status} | step {cp.state_version} | {len(cp.metadata['completed'])} complete | {cp.checkpoint_id}"
                )
                if len(seen) >= 10:
                    break

    async def _loop(self, status_note):
        """Run the interactive CLI loop."""
        self._display.render_header(
            self._config,
            self._session,
            connected=self._connected,
            status_note=status_note,
        )

        latest = {}
        for cp in await self._demo.context.states.checkpoints():
            latest.setdefault(cp.execution_id, cp)
        if any(cp.metadata["next"] == ["monitor"] for cp in latest.values()):
            self._display.render_info(
                "Incomplete workflows found. Use /resume to inspect eligible simulations."
            )
        while True:
            try:
                with patch_stdout():
                    user_input = await self._prompt_session.prompt_async("\nharness>  ")
            except KeyboardInterrupt:
                self._display.render_info("\nUse /exit to quit.")
                continue
            except EOFError:
                self._display.render_info("\nExiting Harness.")
                break

            if not user_input.strip():
                continue

            parts = user_input.strip().split()
            command = parts[0].lower()
            if command in {
                "/verify",
                "/test",
                "/test-all",
                "/review",
                "/security",
                "/approvals",
                "/pending-approvals",
                "/regressions",
                "/recovery",
                "/tool",
                "/tools",
                "/servers",
                "/sandboxes",
                "/dependencies",
                "/tool-history",
                "/executions",
                "/processes",
            }:
                try:
                    await self._tool_command(user_input.strip())
                except (ValueError, TypeError, ToolError):
                    self._display.render_error(
                        "Invalid tool request. Use /tools <name> to inspect arguments."
                    )
                if command != "/processes":
                    continue
            real = command == "/run"
            if real:
                user_input = user_input.strip()[4:].strip()
                if (
                    not user_input
                    or user_input.startswith("/")
                    or clean(user_input) != user_input
                ):
                    self._display.render_error(
                        "Provide a non-sensitive request after /run."
                    )
                    continue
            if command in {
                "/state",
                "/memory",
                "/context",
                "/resume",
                "/checkpoints",
                "/conversations",
            }:
                try:
                    await self._context_command(parts)
                except (ValueError, KeyError, PermissionError):
                    self._display.render_error(
                        "Request refused. Check the scope, input and checkpoint eligibility."
                    )
                continue
            if command in {
                "/agents",
                "/tasks",
                "/processes",
                "/execution",
                "/errors",
                "/plan",
                "/cancel",
            }:
                if command == "/cancel":
                    key = parts[1] if len(parts) == 2 else self._demo.current_id
                    accepted = len(parts) <= 2 and self._demo.cancel_execution(key)
                    self._display.render_info(
                        "Cancellation requested."
                        if accepted
                        else "No matching active execution."
                    )
                else:
                    self._display.render_demo(self._demo, command)
                continue
            if command == "/reset":
                await self._demo.shutdown()
                self._demo.current_id = None
            cmd_result = self._commands.handle(user_input)
            if cmd_result.handled:
                if cmd_result.should_exit:
                    break
                if cmd_result.enter_multiline:
                    multiline_text = await self._read_multiline()
                    if multiline_text is None or not multiline_text.strip():
                        continue
                    user_input = multiline_text
                else:
                    continue

            if self._demo.active and not self._demo.active.done():
                self._display.render_error("Demo in progress. Wait or use /cancel.")
                continue
            if len(user_input) > self._config.max_prompt_chars:
                self._display.render_error(
                    f"Input ({len(user_input):,} chars) exceeds maximum allowed limit "
                    f"({self._config.max_prompt_chars:,} chars)."
                )
                continue

            if not self._connected:
                self._display.render_error(
                    "Model provider is not configured. Set MODEL_API_KEY in .env and restart, "
                    "or run /model to inspect configuration."
                )
                continue

            request_id = generate_request_id()
            est_tokens = estimate_tokens(user_input, self._config.model_name)
            message = self._session.add_message(
                request_id=request_id, role="user", content=user_input
            )

            await self._demo.context.add_message(message)
            self._display.render_info(
                f"Submitted [{request_id}] (~{est_tokens:,} est. input tokens). Analyzing..."
            )
            log_event(
                self._logger,
                logging.INFO,
                "CLI submitted prompt",
                session_id=self._session.session_id,
                request_id=request_id,
                status="submitted",
            )

            with self._display.console.status(
                "[cyan]Running Request Analyzer...[/cyan]"
            ):
                response = await self._analyzer.analyze(
                    user_input,
                    session_id=self._session.session_id,
                    request_id=request_id,
                )

            if real and response.success and response.analysis:
                try:
                    await self._resolve_files(response.analysis)
                except (ToolError, OSError) as exc:
                    self._display.render_error(
                        str(exc)
                        if isinstance(exc, ToolError)
                        else "Cannot search this workspace."
                    )
                    continue
            self._session.set_last_analysis(response, est_tokens)
            assistant_summary = (
                response.analysis.recommended_next_action
                if response.success and response.analysis
                else (response.error_message or "Analysis failed.")
            )
            message = self._session.add_message(
                request_id=request_id, role="assistant", content=assistant_summary
            )
            await self._demo.context.add_message(message, response.token_usage)
            self._display.render_analysis(response)

            if response.success and response.analysis:
                if real:
                    try:
                        plan = self._demo.create_plan(response)
                        calls = select_operations(response.analysis, plan)
                        self._display.render_plan(plan, simulated=False)
                        approved = False
                        if plan.approval_requirements:
                            try:
                                answer = await self._prompt_session.prompt_async(
                                    "Allow this plan to request changes? [y/N] "
                                )
                                approved = answer.strip().lower() in {"y", "yes"}
                            except (EOFError, KeyboardInterrupt):
                                approved = False
                        outcome = await self._demo.execute_tools(
                            response, self.tools, calls, approved=approved
                        )
                        self._display.render_demo(self._demo, "/execution")
                        if outcome.execution.errors:
                            self._display.render_demo(self._demo, "/errors")
                    except ToolError as exc:
                        self._display.render_error(str(exc))
                    except (ValueError, RuntimeError):
                        self._display.render_error("Cannot execute this plan safely.")
                else:
                    await self._start_demo(response)
            else:
                for status in ("RECEIVED", "REJECTED"):
                    await self._demo.context.update_execution_state(
                        request_id, "request", request_id, status, "Analysis failed"
                    )

    async def _start_demo(self, response):
        try:
            plan = self._demo.create_plan(response)
        except ValueError:
            await self._demo.submit_request(response)
            self._display.render_demo(self._demo, "/errors")
            return
        self._display.render_plan(plan)
        approved = False
        if plan.approval_requirements:
            try:
                with patch_stdout():
                    answer = await self._prompt_session.prompt_async(
                        "Plan includes environment changes. Approve simulation only? [y/N] "
                    )
                approved = answer.strip().lower() in {"y", "yes"}
            except (EOFError, KeyboardInterrupt):
                approved = False
        job = self._demo.start(plan, approved=approved, analysis=response.analysis)
        self._display.render_demo(self._demo, "/execution")
        job.add_done_callback(self._show_result)

    def _show_result(self, job):
        if not job.cancelled() and job.exception():
            self._display.render_error(
                "Demo failed. Check database connectivity and execution state."
            )
            return
        if job.cancelled():
            return
        state = job.result().execution
        if self._demo.current_id != state.execution_id:
            return
        for command in ("/execution", "/tasks", "/agents"):
            self._display.render_demo(self._demo, command)
        if state.errors:
            self._display.render_demo(self._demo, "/errors")
