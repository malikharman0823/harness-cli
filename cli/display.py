"""Rich terminal rendering for Harness CLI."""

from __future__ import annotations

import json

from rich.console import Console, Group
from rich import box
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ai.gateway import ModelInfo
from ai.models import AnalysisResponse
from cli.session import ConversationMessage, SessionManager
from shared.config import HarnessConfig


class HarnessDisplay:
    """Handles all Rich terminal output for Harness."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def render_header(
        self,
        config: HarnessConfig,
        session: SessionManager,
        connected: bool,
        status_note: str | None = None,
    ) -> None:
        """Render the Harness startup header."""
        status_str = (
            "[green]Connected[/green]"
            if connected
            else "[yellow]Not Configured[/yellow]"
        )
        if status_note and not connected:
            status_str = f"[yellow]{status_note}[/yellow]"

        used_tokens = (
            session.total_actual_tokens or session.total_estimated_input_tokens
        )
        header_text = (
            f"[bold cyan]{config.app_name.upper()} v{config.app_version}[/bold cyan]\n\n"
            f"[bold]Provider:[/bold] {config.model_provider}\n"
            f"[bold]Model:[/bold]    {config.model_name}\n"
            f"[bold]Session:[/bold]  {session.session_id}\n"
            f"[bold]Status:[/bold]   {status_str}\n"
            f"[bold]Context:[/bold]  {used_tokens:,} / {config.model_context_window:,} tokens\n\n"
            "[dim]Type a request or /help for commands. Use /multiline for multi-line input.[/dim]"
        )
        self.console.print(
            Panel(header_text, border_style="cyan", padding=(1, 2), expand=False)
        )

    def render_help(self) -> None:
        """Render available slash commands."""
        table = Table(
            title="Available Commands",
            title_justify="left",
            box=box.SIMPLE,
            padding=(0, 2),
            show_header=False,
        )
        table.add_column("Command", style="bold cyan")
        table.add_column("Description", style="white")
        commands = [
            ("/help", "Display available commands"),
            ("/verify [path]", "Verification history or check source"),
            ("/review [path]", "Advisory reviews or review one file"),
            ("/test runner path", "Run selected sandbox tests"),
            ("/test-all runner", "Run a sandbox suite"),
            ("/security", "Policy decisions"),
            ("/approvals", "Consent history"),
            ("/pending-approvals", "Open requests"),
            ("/regressions", "Changes and regression evidence"),
            ("/recovery [id evidence]", "Show plans or request one retry"),
            ("/tools", "Discover registered tools"),
            ("/tool <name> <JSON>", "Run a structured tool request"),
            ("/run <request>", "Analyze and execute supported operations"),
            ("/tool-history", "Show local execution results"),
            ("/executions", "Show tool execution metrics"),
            ("/servers", "Inspect managed servers"),
            ("/sandboxes", "Inspect Podman sessions"),
            ("/dependencies", "Detect project dependencies"),
            ("/memory", "List memories or /memory save <approved text>"),
            ("/conversations", "Conversation list or /conversations <session>"),
            ("/state", "Request, workflow, task and agent status"),
            ("/checkpoints", "Recent workflow checkpoints"),
            ("/resume", "Inspect resumable demos or /resume <execution-id>"),
            ("/agents", "List agents"),
            ("/plan", "Show plan and prerequisites"),
            ("/tasks", "Inspect assignments and progress"),
            ("/processes", "Show terminal and workflow processes"),
            ("/execution", "Show execution ID and status"),
            ("/errors", "Show execution errors"),
            ("/cancel [id]", "Cancel the current simulation"),
            ("/exit", "Exit the application"),
            ("/clear", "Clear terminal display"),
            ("/history", "Display session history"),
            ("/status", "Display system and session status"),
            ("/model", "Display current model configuration"),
            ("/context", "Display context usage"),
            ("/last", "Display the previous request analysis"),
            ("/multiline", "Enter multiline input mode (finish with /end)"),
            ("/reset", "Reset current conversation"),
            ("/version", "Display application version"),
        ]
        sections = {
            "/help": "Getting started",
            "/verify": "Verification",
            "/security": "Security and recovery",
            "/tools": "Tools and environments",
            "/memory": "Workspace and memory",
            "/agents": "Workflow",
            "/exit": "Session",
        }
        for cmd, desc in commands:
            if title := sections.get(cmd.split()[0]):
                if cmd != "/help":
                    table.add_section()
                table.add_row(Text(title, style="bold"), "")
            table.add_row(cmd, desc)
        self.console.print(table)

    @staticmethod
    def _fields(rows):
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="dim", max_width=14)
        grid.add_column(ratio=1)
        for label, value in rows:
            if value:
                grid.add_row(label, Text(str(value)))
        return grid

    def render_tools(self, tools, name=None):
        table = Table(
            title="Registered tools",
            title_justify="left",
            box=box.SIMPLE,
            padding=(0, 1),
        )
        table.add_column("Tool", style="bold cyan")
        table.add_column("Mode")
        table.add_column("Access")
        schema = None
        for tool in sorted(tools, key=lambda t: (t.execution_mode, t.name)):
            if name and name != tool.name:
                continue
            access = "Approval" if tool.approval else "Read"
            if not tool.enabled:
                access = "Disabled"
            table.add_row(tool.name, tool.execution_mode, access)
            if name:
                schema = tool.input_schema
        if not table.row_count:
            self.render_info("No matching tools.")
            return
        self.console.print(table)
        if schema is not None:
            self.console.print(
                Panel(
                    Text(json.dumps(schema, indent=2)),
                    title="Arguments",
                    title_align="left",
                    padding=(1, 2),
                )
            )

    def render_approval(self, request, policy, root):
        fields = self._fields(
            [
                ("Tool", request.tool_name),
                ("Risk", policy["risk_level"]),
                ("Reason", policy["reason"]),
                ("Workspace", root),
                ("Directory", request.working_directory),
            ]
        )
        args = json.dumps(
            request.arguments, sort_keys=True, ensure_ascii=True, indent=2
        )
        self.console.print(
            Panel(
                Group(fields, Text("\nExact arguments", style="bold"), Text(args)),
                title="REAL OPERATION",
                title_align="left",
                border_style="yellow",
                padding=(1, 2),
            )
        )

    def render_tool_result(self, result):
        color = "green" if result.status == "COMPLETED" else "red"
        rows = [
            ("Approval", result.approval),
            (
                "Security",
                "   ".join(
                    filter(
                        None,
                        [
                            result.security.get("outcome"),
                            result.security.get("risk_level"),
                        ],
                    )
                ),
            ),
            ("Verification", result.verification.get("status", "unavailable")),
        ]
        rows.extend(
            (key.replace("_", " "), value)
            for key, value in result.verification.get("checks", {}).items()
        )
        blocks = [self._fields(rows)]

        def section(label, value, style="bold cyan"):
            if not value:
                return
            safe = "".join(c for c in value[:3000] if c.isprintable() or c in "\n\t")
            if len(value) > 3000:
                safe += "\n[preview truncated]"
            blocks.extend([Text("\n" + label, style=style), Text(safe.rstrip("\n"))])

        section("Error", result.error, "bold red")
        section("Next step", result.recovery.get("recommendation"), "bold yellow")
        if (
            result.tool_name == "update_file"
            and result.artifacts
            and result.status != "COMPLETED"
        ):
            section("File updated", "Review the backup before retrying.", "bold yellow")
        section("Output", result.stdout)
        section("Standard error", result.stderr, "yellow")
        if result.result:
            section("Result", json.dumps(result.result, indent=2, ensure_ascii=True))
        section("Artifacts", "\n".join(result.artifacts))
        title = Text(
            f"{result.tool_name}   {result.status}   {result.execution_time:.3f}s",
            style="bold",
        )
        self.console.print(
            Panel(
                Group(*blocks),
                title=title,
                title_align="left",
                border_style=color,
                padding=(1, 2),
            )
        )

    def render_analysis(self, response: AnalysisResponse) -> None:
        """Render a structured RequestAnalysis response."""
        if not response.success or response.analysis is None:
            self.render_error(response.error_message or "Analysis failed.")
            return

        a = response.analysis
        summary = (
            f"[bold]Primary Intent:[/bold] [cyan]{a.intent.primary_intent.value}[/cyan] "
            f"(confidence: {a.intent.confidence:.2f})\n"
            f"[bold]Secondary Intents:[/bold] "
            f"{', '.join(i.value for i in a.intent.secondary_intents) or 'None'}\n"
            f"[bold]Complexity:[/bold] [magenta]{a.complexity.level.value}[/magenta]\n"
            f"\n[bold]Explanation:[/bold] {a.intent.explanation}\n"
            f"\n[bold]Recommended Next Action:[/bold] {a.recommended_next_action}"
        )
        self.console.print(
            Panel(
                summary,
                padding=(1, 2),
                title=f"Request Analysis ({a.metadata.request_id})",
                border_style="green",
            )
        )

        if a.operations:
            op_table = Table(title="Planned Operations", border_style="blue")
            op_table.add_column("ID", style="bold cyan")
            op_table.add_column("Action", style="magenta")
            op_table.add_column("Target", style="white")
            op_table.add_column("Deps", style="dim")
            op_table.add_column("Description", style="white")
            for op in a.operations:
                op_table.add_row(
                    op.operation_id,
                    op.action.value,
                    op.target,
                    ", ".join(op.dependencies) or "-",
                    op.description,
                )
            self.console.print()
            self.console.print(op_table)

        if a.constraints.explicit_restrictions or a.constraints.technical_requirements:
            lines = []
            if a.constraints.technical_requirements:
                lines.append(
                    "[bold]Technical Requirements:[/bold] "
                    + "; ".join(a.constraints.technical_requirements)
                )
            if a.constraints.explicit_restrictions:
                lines.append(
                    "[bold red]Restrictions:[/bold red] "
                    + "; ".join(a.constraints.explicit_restrictions)
                )
            self.console.print(
                Panel("\n".join(lines), title="Constraints", border_style="yellow")
            )

        if a.ambiguities:
            self.console.print(
                Panel(
                    "\n".join(f"- {amb}" for amb in a.ambiguities),
                    title="Ambiguities",
                    border_style="yellow",
                )
            )

        usage = response.token_usage or {}
        in_tok = usage.get("input_tokens")
        out_tok = usage.get("output_tokens")
        tot_tok = usage.get("total_tokens")
        tok_str = (
            f"actual={tot_tok} (in={in_tok}, out={out_tok})"
            if tot_tok is not None
            else f"estimated_in={a.metadata.estimated_input_tokens} (provider usage not reported)"
        )
        self.console.print(
            f"[dim]Latency: {response.latency_ms:.0f} ms | Tokens: {tok_str}[/dim]"
        )

    def render_history(self, messages: list[ConversationMessage]) -> None:
        """Render session conversation history."""
        if not messages:
            self.render_info("No messages in current session.")
            return
        table = Table(title="Session History", border_style="cyan")
        table.add_column("Time (UTC)", style="dim", no_wrap=True)
        table.add_column("Role", style="bold cyan")
        table.add_column("Request ID", style="dim")
        table.add_column("Content", style="white")
        for msg in messages:
            preview = (
                msg.content if len(msg.content) <= 120 else msg.content[:117] + "..."
            )
            table.add_row(
                msg.timestamp.strftime("%H:%M:%S"), msg.role, msg.request_id, preview
            )
        self.console.print(table)

    def render_status(
        self, config: HarnessConfig, session: SessionManager, connected: bool
    ) -> None:
        """Render system and session status."""
        status_text = (
            f"[bold]Session ID:[/bold] {session.session_id}\n"
            f"[bold]Provider:[/bold]   {config.model_provider} ({'Connected' if connected else 'Not Configured'})\n"
            f"[bold]Model:[/bold]      {config.model_name}\n"
            f"[bold]Requests:[/bold]   {session.request_count}\n"
            f"[bold]Messages:[/bold]   {len(session.get_messages())}"
        )
        self.console.print(
            Panel(
                status_text,
                title="System & Session Status",
                border_style="cyan",
                padding=(1, 2),
            )
        )

    def render_model_info(self, info: ModelInfo, masked_key: str) -> None:
        """Render current model configuration."""
        text = (
            f"[bold]Provider:[/bold]       {info.provider}\n"
            f"[bold]Model:[/bold]          {info.model_name}\n"
            f"[bold]Base URL:[/bold]       {info.base_url}\n"
            f"[bold]API Key:[/bold]        {masked_key}\n"
            f"[bold]Temperature:[/bold]    {info.temperature}\n"
            f"[bold]Max Tokens:[/bold]     {info.max_tokens}\n"
            f"[bold]Timeout:[/bold]        {info.timeout}s\n"
            f"[bold]Context Window:[/bold] {info.context_window:,}"
        )
        self.console.print(
            Panel(
                text, title="Model Configuration", border_style="cyan", padding=(1, 2)
            )
        )

    def render_context_usage(
        self, config: HarnessConfig, session: SessionManager
    ) -> None:
        """Render token and context usage."""
        used = session.total_actual_tokens or session.total_estimated_input_tokens
        pct = (
            round((used / config.model_context_window) * 100, 2)
            if config.model_context_window
            else 0.0
        )
        remaining = max(0, config.model_context_window - used)
        text = (
            f"[bold]Estimated Input Tokens (session):[/bold] {session.total_estimated_input_tokens:,}\n"
            f"[bold]Actual Input Tokens (session):[/bold]    {session.total_actual_input_tokens:,}\n"
            f"[bold]Actual Output Tokens (session):[/bold]   {session.total_actual_output_tokens:,}\n"
            f"[bold]Actual Total Tokens (session):[/bold]    {session.total_actual_tokens:,}\n"
            f"[bold]Context Window:[/bold]                   {config.model_context_window:,}\n"
            f"[bold]Approx. Usage:[/bold]                    {pct}%\n"
            f"[bold]Remaining Capacity:[/bold]               {remaining:,}"
        )
        self.console.print(
            Panel(text, title="Context Usage", border_style="cyan", padding=(1, 2))
        )

    def render_error(self, message: str) -> None:
        """Render an error message."""
        self.console.print(
            Panel(Text(message, style="bold red"), title="Error", border_style="red")
        )

    def render_info(self, message: str) -> None:
        """Render an informational message."""
        self.console.print(f"[cyan]{message}[/cyan]")

    def clear(self) -> None:
        """Clear the terminal."""
        self.console.clear()

    def render_plan(self, plan, simulated=True):
        self.console.print(
            "SIMULATION ONLY | No files or commands will be executed."
            if simulated
            else "REAL TOOL PLAN | Each operation requires approval."
        )
        tasks = {t.task_id: t for t in plan.tasks}
        for index, group in enumerate(plan.parallel_groups, 1):
            for key in group:
                t = tasks[key]
                label = " (approval required)" if t.requires_approval else ""
                self.console.print(
                    Text(
                        f"\n  {index}. {key}{label}\n     {t.description}\n     After  {', '.join(t.dependencies) or '-'}    Skills  {', '.join(t.required_capabilities)}"
                    )
                )

    def render_demo(self, demo, command):
        agents = {a.agent_id: a for a in demo.registry.list_agents()}
        if command == "/agents":
            for key, a in agents.items():
                self.console.print(
                    Text(
                        f"Agent {a.agent_name} {key} | {a.status} {a.current_task_id or ''}"
                    )
                )
            return
        if not demo.current_id:
            self.render_info("No execution in this session.")
            return
        state = demo.get_execution()
        label = "Demo" if state.simulated else "Tools"
        if command == "/plan" and state.plan:
            self.render_plan(state.plan, state.simulated)
        elif command == "/tasks" and state.plan:
            for task in state.plan.tasks:
                t = state.tasks[task.task_id]
                agent = agents.get(t.agent_id)
                self.console.print(
                    Text(
                        f"{label} {task.task_id} | P{task.priority} | {agent.agent_name if agent else '-'} | {t.status}"
                    )
                )
        elif command == "/processes":
            processes = demo.list_processes()
            if not processes:
                self.render_info("No workflow processes.")
            for p in processes:
                self.console.print(
                    Text(
                        f"{label} {p.process_id} | {p.task_id} | {p.process_type} | {p.status} | {p.duration:.3f}s | exit {p.exit_code}"
                    )
                )
        elif command == "/errors":
            if not state.errors:
                self.render_info("No execution errors.")
            for e in state.errors:
                self.render_error(f"{e.error_type} {e.task_id or ''} {e.message}")
        else:
            done = sum(t.status == "COMPLETED" for t in state.tasks.values())
            self.console.print(
                Text(
                    f"{label} {state.execution_id} | {state.status} | {done}/{len(state.tasks)} complete"
                )
            )
