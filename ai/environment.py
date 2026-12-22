"""Host-owned tool catalogue and lifecycle. No command or URL is inferred from free text."""

import asyncio
import json
import os

from ai.development import CodeExecutor, DependencyManager, ServerManager
from ai.files import FileManager
from ai.integrations import APIManager, MCPManager
from ai.sandbox import Podman, SandboxProvider
from ai.terminal import TerminalManager
from ai.tools import ToolError, ToolExecutionRequest, ToolExecutor, ToolRegistry
from ai.verification import VerificationEngine

PERMISSIONS = {
    "file_read",
    "file_write",
    "file_delete",
    "terminal",
    "dependencies",
    "code",
    "server",
    "sandbox",
    "network",
    "mcp",
}


class Environment:
    def __init__(
        self,
        root,
        context,
        approve=None,
        gateway=None,
        *,
        provider: SandboxProvider | None = None,
        endpoints=None,
        permissions=None,
    ):
        self.context = context
        self.files = FileManager(root, gateway)
        self.terminal = TerminalManager(self.files)
        self.sandbox = provider or Podman(
            self.terminal,
            os.getenv("HARNESS_PODMAN_IMAGE", ""),
            os.getenv("HARNESS_SANDBOX_NETWORK") == "1",
        )
        self.dependencies = DependencyManager(self.files, self.sandbox)
        self.code = CodeExecutor(self.files, self.sandbox)
        self.servers = ServerManager(self.files, self.sandbox, context.store.scope[1])
        self.registry = reg = ToolRegistry()
        self.files.register(reg)
        self.mcp = MCPManager(reg)
        self.api = APIManager(endpoints)
        reg.bind(self.api.http_request, "network", mode="network")
        reg.bind(self.terminal.execute_command, "terminal", approval=False)
        snapshot_permissions = (
            ("file_read", "network") if self.sandbox.network else ("file_read",)
        )
        reg.bind(
            self.sandbox.create_sandbox,
            "sandbox",
            mode="sandbox",
            requires=snapshot_permissions,
        )
        reg.bind(
            self.sandbox.execute_in_sandbox,
            "sandbox",
            mode="sandbox",
            requires=snapshot_permissions,
        )
        reg.bind(
            self.sandbox.availability, "sandbox", name="podman_status", approval=False
        )
        for name in (
            "detect_package_manager",
            "detect_dependencies",
            "list_dependencies",
        ):
            reg.bind(
                getattr(self.dependencies, name), "file_read", name=name, approval=False
            )
        for name in (
            "install_dependency",
            "remove_dependency",
            "update_dependency",
            "check_outdated_dependencies",
            "audit_dependencies",
        ):
            reg.bind(
                getattr(self.dependencies, name),
                "dependencies",
                mode="sandbox",
                requires=snapshot_permissions,
            )
        for name in (
            "execute_file",
            "execute_project",
            "execute_tests",
            "detect_runtime",
        ):
            reg.bind(
                getattr(self.code, name),
                "code",
                mode="sandbox",
                requires=snapshot_permissions,
            )
        for name in (
            "start_server",
            "stop_server",
            "restart_server",
            "list_servers",
            "get_server_status",
            "get_server_logs",
            "check_server_health",
            "detect_server",
        ):
            reg.bind(
                getattr(self.servers, name),
                "server",
                approval=name.startswith(("start", "stop", "restart")),
                requires=snapshot_permissions
                if name in {"start_server", "restart_server", "detect_server"}
                else (),
            )
        for name in (
            "start_sandbox",
            "stop_sandbox",
            "remove_sandbox",
            "get_sandbox_status",
            "get_sandbox_logs",
        ):
            reg.bind(getattr(self.sandbox, name), "sandbox", mode="sandbox")
        self.checks = VerificationEngine(self)
        reg.bind(
            self.checks.run_suite,
            "code",
            name="verify_tests",
            mode="sandbox",
            requires=("file_read",),
        )
        reg.bind(
            self.checks.check_source,
            "code",
            name="verify_code",
            mode="sandbox",
            requires=("file_read",),
        )
        reg.bind(
            self.checks.review_code,
            "network",
            name="review_code",
            mode="network",
            requires=("file_read",),
        )
        allowed = PERMISSIONS if permissions is None else set(permissions)
        self.executor = ToolExecutor(
            reg,
            context,
            self.files,
            user=allowed,
            project=allowed,
            agents={"operator": allowed},
            approve=approve,
        )
        self.executor.verifier = self.checks
        self.executor.resources = self.resources
        self.notify = None
        self.interaction = asyncio.Lock()

    def resources(self):
        return {
            "managed_servers": self.servers.servers,
            "sandboxes": self.sandbox.records,
        }

    async def execute(self, request):
        if self.notify:
            self.notify(request, None)
        result = await self.executor.execute(request)
        if self.notify:
            self.notify(request, result)
        return result

    async def dispatch(self, run, task):
        package = task.context
        agent = run.owner.registry.get_agent(package.agent_id)
        item = run.state.tasks[task.task_id]
        if (
            agent.current_task_id != task.task_id
            or item.agent_id != agent.agent_id
            or item.status != "RUNNING"
            or run.state.status not in ("RUNNING", "WAITING")
        ):
            raise ToolError("No active assignment")
        caps = {c.name for c in agent.capabilities}
        rights = caps & PERMISSIONS
        if "dependency_management" in caps:
            rights.update({"dependencies", "file_read"})
        if caps & {"terminal", "testing"}:
            rights.update({"code", "server", "file_read"})
        if self.sandbox.network and rights & {"code", "dependencies"}:
            rights.add("network")
        if caps & {"llm_analysis", "code_review"}:
            rights.add("network")

        name, args = run.tool_calls[task.task_id]
        request = ToolExecutionRequest(
            request_id=package.request_id,
            workflow_id=run.id,
            task_id=task.task_id,
            agent_id=agent.agent_id,
            context_id=package.context_id,
            tool_name=name,
            arguments=args,
            approval_required=True,
        )
        async with self.interaction:
            self.executor.agents[agent.agent_id] = rights
            try:
                result = await self.execute(request)
            finally:
                self.executor.agents.pop(agent.agent_id, None)
        item.tool_execution_id = result.execution_id
        verification = result.verification
        item.verification = dict(
            status=verification.get("status"),
            approval=result.approval,
            risk=result.security.get("risk_level"),
            policy=result.security.get("outcome"),
            findings=verification.get("findings", [])[:3],
            recovery=result.recovery.get("recommendation"),
            **{k: str(v)[:400] for k, v in verification.get("details", {}).items()},
        )

        if result.status == "CANCELLED":
            raise asyncio.CancelledError
        if result.status != "COMPLETED":
            raise ToolError(result.error or "Tool failed")
        return json.dumps(
            {
                "tool": name,
                "verification": item.verification,
                "execution_id": result.execution_id,
                "status": result.status,
                "artifacts": result.artifacts,
                "summary": str(result.result)[:512]
                if name in ("inspect_file", "list_dependencies")
                else "",
            }
        )

    async def close(self):
        try:
            await self.servers.close()
        finally:
            try:
                await self.sandbox.close()
                await self.executor.sync_resources()
            finally:
                for name in list(self.mcp.sessions):
                    await self.mcp.disconnect(name)


def select_operations(analysis, plan):
    """Map only structured, unambiguous operations. Never invent missing file contents."""
    calls = {}
    for op in analysis.operations:
        target = op.target
        if op.action == "READ":
            tool, args = "read_file", {"path": target}
        elif op.action == "UNDERSTAND":
            tool, args = "inspect_file", {"path": target}
        elif op.action == "REVIEW":
            tool, args = "review_code", {"path": target}
        elif op.action == "EXPLAIN":
            tool, args = (
                "explain_file",
                {"path": target, "action": op.action.value.lower()},
            )
        elif op.action == "DELETE":
            tool, args = "delete_file", {"path": target}
        elif op.action == "EXECUTE":
            tool, args = "execute_file", {"path": target}
        elif op.action == "INSTALL":
            languages = {s.lower() for s in analysis.entities.languages}
            managers = {
                pm
                for lang, pm in (
                    ("go", "go"),
                    ("python", "pip"),
                    ("javascript", "npm"),
                    ("typescript", "npm"),
                )
                if lang in languages
            }
            if len(managers) != 1:
                raise ToolError(
                    "Specify the package manager with /tool install_dependency."
                )
            tool, args = (
                "install_dependency",
                {"name": target, "manager": managers.pop()},
            )
        else:
            raise ToolError("No exact mapping. Use /tool with explicit arguments.")
        calls[op.operation_id] = (tool, args)
        calls["inspect-" + op.operation_id] = (
            "get_file_metadata",
            {"path": target if op.action != "INSTALL" else "."},
        )
    if not all(t.task_id in calls for t in plan.tasks):
        raise ToolError("Incomplete operation list. Use /tool.")
    return {t.task_id: calls[t.task_id] for t in plan.tasks}
