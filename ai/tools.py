"""Policy enforcement for local tools. Only trusted application code registers handlers."""

import asyncio
import inspect
import json
import logging
import time
from collections import Counter
from contextvars import ContextVar
from datetime import datetime
from enum import StrEnum
from typing import Literal, TypedDict, get_type_hints

from jsonschema import Draft202012Validator
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, ConfigDict, Field, create_model

from ai.agents import now
from ai.guardrails import ApprovalManager, Recovery, evaluate
from ai.memory import clean, sanitize
from ai.planner import uid
from shared.logging import log_event

current_request = ContextVar("current_request", default=None)


class ToolError(Exception):
    """An actionable diagnostic safe to display."""


class ToolExecutionStatus(StrEnum):
    CREATED = "CREATED"
    VALIDATING = "VALIDATING"
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


class ToolDefinition(BaseModel, frozen=True, extra="forbid"):
    tool_id: str = Field(default_factory=uid)
    name: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,128}$")
    category: str
    description: str = Field(min_length=1)
    input_schema: dict
    output_schema: dict = Field(default_factory=lambda: {"type": "object"})
    permissions: tuple[str, ...] = Field(min_length=1)
    timeout: float = Field(default=30, gt=0, le=600)
    enabled: bool = True
    execution_mode: Literal["local", "sandbox", "network"] = "local"
    version: str = "1"
    approval: bool = True


class ToolExecutionRequest(BaseModel, extra="forbid", frozen=True):
    execution_id: str = Field(default_factory=uid, min_length=1)
    request_id: str = Field(min_length=1)
    workflow_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    tool_name: str
    arguments: dict = Field(default_factory=dict)
    working_directory: str = "."
    timeout: float = Field(default=30, gt=0, le=600)
    sandbox_required: bool = False
    approval_required: bool = False
    context_id: str | None = None


class ToolExecutionResult(BaseModel):
    execution_id: str
    tool_name: str
    status: ToolExecutionStatus = ToolExecutionStatus.CREATED
    security: dict = {}
    verification: dict = {}
    recovery: dict = {}
    approval: Literal[
        "CANCELLED", "NOT_REQUIRED", "PENDING", "APPROVED", "REJECTED", "EXPIRED"
    ] = "NOT_REQUIRED"
    stdout: str = ""
    stderr: str = ""
    result: dict = Field(default_factory=dict)
    error: str | None = None
    execution_time: float = 0
    exit_code: int | None = None
    artifacts: list[str] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=now)
    completed_at: datetime | None = None


class ToolRegistry:
    def __init__(self):
        self.entries = {}

    def register_tool(self, definition: ToolDefinition, handler, *, replace=False):
        if definition.name in self.entries and not replace:
            raise ValueError("Duplicate tool")
        if not callable(handler) or definition.input_schema.get("type") != "object":
            raise ValueError("Invalid handler or input schema")
        for schema in (definition.input_schema, definition.output_schema):
            Draft202012Validator.check_schema(schema)
        self.entries[definition.name] = (definition.model_copy(deep=True), handler)

    def bind(
        self,
        handler,
        permission,
        *,
        approval=True,
        mode="local",
        name=None,
        requires=(),
    ):
        hints = get_type_hints(handler)
        fields = {
            k: (hints[k], ... if v.default is inspect.Parameter.empty else v.default)
            for k, v in inspect.signature(handler).parameters.items()
        }
        schema = create_model(
            "Arguments", __config__=ConfigDict(extra="forbid"), **fields
        ).model_json_schema()
        self.register_tool(
            ToolDefinition(
                name=name or handler.__name__,
                category=permission.split("_")[0],
                description=handler.__doc__ or handler.__name__.replace("_", " "),
                input_schema=schema,
                permissions=(permission, *requires),
                approval=approval,
                execution_mode=mode,
            ),
            handler,
        )

    def unregister_tool(self, name):
        del self.entries[name]

    def get_tool(self, name):
        if name not in self.entries:
            raise ToolError("Unknown tool")
        return self.entries[name][0].model_copy(deep=True)

    def list_tools(self):
        return [self.get_tool(k) for k in self.entries]

    def get_tools_by_category(self, category):
        return [t for t in self.list_tools() if t.category == category]

    def enable_tool(self, name, enabled=True):
        tool, handler = self.entries[name]
        self.entries[name] = (tool.model_copy(update={"enabled": enabled}), handler)

    def disable_tool(self, name):
        self.enable_tool(name, False)

    def validate_tool(self, name, args):
        tool = self.get_tool(name)
        if not tool.enabled:
            raise ToolError("Disabled tool")
        if not Draft202012Validator(tool.input_schema).is_valid(args):
            raise ToolError("Invalid tool arguments")
        return tool


class ToolState(TypedDict):
    status: str


class ToolExecutor:
    def __init__(
        self,
        registry,
        context,
        workspace,
        *,
        user,
        project,
        agents,
        approve=None,
        logger=None,
    ):
        self.registry = registry
        self.context = context
        self.workspace = workspace
        self.user = set(user)
        self.project = set(project)
        self.agents = agents
        self.approve = approve
        self.verifier = None
        self.recovery = Recovery()
        self.approvals = ApprovalManager(
            context.store.scope, getattr(workspace, "root", ".")
        )
        self.logger = logger or logging.getLogger("harness")
        self.resources = lambda: {}
        self.history = {}
        self.running = {}
        self.audit = {}
        self.resource_lock = asyncio.Lock()

    async def validate_request(self, r):
        self.workspace.directory(r.working_directory)
        if len(r.model_dump_json()) > 1_100_000:
            raise ToolError("Request too large")
        return self.registry.validate_tool(r.tool_name, r.arguments)

    async def check_permissions(self, r):
        t = await self.validate_request(r)
        granted = self.user & self.project & set(self.agents.get(r.agent_id, ()))
        if not set(t.permissions) <= granted:
            raise ToolError("Permission denied")
        if r.sandbox_required and t.execution_mode != "sandbox":
            raise ToolError("This tool cannot satisfy sandbox isolation")
        if r.agent_id == "operator" and r.context_id:
            raise ToolError("Invalid operator context")
        if r.agent_id != "operator":
            p = self.context.retrieve_context(r.context_id, r.agent_id)
            if (p.execution_id, p.task_id, p.request_id) != (
                r.workflow_id,
                r.task_id,
                r.request_id,
            ):
                raise ToolError("Context mismatch")
        return t

    async def resolve_tool(self, r):
        return await self.check_permissions(r)

    async def execute_tool(self, tool, r):
        # Public entry points always pass through the complete workflow.
        if tool != self.registry.get_tool(r.tool_name):
            raise ToolError("Tool changed")
        return await self.execute(r)

    async def collect_result(self, execution):
        return self.history[execution].model_copy(deep=True)

    async def execute(self, request: ToolExecutionRequest):
        r = ToolExecutionRequest.model_validate(request.model_dump())
        key = r.execution_id
        out = ToolExecutionResult(execution_id=key, tool_name=r.tool_name)
        if key in self.history:
            return out.model_copy(
                update={
                    "status": ToolExecutionStatus.FAILED,
                    "error": "Duplicate execution",
                }
            )
        start = time.monotonic()
        self.history[key] = out
        self.running[key] = asyncio.current_task()
        store = self.context.store
        tool = None
        revision = 0
        # Log argument names only. File contents and remote payloads can contain secrets.
        audit = {
            "request_id": r.request_id,
            "workflow_id": r.workflow_id,
            "task_id": r.task_id,
            "agent_id": r.agent_id,
            "execution_id": key,
            "tool_name": r.tool_name,
            "working_directory": clean(r.working_directory),
            "arguments": {k: "[redacted]" for k in r.arguments},
            "started_at": out.started_at.isoformat(),
            "events": [],
        }
        self.audit[key] = audit

        async def record(status):
            nonlocal revision
            out.status = ToolExecutionStatus(status)
            audit["events"].append(status)
            audit.update(
                status=status,
                approval=out.approval,
                environment=tool.execution_mode if tool else "unresolved",
                duration=out.execution_time,
                exit_code=out.exit_code,
                error=out.error,
                artifacts=out.artifacts,
                completed_at=out.completed_at.isoformat() if out.completed_at else None,
            )
            log_event(
                self.logger,
                logging.INFO,
                "Tool execution",
                execution_id=key,
                request_id=r.request_id,
                agent_id=r.agent_id,
                task_id=r.task_id,
                status=status,
                tool=sanitize(audit),
            )
            await store.write("tool_executions", key, sanitize(audit), revision)
            revision += 1
            return {"status": status}

        async def save_outputs():
            for field in ("stdout", "stderr", "result"):
                val = getattr(out, field)
                text = (
                    json.dumps(val, ensure_ascii=False)
                    if isinstance(val, dict)
                    else val
                )
                if len(text) > 8192:
                    ref = uid()
                    await store.write(
                        "execution_artifacts",
                        ref,
                        {"execution_id": key, "field": field, "text": text[:524288]},
                    )
                    out.artifacts.append(ref)
                    setattr(
                        out,
                        field,
                        {"preview": text[:1024]} if field == "result" else text[:1024],
                    )
            for ref in list(out.artifacts):
                if ref.startswith(".harness-backups"):
                    await store.write(
                        "execution_artifacts", uid(), {"execution_id": key, "path": ref}
                    )
            audit["output"] = {
                "fields": list(out.result),
                "stdout_size": len(out.stdout),
                "stderr_size": len(out.stderr),
            }
            await self.sync_resources()

        async def validate(state):
            nonlocal tool
            await record("VALIDATING")
            try:
                tool = await self.check_permissions(r)
            except ToolError as exc:
                from ai.guardrails import PolicyDecision

                out.security = audit["security"] = PolicyDecision(
                    execution_id=key,
                    category="VALIDATION",
                    allowed=False,
                    risk_level="HIGH",
                    approval_required=False,
                    reason=str(exc),
                    violated_policies=[str(exc)],
                    outcome="DENY",
                ).model_dump()
                await store.write("security_decisions", key, sanitize(out.security))
                raise
            audit["tool_id"] = tool.tool_id
            audit["context_id"] = r.context_id
            if not await store.rows("tool_definitions", tool.tool_id):
                from ai.storage import Conflict

                try:
                    await store.write(
                        "tool_definitions", tool.tool_id, tool.model_dump(mode="json")
                    )
                except Conflict:
                    if not await store.rows("tool_definitions", tool.tool_id):
                        raise
            policy = evaluate(r, tool, self.workspace)
            out.security = audit["security"] = policy.model_dump()
            await store.write("security_decisions", key, sanitize(out.security))
            if not policy.allowed:
                raise ToolError(policy.reason)
            if policy.approval_required:
                self.approvals.create_approval(r, tool, policy)
                out.approval = "PENDING"
                return await record("WAITING_FOR_APPROVAL")
            return await record("QUEUED")

        async def authorize(state):
            await self.check_permissions(r)
            if state["status"] == "WAITING_FOR_APPROVAL":
                out.approval = "PENDING"
                try:
                    preview = r.model_copy(deep=True)
                    accepted = self.approve and await asyncio.wait_for(
                        self.approve(preview), 60
                    )
                    item = self.approvals.get_approval(key)
                    if accepted is True and preview == r:
                        self.approvals.approve_operation(r, tool, item.user_id)
                    else:
                        self.approvals.reject_operation(key)
                except TimeoutError:
                    self.approvals.expire_approval(key)
                except BaseException:
                    self.approvals.cancel_approval(key)
                    raise
                finally:
                    item = self.approvals.get_approval(key)
                    out.approval = item.decision
                    await store.write(
                        "tool_approvals", key, item.model_dump(mode="json")
                    )
                if out.approval != "APPROVED":
                    raise ToolError("Approval required or declined")
            return await record("QUEUED")

        async def invoke(state):
            if (
                await self.resolve_tool(r) != tool
                or self.registry.entries[r.tool_name][1] is not handler
            ):
                raise ToolError("Tool changed during approval")
            await record("RUNNING")
            if (
                await self.resolve_tool(r) != tool
                or self.registry.entries[r.tool_name][1] is not handler
            ):
                raise ToolError("Tool changed")
            if out.approval == "APPROVED":
                item = self.approvals.get_approval(key)
                if (
                    item.decision != "APPROVED"
                    or item.expires_at <= now()
                    or item.operation_digest != self.approvals.digest(r, tool)
                ):
                    raise ToolError("Approval expired or operation changed")
            token = current_request.set(r)
            try:
                async with asyncio.timeout(min(r.timeout, tool.timeout)):
                    if self.verifier:
                        invalid = self.verifier.prepare(r)
                        if invalid:
                            out.verification = invalid.model_dump()
                            raise ToolError("Proposed syntax failed. File unchanged.")
                    value = await handler(**r.arguments)
            finally:
                current_request.reset(token)
            if not isinstance(value, dict) or not Draft202012Validator(
                tool.output_schema
            ).is_valid(value):
                raise ToolError("Invalid tool result")
            data = sanitize(value)
            if any(not isinstance(item, str) for item in data.get("artifacts", ())):
                raise ToolError("Invalid artifact references")
            if (
                not isinstance(data.get("stdout", ""), str)
                or not isinstance(data.get("stderr", ""), str)
                or not isinstance(data.get("artifacts", []), list)
            ):
                raise ToolError("Invalid output fields")
            for attr in ("stdout", "stderr", "exit_code", "artifacts"):
                if attr in data:
                    setattr(out, attr, data.pop(attr))
            out.result = data
            if self.verifier:
                token = current_request.set(r)
                try:
                    async with asyncio.timeout(
                        195 if r.tool_name == "update_file" else min(30, r.timeout)
                    ):
                        report = await self.verifier.check(r, out)
                    out.verification = sanitize(report.model_dump())
                finally:
                    current_request.reset(token)
            if out.exit_code not in (None, 0):
                raise ToolError("Command exited with a nonzero status")
            if self.verifier and report.status != "PASSED":
                raise ToolError(
                    f"Verification {report.status}. Inspect /verify before retrying."
                )
            return {"status": "COMPLETED"}

        async def collect(state):
            out.status = ToolExecutionStatus.COMPLETED
            return state

        try:
            await record("CREATED")
            handler = self.registry.entries.get(r.tool_name, (None, None))[1]
            graph = StateGraph(ToolState)
            for node in (validate, authorize, invoke, collect):
                graph.add_node(node.__name__, node)
            graph.set_entry_point("validate")
            graph.add_conditional_edges(
                "validate",
                lambda s: (
                    "authorize" if s["status"] == "WAITING_FOR_APPROVAL" else "invoke"
                ),
            )
            graph.add_edge("authorize", "invoke")
            graph.add_edge("invoke", "collect")
            graph.add_edge("collect", END)
            await graph.compile().ainvoke({"status": "CREATED"})
        except asyncio.CancelledError:
            out.status = ToolExecutionStatus.CANCELLED
            out.error = "Cancelled"
        except TimeoutError:
            out.status = ToolExecutionStatus.TIMED_OUT
            out.error = "Tool timed out"
        except Exception as exc:
            out.status = ToolExecutionStatus.FAILED
            out.error = (
                clean(str(exc)) if isinstance(exc, ToolError) else type(exc).__name__
            )
        finally:
            self.running.pop(key, None)
            out.completed_at = now()
            out.execution_time = time.monotonic() - start
            if revision:
                try:
                    if self.verifier:
                        if out.status != "COMPLETED":
                            out.recovery = self.recovery.plan(r, out).model_dump()
                        await self.verifier.persist(r, out)
                        audit["verification"] = out.verification["status"]
                        audit["recovery"] = out.recovery.get("category")
                    await save_outputs()
                    await record(out.status.value)
                except Exception:
                    out.status = ToolExecutionStatus.FAILED
                    out.error = "Audit unavailable. Check effects before retrying."
        return out

    async def sync_resources(self):
        store = self.context.store
        async with self.resource_lock:
            for table, items in self.resources().items():
                for identity, row in list(items.items()):
                    old = await store.rows(table, identity)
                    safe = sanitize({k: v for k, v in row.items() if k != "logs"})
                    if not old or safe != {
                        k: v for k, v in old[0].items() if k != "version"
                    }:
                        await store.write(
                            table, identity, safe, old[0]["version"] if old else 0
                        )

    def cancel(self, key):
        return key in self.running and self.running[key].cancel()

    def get_execution_logs(self, key):
        return self.audit[key].copy()

    def get_tool_history(self):
        return list(self.history.values())

    def get_failed_executions(self):
        return [o for o in self.history.values() if o.status in ("FAILED", "TIMED_OUT")]

    def get_execution_metrics(self):
        items = self.get_tool_history()
        return dict(
            total=len(items),
            successful=sum(o.status == "COMPLETED" for o in items),
            failed=len(self.get_failed_executions()),
            timed_out=sum(o.status == "TIMED_OUT" for o in items),
            average_duration=sum(o.execution_time for o in items) / max(1, len(items)),
            usage=Counter(o.tool_name for o in items),
        )
