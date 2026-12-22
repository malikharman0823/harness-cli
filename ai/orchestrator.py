"""Single active demo workflow per terminal, with in-memory execution history."""

import asyncio
import logging
import math
import traceback
from datetime import datetime
from enum import StrEnum
from typing import TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from ai.agents import (
    PROFILES,
    Agent,
    AgentAssignment,
    AgentCapability,
    AgentMessage,
    AgentRegistry,
    MessageBus,
    now,
)
from ai.context import ContextEngine, ContextPackage
from ai.memory import clean, sanitize
from ai.models import AnalysisResponse
from ai.planner import ExecutionPlan, PlannedTask, create_plan, uid
from ai.processes import Process, ProcessManager
from shared.logging import log_event


class WorkflowStatus(StrEnum):
    INITIALIZED = "INITIALIZED"
    PLANNING = "PLANNING"
    READY = "READY"
    RUNNING = "RUNNING"
    WAITING = "WAITING"
    BLOCKED = "BLOCKED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class TaskStatus(StrEnum):
    CREATED = "CREATED"
    PLANNED = "PLANNED"
    QUEUED = "QUEUED"
    ASSIGNED = "ASSIGNED"
    RUNNING = "RUNNING"
    WAITING = "WAITING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"
    CANCELLED = "CANCELLED"


class ErrorType(StrEnum):
    REQUEST_ERROR = "REQUEST_ERROR"
    PLANNING_ERROR = "PLANNING_ERROR"
    AGENT_ERROR = "AGENT_ERROR"
    TASK_ERROR = "TASK_ERROR"
    PROCESS_ERROR = "PROCESS_ERROR"
    COMMUNICATION_ERROR = "COMMUNICATION_ERROR"
    TIMEOUT_ERROR = "TIMEOUT_ERROR"
    DEPENDENCY_ERROR = "DEPENDENCY_ERROR"
    WORKFLOW_ERROR = "WORKFLOW_ERROR"
    SYSTEM_ERROR = "SYSTEM_ERROR"


FLOW = {
    "INITIALIZED": {"PLANNING"},
    "PLANNING": {"READY", "BLOCKED"},
    "READY": {"RUNNING", "BLOCKED"},
    "RUNNING": {"WAITING", "COMPLETED", "BLOCKED"},
    "WAITING": {"RUNNING", "BLOCKED"},
}
TASK_FLOW = {
    "CREATED": {"PLANNED"},
    "PLANNED": {"QUEUED", "WAITING"},
    "WAITING": {"QUEUED"},
    "QUEUED": {"ASSIGNED"},
    "ASSIGNED": {"RUNNING"},
    "RUNNING": {"COMPLETED", "WAITING"},
}


class TaskState(BaseModel):
    verification: dict = {}
    tool_execution_id: str | None = None
    status: TaskStatus = TaskStatus.CREATED
    agent_id: str | None = None
    retries: int = 0
    result: str | None = None


class ErrorRecord(BaseModel):
    error_id: str = Field(default_factory=uid)
    request_id: str
    execution_id: str
    task_id: str | None = None
    agent_id: str | None = None
    process_id: str | None = None
    component: str
    error_type: ErrorType
    message: str
    traceback_reference: str | None = None
    timestamp: datetime = Field(default_factory=now)
    severity: str = "ERROR"
    recoverable: bool = False
    retry_count: int = 0


class WorkflowExecution(BaseModel):
    simulated: bool = True
    execution_id: str = Field(default_factory=uid)
    request_id: str
    session_id: str
    plan: ExecutionPlan | None = None
    status: WorkflowStatus = WorkflowStatus.INITIALIZED
    tasks: dict[str, TaskState] = Field(default_factory=dict)
    assignments: list[AgentAssignment] = Field(default_factory=list)
    errors: list[ErrorRecord] = Field(default_factory=list)


class OrchestratorResponse(BaseModel):
    execution: WorkflowExecution
    simulated: bool = True


class OrchestratorState(TypedDict):
    execution_id: str
    route: str
    snapshot: dict
    processes: list
    demo: bool
    inputs: dict


class AgentTask(PlannedTask):
    context: ContextPackage
    operation_key: str


async def demonstrate(task):
    await asyncio.sleep(0.35)
    return "Simulated completion"


class Run:
    """Execution-local state. All workers run on the terminal event loop."""

    def __init__(self, owner, request_id, session_id, restored=None):
        self.owner = owner
        self.state = WorkflowExecution(request_id=request_id, session_id=session_id)
        self.context = owner.context
        self.tool_calls = {}
        self.safe_demo = owner.runner is demonstrate
        self.restored = restored
        self.inputs = {}
        self.events = []
        self.analysis = None
        self.seen_agents = set()
        if restored:
            self.state = WorkflowExecution.model_validate(restored["snapshot"])
            self.inputs = restored["inputs"]
        self.id = self.state.execution_id
        self.cancel = asyncio.Event()
        self.processes = ProcessManager(self.id, self.event)
        self.bus = MessageBus(self.id, owner.registry, self.event)
        self.queue = asyncio.PriorityQueue(maxsize=256)
        self.workers = {}
        if restored:
            self.seen_agents.update(a.agent_id for a in self.state.assignments)
            for row in restored["processes"]:
                proc = Process.model_validate(row)
                self.processes.records[proc.process_id] = proc
            for t in self.state.plan.tasks:
                if self.state.tasks[t.task_id].status == "QUEUED":
                    self.queue.put_nowait((t.priority, t.task_id, t))
        else:
            self.track("workflow", self.id, "INITIALIZED", "Created")
            self.track("request", request_id, "RECEIVED", "Submitted")

    def track(self, kind, key, status, reason, **metadata):
        self.events.append((kind, key, str(status), reason, metadata, now()))

    async def flush(self):
        while self.events:
            kind, key, status, reason, metadata, stamp = self.events[0]
            await self.context.update_execution_state(
                self.id, kind, key, status, reason, metadata=metadata, timestamp=stamp
            )
            self.events.pop(0)

    def snapshot(self, route):
        return {
            "snapshot": sanitize(self.state.model_dump(mode="json")),
            "processes": [
                p.model_dump(mode="json") for p in self.processes.list_processes()
            ],
            "route": route,
            "inputs": self.inputs,
            "demo": self.safe_demo,
        }

    def event(self, message, **fields):
        if message == "Agent status changed":
            key = fields["agent_id"]
            if key not in self.seen_agents:
                self.track("agent", key, "REGISTERED", "Discovered")
                if fields["status"] != "IDLE":
                    self.track("agent", key, "IDLE", "Available")
                self.seen_agents.add(key)
            self.track(
                "agent", key, fields["status"], message, task_id=fields.get("task_id")
            )
        elif message.startswith("Process "):
            self.track(
                "process",
                fields["process_id"],
                fields.get("status", "CREATED"),
                message,
                agent_id=fields["agent_id"],
                task_id=fields["task_id"],
            )
        log_event(
            self.owner.logger,
            logging.ERROR if fields.get("error_type") else logging.INFO,
            message,
            session_id=self.state.session_id,
            request_id=self.state.request_id,
            execution_id=self.id,
            **fields,
        )

    def change(self, status, key=None):
        item = self.state if key is None else self.state.tasks[key]
        transitions = FLOW if key is None else TASK_FLOW
        if item.status not in transitions or status not in transitions[item.status] | {
            "FAILED",
            "CANCELLED",
        } | ({"BLOCKED"} if key else set()):
            raise ValueError("Invalid transition")
        item.status = WorkflowStatus(status) if key is None else TaskStatus(status)
        self.track(
            "workflow" if key is None else "task",
            key or self.id,
            status,
            "Lifecycle update",
            agent_id=getattr(item, "agent_id", None),
            result=getattr(item, "result", None),
        )
        self.event(
            "Workflow status changed" if key is None else "Task status changed",
            task_id=key,
            status=status,
            agent_id=getattr(item, "agent_id", None),
        )

    def error(self, kind, message, key=None, pid=None, exc=None, retry=False):
        task = self.state.tasks.get(key)
        ref = None
        if exc:
            frames = traceback.extract_tb(exc.__traceback__)
            ref = (
                type(exc).__name__
                + " "
                + " > ".join(f"{f.name}:{f.lineno}" for f in frames)
            )
        record = ErrorRecord(
            request_id=self.state.request_id,
            execution_id=self.id,
            task_id=key,
            agent_id=task.agent_id if task else None,
            process_id=pid,
            component=kind.lower(),
            error_type=kind + "_ERROR",
            message=message,
            traceback_reference=ref,
            retry_count=task.retries if task else 0,
            recoverable=retry,
        )
        self.state.errors.append(record)
        self.event(
            "Error registered",
            task_id=key,
            agent_id=record.agent_id,
            process_id=pid,
            error_type=record.error_type,
            traceback_reference=ref,
        )

    async def notify(self, task, kind):
        key = task.task_id
        agent = self.state.tasks[key].agent_id
        parent = self.owner.registry.get_agent(agent).parent_agent_id
        coordinator = parent or self.bus.controller.agent_id
        sender, receiver = (
            (coordinator, agent) if kind == "TASK_ASSIGNMENT" else (agent, coordinator)
        )
        for participant in {sender, receiver}:
            self.bus.subscribe(participant, key)
        await self.bus.send_message(
            AgentMessage(
                conversation_id=key,
                execution_id=self.id,
                sender_agent_id=sender,
                receiver_agent_id=receiver,
                parent_agent_id=parent,
                task_id=key,
                message_type=kind,
                content=("Demo " if self.state.simulated else "Tool ") + kind,
            )
        )
        return await self.bus.receive_message(receiver, key)

    async def execute_assignment(self, task):
        if self.tool_calls:
            return await self.owner.environment.dispatch(self, task)
        return await self.owner.runner(task)

    async def worker(self, task):
        key = task.task_id
        item = self.state.tasks[key]
        agent = item.agent_id
        update = self.owner.registry.update_agent_status
        pid = None
        component = "COMMUNICATION"
        try:
            component = "CONTEXT"
            package = await self.context.build_context(
                session_id=self.state.session_id,
                request_id=self.state.request_id,
                execution_id=self.id,
                task=task,
                agent_id=agent,
                results={d: self.state.tasks[d].result for d in task.dependencies},
                messages=[
                    m.content
                    for m in self.bus.get_message_history(agent)
                    if m.task_id == key
                ],
                errors=[e.message for e in self.state.errors if e.task_id == key],
                **self.inputs,
            )
            task = AgentTask(
                **task.model_dump(), context=package, operation_key=f"{self.id}:{key}"
            )
            component = "COMMUNICATION"
            update(agent, "RUNNING")
            self.change("RUNNING", key)
            await self.notify(task, "TASK_ASSIGNMENT")
            for dep in task.dependencies:
                previous = self.state.tasks[dep].agent_id
                if self.restored and previous not in self.owner.registry.agents:
                    previous = self.bus.controller.agent_id
                if previous != agent:
                    self.bus.subscribe(previous, key)
                    await self.bus.send_message(
                        AgentMessage(
                            conversation_id=key,
                            execution_id=self.id,
                            sender_agent_id=previous,
                            receiver_agent_id=agent,
                            task_id=key,
                            message_type="HANDOFF",
                            content=f"Prerequisite {dep} completed",
                        )
                    )
                    await self.bus.receive_message(agent, key)
                    self.bus.unsubscribe(previous, key)
            await self.notify(task, "TASK_STARTED")
            component = "PROCESS"
            pid = self.processes.register_process(
                Process(execution_id=self.id, agent_id=agent, task_id=key)
            )
            component = "AGENT"
            item.result = await self.processes.monitor_process(
                pid, self.execute_assignment, task
            )
            component = "CONTEXT"
            if item.result:
                item.result = clean(str(item.result))
                await self.context.save_memory(
                    item.result,
                    session_id=self.state.session_id,
                    source_request_id=self.state.request_id,
                    execution_id=self.id,
                    metadata={"task_id": key},
                )
            component = "COMMUNICATION"
            await self.notify(task, "TASK_COMPLETED")
            self.change("COMPLETED", key)
            update(agent, "COMPLETED")
        except asyncio.CancelledError:
            self.change("CANCELLED", key)
            update(agent, "CANCELLED")
            raise
        except Exception as exc:
            retry = (
                not self.tool_calls
                and component == "AGENT"
                and isinstance(exc, (TimeoutError, ConnectionError))
                and not task.requires_approval
                and item.retries < self.owner.retries
            )
            self.error(
                "TIMEOUT"
                if isinstance(exc, TimeoutError)
                else ("TASK" if component == "CONTEXT" else component),
                ("Demo task failed: " if self.state.simulated else "Tool task failed: ")
                + type(exc).__name__,
                key,
                pid,
                exc,
                retry,
            )
            if self.owner.registry.get_agent(agent).status == "ASSIGNED":
                update(agent, "CANCELLED")
            else:
                update(agent, "FAILED")
            self.change("WAITING" if retry else "FAILED", key)
            if retry:
                item.retries += 1
                self.event(
                    "Retry attempted", task_id=key, agent_id=agent, process_id=pid
                )
            if component != "COMMUNICATION" and pid:
                await self.notify(task, "TASK_FAILED")
        finally:
            update(agent, "IDLE")

    def dispatch(self):
        tasks = self.state.tasks
        for task in self.state.plan.tasks:
            key = task.task_id
            item = tasks[key]
            if item.status not in ("PLANNED", "WAITING"):
                continue
            if all(tasks[d].status == "COMPLETED" for d in task.dependencies):
                self.change("QUEUED", key)
                self.queue.put_nowait((task.priority, key, task))
            elif item.status == "PLANNED":
                self.change("WAITING", key)
        deferred = []
        while not self.queue.empty():
            entry = self.queue.get_nowait()
            self.queue.task_done()
            _, key, task = entry
            assignment = self.owner.registry.assign(self.id, task)
            if not assignment:
                deferred.append(entry)
                continue
            self.state.assignments.append(assignment)
            tasks[key].agent_id = assignment.agent_id
            self.change("ASSIGNED", key)
            self.event("Task assigned", task_id=key, agent_id=assignment.agent_id)
            self.workers[key] = asyncio.create_task(self.worker(task))
        for entry in deferred:
            self.queue.put_nowait(entry)

    async def monitor(self, _state):
        if self.state.status == "READY":
            self.change("RUNNING")
        stop = asyncio.create_task(self.cancel.wait())
        try:
            while not self.cancel.is_set():
                if not self.workers:
                    self.dispatch()
                if not self.workers:
                    if all(t.status == "COMPLETED" for t in self.state.tasks.values()):
                        return self.snapshot("COMPLETED")
                    failed = any(
                        t.status == "FAILED" for t in self.state.tasks.values()
                    )
                    for key, t in self.state.tasks.items():
                        if t.status == "QUEUED":
                            self.error(
                                "AGENT",
                                "No available agent matches required capabilities. Check /plan.",
                                key,
                            )
                        elif t.status == "WAITING":
                            self.error(
                                "DEPENDENCY", "Prerequisite did not complete", key
                            )
                    return self.snapshot("FAILED" if failed else "BLOCKED")
                self.change("WAITING")
                done, _ = await asyncio.wait(
                    [stop, *self.workers.values()], return_when=asyncio.FIRST_COMPLETED
                )
                self.change("RUNNING")
                for key, worker in list(self.workers.items()):
                    if worker in done:
                        del self.workers[key]
                        if worker.cancelled():
                            self.cancel.set()
                        else:
                            worker.result()
                if not self.workers and not self.cancel.is_set():
                    if all(t.status == "COMPLETED" for t in self.state.tasks.values()):
                        return self.snapshot("COMPLETED")
                    return self.snapshot("monitor")
            return self.snapshot("CANCELLED")
        finally:
            stop.cancel()
            for worker in self.workers.values():
                worker.cancel()
            await asyncio.gather(stop, *self.workers.values(), return_exceptions=True)
            for key in self.workers:
                t = self.state.tasks[key]
                if t.status == "ASSIGNED":  # Cancelled before the coroutine started.
                    self.owner.registry.update_agent_status(t.agent_id, "CANCELLED")
                    self.owner.registry.update_agent_status(t.agent_id, "IDLE")
            self.workers.clear()

    def finish(self, route):
        for key, t in self.state.tasks.items():
            if t.status in TASK_FLOW:
                self.change("CANCELLED" if route == "CANCELLED" else "BLOCKED", key)
        self.change(route)
        self.track(
            "request",
            self.state.request_id,
            "COMPLETED" if route == "COMPLETED" else "REJECTED",
            route,
        )
        self.event(
            "Execution cancelled" if route == "CANCELLED" else "Workflow finished",
            status=route,
        )

    async def execute(self, source, approved):
        async def prepare(_state):
            self.change("PLANNING")
            if isinstance(source, ExecutionPlan) or source.success:
                self.track(
                    "request", self.state.request_id, "ANALYZED", "Analysis available"
                )
            try:
                plan = (
                    source if isinstance(source, ExecutionPlan) else create_plan(source)
                )
                plan = ExecutionPlan.model_validate(plan.model_dump())
                self.state.plan = plan
                if isinstance(source, AnalysisResponse) or self.analysis is not None:
                    a = self.analysis or source.analysis
                    self.inputs = sanitize(
                        dict(
                            prompt=a.raw_prompt,
                            files=a.entities.files,
                            project={
                                "projects": a.entities.projects,
                                "languages": a.entities.languages,
                            },
                            constraints=[
                                v
                                for group in a.constraints.model_dump().values()
                                for v in group
                            ],
                        )
                    )
            except ValueError as exc:
                kind = (
                    "REQUEST"
                    if isinstance(source, AnalysisResponse) and not source.success
                    else "PLANNING"
                )
                self.error(
                    kind,
                    "Invalid analysis or plan. Check task IDs, dependencies and cycles.",
                    exc=exc,
                )
                return {"route": "FAILED"}
            self.event("Execution plan created")
            for task in plan.tasks:
                self.track("task", task.task_id, "CREATED", "Task created")
                self.state.tasks[task.task_id] = TaskState()
                self.event("Task created", task_id=task.task_id)
                self.change("PLANNED", task.task_id)
            self.change("READY")
            if plan.approval_requirements and approved is not True:
                self.error("REQUEST", "Explicit approval required")
                return {"route": "BLOCKED"}
            self.track("request", self.state.request_id, "ACCEPTED", "Plan approved")
            return self.snapshot("monitor")

        async def finalize(state):
            self.finish("CANCELLED" if self.cancel.is_set() else state["route"])
            return self.snapshot(self.state.status.value)

        graph = StateGraph(OrchestratorState)
        graph.add_node("prepare", prepare)
        graph.add_node("monitor", self.monitor)
        graph.add_node("finalize", finalize)
        graph.set_entry_point("prepare")
        graph.add_conditional_edges(
            "prepare", lambda s: "monitor" if s["route"] == "monitor" else "finalize"
        )
        graph.add_conditional_edges(
            "monitor", lambda s: "monitor" if s["route"] == "monitor" else "finalize"
        )
        graph.add_edge("finalize", END)
        try:
            async with asyncio.timeout(self.owner.timeout):
                compiled = graph.compile(
                    checkpointer=self.context.store.saver,
                    interrupt_after=["prepare", "monitor"],
                )
                config = self.context.states.config(self.id)
                payload = (
                    None
                    if self.restored
                    else {"execution_id": self.id, "route": "prepare"}
                )
                while True:
                    await compiled.ainvoke(payload, config, durability="sync")
                    await self.flush()
                    cp = await self.context.save_checkpoint(self, compiled)
                    if not cp.metadata["next"]:
                        break
                    if (
                        self.owner.pause_after_wave
                        and cp.metadata["next"] == ["monitor"]
                        and self.state.status == "RUNNING"
                    ):
                        break
                    payload = None
        except asyncio.CancelledError:
            if self.state.status in FLOW:
                self.finish("CANCELLED")
            raise
        except Exception as exc:
            timeout = isinstance(exc, TimeoutError)
            self.error(
                "TIMEOUT" if timeout else "WORKFLOW",
                "Execution timed out" if timeout else "Workflow error",
                exc=exc,
            )
            if self.state.status in FLOW:
                self.finish("FAILED")
        try:
            await self.flush()
        except Exception as exc:
            self.error("SYSTEM", "State persistence failed", exc=exc)
        return OrchestratorResponse(
            execution=self.state.model_copy(deep=True), simulated=self.state.simulated
        )


class Orchestrator:
    def __init__(
        self,
        logger=None,
        *,
        runner=demonstrate,
        context=None,
        pause_after_wave=False,
        timeout=60,
        retries=1,
        max_agents=32,
        max_depth=3,
        max_children=5,
    ):
        if not math.isfinite(timeout) or timeout <= 0 or not 0 <= retries <= 5:
            raise ValueError("Invalid execution limits")
        if max_agents < len(PROFILES) or max_depth < 0 or max_children < 0:
            raise ValueError("Limits must allow the nine default agents")
        self.logger = logger or logging.getLogger("harness")
        self.context = context or ContextEngine()
        self.pause_after_wave = pause_after_wave
        self.environment = None
        self.runner = runner
        self.timeout = timeout
        self.retries = retries
        self.runs = {}
        self.current_id = None
        self.active = None
        self.registry = AgentRegistry(self.event, max_agents, max_depth, max_children)
        self.initialized = False

    def event(self, message, **fields):
        if self.active and not self.active.done():
            self.runs[self.current_id].event(message, **fields)
        else:
            log_event(self.logger, logging.INFO, message, **fields)

    def initialize(self):
        if self.initialized:
            return
        for name, caps in PROFILES.items():
            self.registry.register_agent(
                Agent(
                    agent_name=name,
                    agent_type=name.lower().replace(" ", "_"),
                    description=f"Simulated {name} agent",
                    supported_operations=caps.split(),
                    capabilities=[AgentCapability(name=c) for c in caps.split()],
                )
            )
        self.initialized = True

    create_plan = staticmethod(create_plan)

    async def submit_request(self, response: AnalysisResponse, *, approved=False):
        return await self.execute_plan(response, approved=approved)

    async def execute_plan(
        self, source: ExecutionPlan | AnalysisResponse, *, approved=False
    ):
        return await self.start(source, approved=approved)

    async def execute_tools(self, response, environment, calls, *, approved=False):
        plan = self.create_plan(response)
        if (
            set(calls) != {t.task_id for t in plan.tasks}
            or environment.context is not self.context
        ):
            raise ValueError("Invalid tool scope")
        return await self.start(
            plan,
            approved=approved,
            analysis=response.analysis,
            tools=(environment, calls),
        )

    def start(self, source, *, approved=False, analysis=None, tools=None):
        if self.active and not self.active.done():
            raise RuntimeError("Workflow already active")
        self.initialize()
        meta = (
            source
            if isinstance(source, ExecutionPlan)
            else source.analysis.metadata
            if source.analysis
            else None
        )
        run = Run(
            self, meta.request_id if meta else uid(), meta.session_id if meta else uid()
        )
        if tools:
            from copy import deepcopy

            self.environment, calls = tools
            run.tool_calls = deepcopy(calls)
            run.safe_demo = False
            run.state.simulated = False
        if analysis is not None:
            if (analysis.metadata.request_id, analysis.metadata.session_id) != (
                run.state.request_id,
                run.state.session_id,
            ):
                raise ValueError("Analysis scope mismatch")
            run.analysis = analysis
        self.runs[run.id] = run
        self.current_id = run.id
        run.event("Request accepted")
        self.active = asyncio.create_task(run.execute(source, approved))
        return self.active

    async def resume_execution(self, key):
        if self.runner is not demonstrate or (self.active and not self.active.done()):
            raise ValueError("Only idle demo environments can resume")
        self.initialize()
        values = await self.context.states.recover(key)
        run = Run(self, "", "", values)
        if run.id != key or not run.state.plan or run.state.plan.approval_requirements:
            raise ValueError("Only read-only simulations can resume")
        await self.context.states.claim(values["checkpoint_id"])
        self.runs[key] = run
        self.current_id = key
        self.active = asyncio.create_task(run.execute(None, False))
        return await self.active

    def get_execution(self, key=None):
        return self.runs[key or self.current_id].state.model_copy(deep=True)

    def get_execution_status(self, key=None):
        return self.get_execution(key).status

    def get_task_status(self, task_id, key=None):
        return self.get_execution(key).tasks[task_id].status

    def get_agent_status(self, agent_id):
        return self.registry.get_agent(agent_id).status

    def get_process_status(self, process_id, key=None):
        return (
            self.runs[key or self.current_id].processes.get_process(process_id).status
        )

    def get_execution_errors(self, key=None):
        return self.get_execution(key).errors

    def list_processes(self, key=None):
        return self.runs[key or self.current_id].processes.list_processes()

    def cancel_execution(self, key):
        if not key or key != self.current_id:
            return False
        run = self.runs[key]
        if run.cancel.is_set() or run.state.status not in FLOW:
            return False
        run.cancel.set()
        run.event("Cancellation requested")
        return True

    async def shutdown(self):
        if self.active and not self.active.done():
            self.cancel_execution(self.current_id)
            await self.active
