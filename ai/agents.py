"""Capability matching and execution-scoped mailboxes."""

import asyncio
from datetime import datetime, timezone
from enum import StrEnum

from pydantic import BaseModel, Field

from ai.planner import uid


def now():
    return datetime.now(timezone.utc)


class AgentStatus(StrEnum):
    REGISTERED = "REGISTERED"
    IDLE = "IDLE"
    ASSIGNED = "ASSIGNED"
    RUNNING = "RUNNING"
    WAITING = "WAITING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TERMINATED = "TERMINATED"


class MessageType(StrEnum):
    TASK_ASSIGNMENT = "TASK_ASSIGNMENT"
    TASK_STARTED = "TASK_STARTED"
    TASK_COMPLETED = "TASK_COMPLETED"
    TASK_FAILED = "TASK_FAILED"
    STATUS_UPDATE = "STATUS_UPDATE"
    INFORMATION_REQUEST = "INFORMATION_REQUEST"
    INFORMATION_RESPONSE = "INFORMATION_RESPONSE"
    ERROR_NOTIFICATION = "ERROR_NOTIFICATION"
    HANDOFF = "HANDOFF"
    CANCELLATION = "CANCELLATION"
    HEARTBEAT = "HEARTBEAT"


AGENT_FLOW = {
    "REGISTERED": ["IDLE"],
    "IDLE": ["ASSIGNED", "TERMINATED"],
    "ASSIGNED": ["RUNNING", "CANCELLED"],
    "RUNNING": ["WAITING", "FAILED", "COMPLETED", "CANCELLED"],
    "WAITING": ["RUNNING", "CANCELLED", "FAILED"],
    "FAILED": ["IDLE"],
    "CANCELLED": ["IDLE"],
    "COMPLETED": ["IDLE"],
}

PROFILES = {
    "Coding": "coding go python code_write file_read file_write configuration code_edit",
    "Research": "research web_search llm_analysis file_read",
    "Code Review": "go python code_review static_analysis file_read llm_analysis code_analysis",
    "Debugging": "debugging go python code_analysis file_read llm_analysis",
    "File Management": "file_read file_write file_delete file_management",
    "Terminal": "terminal command_execution shell_execution",
    "Dependency Management": "dependency_management installation configuration",
    "Testing": "testing test_execution go python terminal",
    "Documentation": "documentation file_write llm_analysis",
}


class AgentCapability(BaseModel, frozen=True):
    name: str = Field(min_length=1)


class Agent(BaseModel):
    agent_id: str = Field(default_factory=uid, min_length=1)
    agent_name: str = Field(min_length=1)
    agent_type: str = "demo"
    description: str = ""
    capabilities: tuple[AgentCapability, ...] = Field(min_length=1)
    supported_operations: tuple[str, ...] = ()
    status: AgentStatus = AgentStatus.REGISTERED
    current_task_id: str | None = None
    parent_agent_id: str | None = None
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class AgentAssignment(BaseModel, frozen=True):
    execution_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)


class AgentRegistry:
    def __init__(self, event, max_agents=32, max_depth=3, max_children=5):
        self.event = event
        self.limits = max_agents, max_depth, max_children
        self.agents = {}

    def register_agent(self, agent: Agent):
        count, depth, children = self.limits
        if agent.agent_id in self.agents or len(self.agents) >= count:
            raise ValueError("Duplicate agent or registry full")
        if agent.status != AgentStatus.REGISTERED or agent.current_task_id:
            raise ValueError("Expected an unassigned registration")
        parent = agent.parent_agent_id
        if (
            parent
            and sum(a.parent_agent_id == parent for a in self.list_agents()) >= children
        ):
            raise ValueError("Subagent limit reached")
        while parent is not None:
            if parent not in self.agents or depth <= 0:
                raise ValueError("Invalid parent or depth")
            parent = self.agents[parent].parent_agent_id
            depth -= 1
        self.agents[agent.agent_id] = agent.model_copy()
        self.event("Agent registered", agent_id=agent.agent_id)
        self.update_agent_status(agent.agent_id, AgentStatus.IDLE)
        return agent.agent_id

    def unregister_agent(self, key):
        if self.agents[key].current_task_id or any(
            a.parent_agent_id == key for a in self.list_agents()
        ):
            raise ValueError("Agent in use")
        self.update_agent_status(key, AgentStatus.TERMINATED)
        del self.agents[key]

    def get_agent(self, key):
        return self.agents[key].model_copy()

    def list_agents(self):
        return [self.get_agent(k) for k in self.agents]

    def find_agents_by_capability(self, caps):
        required = {caps} if isinstance(caps, str) else set(caps)
        return [
            a
            for a in self.list_agents()
            if required <= {c.name for c in a.capabilities}
        ]

    def get_available_agents(self, caps=()):
        return [
            a
            for a in self.find_agents_by_capability(caps)
            if a.status == AgentStatus.IDLE
        ]

    def update_agent_status(self, key, status, task_id=None):
        a = self.agents[key]
        status = AgentStatus(status)
        if status.name not in AGENT_FLOW.get(a.status.name, []):
            raise ValueError("Invalid agent transition")
        if status == AgentStatus.ASSIGNED:
            if not task_id or any(
                other.current_task_id == task_id for other in self.agents.values()
            ):
                raise ValueError("Missing or duplicate assignment")
            a.current_task_id = task_id
        if status == AgentStatus.IDLE:
            a.current_task_id = None
        a.status = status
        a.updated_at = now()
        self.event(
            "Agent status changed",
            agent_id=key,
            task_id=a.current_task_id,
            status=status.name,
        )

    def assign(self, execution_id, task):
        available = self.get_available_agents(task.required_capabilities)
        if not available:
            return None
        agent = min(available, key=lambda a: len(a.capabilities))
        assignment = AgentAssignment(
            execution_id=execution_id, task_id=task.task_id, agent_id=agent.agent_id
        )
        self.update_agent_status(agent.agent_id, AgentStatus.ASSIGNED, task.task_id)
        return assignment


class AgentMessage(BaseModel, frozen=True):
    message_id: str = Field(default_factory=uid)
    conversation_id: str = Field(min_length=1)
    execution_id: str
    sender_agent_id: str
    receiver_agent_id: str
    parent_agent_id: str | None = None
    task_id: str
    message_type: MessageType
    content: str
    timestamp: datetime = Field(default_factory=now)
    status: str = "SENT"


class MessageBus:
    """One bus per execution. Only explicitly subscribed task participants share mail."""

    def __init__(self, execution_id, registry, event):
        self.execution_id = execution_id
        self.registry = registry
        self.event = event
        self.controller = Agent(
            agent_name="Workflow controller",
            capabilities=[AgentCapability(name="dispatch")],
        )
        self.channels = {}
        self.history = {}

    def participant(self, key):
        return (
            self.controller
            if key == self.controller.agent_id
            else self.registry.get_agent(key)
        )

    def subscribe(self, key, task_id):
        self.participant(key)
        self.channels.setdefault((key, task_id), asyncio.Queue(maxsize=64))

    def unsubscribe(self, key, task_id):
        self.channels.pop((key, task_id))

    async def send_message(self, m: AgentMessage):
        if (
            m.execution_id != self.execution_id
            or m.message_id in self.history
            or (m.sender_agent_id, m.task_id) not in self.channels
            or (m.receiver_agent_id, m.task_id) not in self.channels
        ):
            raise ValueError("Invalid message route or duplicate")
        sender = self.participant(m.sender_agent_id)
        receiver = self.participant(m.receiver_agent_id)
        if m.parent_agent_id and m.parent_agent_id not in (
            sender.parent_agent_id,
            receiver.parent_agent_id,
        ):
            raise ValueError("Invalid parent")
        self.channels[m.receiver_agent_id, m.task_id].put_nowait(m)
        self.history[m.message_id] = m
        self.event(
            "Message sent",
            task_id=m.task_id,
            agent_id=m.sender_agent_id,
            status=m.message_type,
        )

    async def receive_message(self, key, task_id, timeout=1):
        self.participant(key)
        m = await asyncio.wait_for(self.channels[key, task_id].get(), timeout)
        received = m.model_copy(update={"status": "RECEIVED"})
        self.history[m.message_id] = received
        self.event(
            "Message received", task_id=task_id, agent_id=key, status=m.message_type
        )
        return received

    async def broadcast_message(self, m):
        for key, task in self.channels:
            if task == m.task_id and key != m.sender_agent_id:
                await self.send_message(
                    m.model_copy(update={"receiver_agent_id": key, "message_id": uid()})
                )

    def get_message_history(self, key):
        return [
            m
            for m in self.history.values()
            if key in (m.sender_agent_id, m.receiver_agent_id)
        ]
