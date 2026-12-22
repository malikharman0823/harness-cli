"""Track logical executions separately from OS identifiers."""

import asyncio
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, computed_field

from ai.agents import now
from ai.planner import uid


class ProcessStatus(StrEnum):
    CREATED = "CREATED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    WAITING = "WAITING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    TERMINATED = "TERMINATED"


TRANSITIONS = {
    "CREATED": {"STARTING", "STOPPING"},
    "STARTING": {"RUNNING", "FAILED", "STOPPING"},
    "RUNNING": {"WAITING", "COMPLETED", "FAILED", "STOPPING"},
    "WAITING": {"RUNNING", "FAILED", "STOPPING"},
    "STOPPING": {"STOPPED", "TERMINATED"},
}


class Process(BaseModel):
    process_id: str = Field(default_factory=uid, min_length=1)
    execution_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    parent_process_id: str | None = None
    operating_system_pid: int | None = Field(default=None, gt=0)
    process_type: Literal["logical", "asyncio", "os", "terminal", "container"] = (
        "asyncio"
    )
    status: ProcessStatus = ProcessStatus.CREATED
    start_time: datetime | None = None
    end_time: datetime | None = None
    exit_code: int | None = None
    error: str | None = None
    metadata: dict = Field(default_factory=dict)

    @computed_field
    @property
    def duration(self) -> float:
        return (
            ((self.end_time or now()) - self.start_time).total_seconds()
            if self.start_time
            else 0
        )


class ProcessManager:
    def __init__(self, execution_id, event):
        self.execution_id = execution_id
        self.event = event
        self.records = {}
        self.workers = {}

    def register_process(self, p: Process):
        if (
            p.process_id in self.records
            or p.execution_id != self.execution_id
            or p.status != "CREATED"
            or (
                p.parent_process_id is not None
                and p.parent_process_id not in self.records
            )
        ):
            raise ValueError("Invalid process or parent")
        self.records[p.process_id] = p.model_copy(deep=True)
        self.event(
            "Process registered",
            process_id=p.process_id,
            task_id=p.task_id,
            agent_id=p.agent_id,
        )
        return p.process_id

    def get_process(self, key):
        return self.records[key].model_copy(deep=True)

    def list_processes(self):
        return [self.get_process(k) for k in self.records]

    def get_active_processes(self):
        return [p for p in self.list_processes() if p.status in TRANSITIONS]

    def get_process_tree(self, parent=None):
        return {
            p.process_id: self.get_process_tree(p.process_id)
            for p in self.records.values()
            if p.parent_process_id == parent
        }

    def update_process_status(self, key, status, error=None, exit_code=None):
        p = self.records[key]
        status = ProcessStatus(status)
        if status not in TRANSITIONS.get(p.status, ()):
            raise ValueError("Invalid process transition")
        p.status = status
        if status == "STARTING":
            p.start_time = now()
        if status not in TRANSITIONS:
            p.end_time = now()
            p.exit_code = exit_code
            p.error = error
        self.event(
            "Process " + status.lower(),
            process_id=key,
            task_id=p.task_id,
            agent_id=p.agent_id,
            status=status,
            duration_ms=p.duration * 1000,
        )

    async def monitor_process(self, key, run, task):
        self.update_process_status(key, "STARTING")
        self.update_process_status(key, "RUNNING")
        self.workers[key] = asyncio.current_task()
        try:
            result = await run(task)
        except asyncio.CancelledError:
            self.update_process_status(key, "STOPPING")
            self.update_process_status(key, "STOPPED")
            raise
        except Exception as exc:
            self.update_process_status(
                key, "FAILED", error=type(exc).__name__, exit_code=1
            )
            raise
        else:
            self.update_process_status(key, "COMPLETED", exit_code=0)
            return result
        finally:
            self.workers.pop(key, None)

    def terminate_process(self, key):
        p = self.records[key]
        if (
            p.process_type != "asyncio"
            or p.operating_system_pid
            or key not in self.workers
        ):
            return False
        return self.workers[key].cancel()
