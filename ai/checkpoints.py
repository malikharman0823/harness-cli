"""Persist lifecycle events and references to native LangGraph checkpoints."""

import json
from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field

from ai.agents import AGENT_FLOW, now
from ai.memory import sanitize
from ai.processes import TRANSITIONS
from ai.storage import Conflict


class Transition(BaseModel):
    execution_id: str
    entity_type: Literal["request", "workflow", "task", "agent", "process"]
    entity_id: str
    previous_status: str | None
    new_status: str
    timestamp: datetime = Field(default_factory=now)
    reason: str
    metadata: dict = Field(default_factory=dict)


class Checkpoint(BaseModel):
    checkpoint_id: str
    thread_id: str
    request_id: str
    execution_id: str
    workflow_id: str
    checkpoint_timestamp: datetime
    checkpoint_status: str
    state_version: int
    metadata: dict


def transitions(kind):
    from ai.orchestrator import FLOW, TASK_FLOW

    if kind == "request":
        return {
            "RECEIVED": {"ANALYZED", "REJECTED"},
            "ANALYZED": {"ACCEPTED", "REJECTED"},
            "ACCEPTED": {"COMPLETED", "REJECTED"},
        }
    if kind == "process":
        return TRANSITIONS
    if kind == "agent":
        return AGENT_FLOW
    rules = FLOW if kind == "workflow" else TASK_FLOW
    return {
        k: v | {"FAILED", "CANCELLED"} | ({"BLOCKED"} if kind == "task" else set())
        for k, v in rules.items()
    }


class StateManager:
    def __init__(self, store):
        self.store = store

    async def get_execution_state(self, execution_id):
        return await self.store.rows("execution_states", execution_id=execution_id)

    async def history(self, execution_id):
        return await self.store.rows("state_transitions", execution_id=execution_id)

    async def update_execution_state(
        self,
        execution_id,
        kind,
        key,
        status,
        reason,
        *,
        expected=None,
        metadata=None,
        timestamp=None,
    ):
        record = json.dumps([execution_id, kind, key])
        rows = await self.store.rows("execution_states", record)
        old = rows[0] if rows else {}
        previous = old.get("status")
        version = old.get("version", 0)
        if expected is not None and expected != version:
            raise Conflict("Stale state")
        initial = {
            "request": "RECEIVED",
            "workflow": "INITIALIZED",
            "task": "CREATED",
            "agent": "REGISTERED",
            "process": "CREATED",
        }
        allowed = transitions(kind).get(previous, ()) if old else {initial[kind]}
        if status not in allowed:
            raise ValueError(f"Invalid {kind} transition {previous} -> {status}")
        event = Transition(
            execution_id=execution_id,
            entity_type=kind,
            entity_id=key,
            previous_status=previous,
            new_status=status,
            reason=reason,
            metadata=sanitize(metadata or {}),
            timestamp=timestamp or now(),
        ).model_dump(mode="json")
        return await self.store.write(
            "execution_states",
            record,
            event | {"status": status},
            version,
            transition=event,
        )

    async def inspect(self, execution_id, age=3600):
        rows = await self.get_execution_state(execution_id)
        history = await self.history(execution_id)
        issues = []
        for row in rows:
            events = [
                e
                for e in history
                if (e["entity_type"], e["entity_id"])
                == (row["entity_type"], row["entity_id"])
            ]
            if (
                len(events) != row["version"]
                or events[-1]["new_status"] != row["status"]
            ):
                issues.append("inconsistent")
            if row["status"] in {
                "WAITING",
                "RUNNING",
                "STARTING",
                "ASSIGNED",
            } and datetime.fromisoformat(row["timestamp"]) < now() - timedelta(
                seconds=age
            ):
                issues.append("stale")
        return issues

    def config(self, key):
        return {
            "configurable": {"thread_id": json.dumps([*self.store.scope, key])},
            "recursion_limit": 1024,
        }

    async def save_checkpoint(self, run, graph):
        snap = await graph.aget_state(self.config(run.id))
        cfg = snap.config["configurable"]
        plan = run.state.plan
        data = Checkpoint(
            checkpoint_id=cfg["checkpoint_id"],
            thread_id=cfg["thread_id"],
            request_id=run.state.request_id,
            execution_id=run.id,
            workflow_id=plan.plan_id if plan else run.id,
            checkpoint_timestamp=snap.created_at,
            checkpoint_status=run.state.status,
            state_version=snap.metadata["step"],
            metadata={
                "next": list(snap.next),
                "demo": run.safe_demo,
                "completed": [
                    k for k, t in run.state.tasks.items() if t.status == "COMPLETED"
                ],
            },
        )
        row = data.model_dump(mode="json")
        if not await self.store.rows("workflow_checkpoints", data.checkpoint_id):
            await self.store.write("workflow_checkpoints", data.checkpoint_id, row)
        return data

    async def checkpoints(self, key=None):
        rows = await self.store.rows(
            "workflow_checkpoints", **({"execution_id": key} if key else {})
        )
        return sorted(
            [Checkpoint.model_validate(r) for r in rows],
            key=lambda c: c.checkpoint_timestamp,
            reverse=True,
        )

    async def claim(self, checkpoint_id):
        row = await self.store.get("workflow_checkpoints", checkpoint_id)
        if row.get("claimed"):
            raise Conflict("Already resumed")
        await self.store.write(
            "workflow_checkpoints",
            checkpoint_id,
            row | {"claimed": True},
            row["version"],
        )

    async def recover(self, key):
        records = await self.checkpoints(key)
        if not records:
            raise ValueError("No checkpoint")
        cp = records[0]
        if (await self.store.get("workflow_checkpoints", cp.checkpoint_id)).get(
            "claimed"
        ):
            raise Conflict("Checkpoint already claimed")
        cfg = self.config(key)
        saved = await self.store.saver.aget_tuple(cfg)
        if (
            not saved
            or saved.config["configurable"]["checkpoint_id"] != cp.checkpoint_id
            or cp.thread_id != cfg["configurable"]["thread_id"]
            or cp.metadata["next"] != ["monitor"]
            or not cp.metadata["demo"]
            or cp.checkpoint_status not in ("RUNNING", "READY")
        ):
            raise ValueError("No verified demo continuation")
        values = saved.checkpoint["channel_values"]
        snapshot = values["snapshot"]
        plan = snapshot["plan"]
        if (
            values["execution_id"] != key
            or not values["demo"]
            or snapshot["execution_id"] != key
            or snapshot["request_id"] != cp.request_id
            or snapshot["status"] != cp.checkpoint_status
            or plan["plan_id"] != cp.workflow_id
            or saved.metadata["step"] != cp.state_version
            or values["route"] != "monitor"
            or any(t["requires_approval"] for t in plan["tasks"])
            or any(
                t["status"] not in {"PLANNED", "QUEUED", "WAITING", "COMPLETED"}
                for t in snapshot["tasks"].values()
            )
        ):
            raise ValueError("Invalid checkpoint identity")
        rows = await self.get_execution_state(key)
        tasks = {
            r["entity_id"]: r["status"] for r in rows if r["entity_type"] == "task"
        }
        if (
            "inconsistent" in await self.inspect(key)
            or not tasks
            or tasks != {k: t["status"] for k, t in values["snapshot"]["tasks"].items()}
            or not any(
                r["entity_type"] == "workflow" and r["status"] == cp.checkpoint_status
                for r in rows
            )
            or any(
                r["entity_type"] == "process" and r["status"] in TRANSITIONS
                for r in rows
            )
            or any(
                p["process_type"] != "asyncio"
                or p["operating_system_pid"] is not None
                or p["status"] in TRANSITIONS
                for p in values["processes"]
            )
        ):
            raise ValueError("Unverified processes or inconsistent task state")
        return {**values, "checkpoint_id": cp.checkpoint_id}
