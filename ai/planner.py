"""Turn Stage 1 operations into a validated, immutable dependency graph."""

from graphlib import TopologicalSorter
from uuid import uuid4

from pydantic import BaseModel, Field, computed_field, model_validator

from ai.models import AnalysisResponse, AnalysisStatus, ComplexityLevel, Operation


def uid():
    return str(uuid4())


WRITE = {"CREATE", "UPDATE", "DELETE", "EXECUTE", "INSTALL", "CONFIGURE", "MIXED"}
WRITE_CAPABILITIES = {
    "file_write",
    "file_delete",
    "code_edit",
    "code_write",
    "configuration",
    "terminal",
    "shell_execution",
    "command_execution",
    "installation",
    "dependency_management",
    "test_execution",
}
DEFAULTS = {
    "READ": "file_read",
    "CREATE": "coding",
    "UPDATE": "coding",
    "DELETE": "file_write",
    "EXECUTE": "terminal",
    "INSTALL": "dependency_management",
    "CONFIGURE": "configuration",
    "DEBUG": "debugging",
    "REVIEW": "code_review",
    "RESEARCH": "research",
}


class PlannedTask(BaseModel, frozen=True):
    task_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    priority: int = Field(default=1, ge=1)
    dependencies: tuple[str, ...] = ()
    required_capabilities: tuple[str, ...] = Field(min_length=1)
    requires_approval: bool = False
    estimated_complexity: ComplexityLevel = ComplexityLevel.SIMPLE


class TaskDependency(BaseModel, frozen=True):
    task_id: str
    prerequisite: str


class ExecutionPlan(BaseModel, frozen=True):
    plan_id: str = Field(default_factory=uid)
    request_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    plan_description: str
    tasks: tuple[PlannedTask, ...] = Field(min_length=1, max_length=256)
    estimated_complexity: ComplexityLevel
    planning_status: str = "READY"

    @model_validator(mode="after")
    def validate_graph(self):
        ids = {t.task_id for t in self.tasks}
        if len(ids) != len(self.tasks):
            raise ValueError("Duplicate task ID")
        for t in self.tasks:
            if not t.task_id.strip() or set(t.dependencies) - ids:
                raise ValueError("Invalid task ID or missing dependency")
            if len(set(t.dependencies)) != len(t.dependencies):
                raise ValueError("Duplicate dependency")
        self.parallel_groups  # TopologicalSorter rejects cycles.
        return self

    @computed_field
    @property
    def dependencies(self) -> list[TaskDependency]:
        return [
            TaskDependency(task_id=t.task_id, prerequisite=d)
            for t in self.tasks
            for d in t.dependencies
        ]

    @computed_field
    @property
    def parallel_groups(self) -> list[list[str]]:
        graph = TopologicalSorter({t.task_id: t.dependencies for t in self.tasks})
        graph.prepare()
        groups = []
        while graph.is_active():
            group = list(graph.get_ready())
            groups.append(group)
            graph.done(*group)
        return groups

    @computed_field
    @property
    def execution_order(self) -> list[str]:
        return [key for group in self.parallel_groups for key in group]

    @computed_field
    @property
    def required_capabilities(self) -> list[str]:
        return sorted({c for t in self.tasks for c in t.required_capabilities})

    @computed_field
    @property
    def approval_requirements(self) -> list[str]:
        return [t.task_id for t in self.tasks if t.requires_approval]


def create_plan(response: AnalysisResponse) -> ExecutionPlan:
    a = response.analysis
    if not response.success or response.status != AnalysisStatus.COMPLETED or not a:
        raise ValueError("A completed analysis is required")
    ops = a.operations or [
        Operation(
            operation_id="intent",
            action=a.intent.primary_intent,
            description=a.recommended_next_action,
            target="request",
        )
    ]
    if len(ops) > 256:
        raise ValueError("Too many operations")
    tasks = []
    last_target = {}
    ids = {op.operation_id for op in ops}
    graph = {op.operation_id: tuple(op.dependencies) for op in ops}
    # Never infer an edge that reverses an explicit dependency chain.
    order = {key: i for i, key in enumerate(TopologicalSorter(graph).static_order())}
    complex_request = a.complexity.level in {"COMPLEX", "HIGHLY_COMPLEX"}
    for op in ops:
        action = op.action.value
        approval = op.requires_approval or op.modifies_environment or action in WRITE
        caps = tuple(c.strip().lower() for c in op.required_capabilities)
        deps = tuple(op.dependencies)
        target = op.target.strip().casefold()
        approval = approval or bool(WRITE_CAPABILITIES.intersection(caps))
        if (
            not deps
            and target
            and target in last_target
            and order[last_target[target]] < order[op.operation_id]
        ):
            deps = (last_target[target],)
        last_target[target] = op.operation_id
        if complex_request and (approval or len(ops) == 1):
            key = f"inspect-{op.operation_id}"
            if key in ids or any(key in other.dependencies for other in ops):
                raise ValueError("Reserved inspection ID")
            tasks.append(
                PlannedTask(
                    task_id=key,
                    description=f"Inspect {op.target} and constraints",
                    priority=op.priority,
                    dependencies=deps,
                    required_capabilities=("file_read",),
                )
            )
            deps = (key,)
        tasks.append(
            PlannedTask(
                task_id=op.operation_id,
                description=op.description,
                priority=op.priority,
                dependencies=deps,
                requires_approval=approval,
                required_capabilities=caps or (DEFAULTS.get(action, "llm_analysis"),),
                estimated_complexity=a.complexity.level,
            )
        )
    return ExecutionPlan(
        request_id=a.metadata.request_id,
        session_id=a.metadata.session_id,
        plan_description=a.intent.explanation,
        estimated_complexity=a.complexity.level,
        tasks=tasks,
    )
