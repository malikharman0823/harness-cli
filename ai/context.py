"""Task-scoped selection, extractive compression and conversation interfaces."""

import re
from datetime import datetime

from pydantic import BaseModel, Field

from ai.agents import now
from ai.checkpoints import StateManager
from ai.memory import MemoryManager, clean, sanitize, terms
from ai.planner import uid
from ai.storage import Store
from shared.token_utils import estimate_tokens

CRITICAL = re.compile(
    r"\b(must|never|do not|don't|avoid|require[ds]?|only|cannot|pending|unresolved|decision|error|failed|security|important)\b|[\w/-]+\.\w{1,8}\b|[/\\][\w-]+[/\\]",
    re.I,
)


class ContextPackage(BaseModel):
    context_id: str = Field(default_factory=uid)
    session_id: str
    request_id: str
    execution_id: str
    task_id: str
    agent_id: str
    current_request: str
    relevant_history: list[str] = Field(default_factory=list)
    project_context: dict = Field(default_factory=dict)
    task_context: dict
    relevant_memories: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    previous_results: dict = Field(default_factory=dict)
    available_references: list[str] = Field(default_factory=list)
    context_token_estimate: int = 0
    context_creation_timestamp: datetime = Field(default_factory=now)
    compressed: bool = False

    def tokens(self):
        return estimate_tokens(self.model_dump_json(exclude={"context_token_estimate"}))


def protected(text):
    return [
        line for line in re.split(r"\n|(?<=[.!?])\s+", text) if CRITICAL.search(line)
    ]


class ContextEngine(MemoryManager):
    def __init__(self, store=None, embeddings=None, *, budget=4096, gateway=None):
        super().__init__(store or Store(), embeddings)
        self.states = StateManager(self.store)
        self.budget = budget
        self.gateway = gateway
        self.packages = {}

    async def get_execution_state(self, key):
        return await self.states.get_execution_state(key)

    async def update_execution_state(self, *args, **kwargs):
        return await self.states.update_execution_state(*args, **kwargs)

    async def resume_execution(self, orchestrator, key):
        if orchestrator.context is not self:
            raise PermissionError("Wrong context")
        return await orchestrator.resume_execution(key)

    async def save_checkpoint(self, run, graph):
        return await self.states.save_checkpoint(run, graph)

    def retrieve_context(self, key, agent_id):
        package = self.packages[key]
        if package.agent_id != agent_id:
            raise PermissionError("Not the assigned agent")
        return package.model_copy(deep=True)

    def update_context(self, package, agent_id, **fields):
        current = self.retrieve_context(package.context_id, agent_id)
        if fields.keys() - {"task_context", "previous_results", "project_context"}:
            raise ValueError("Protected context field")
        for field, value in fields.items():
            getattr(current, field).update(sanitize(value))
        return self.compress_context(current)

    def compress_context(self, p):
        p = p.model_copy(deep=True)
        while p.tokens() > self.budget:
            p.compressed = True
            if p.relevant_history:
                p.relevant_history.pop()
            elif p.relevant_memories:
                p.relevant_memories.pop()
            else:
                raise ValueError(
                    "Critical context exceeds token budget. Split the task."
                )
        p.context_token_estimate = p.tokens()
        self.packages[p.context_id] = p.model_copy(deep=True)
        return p

    async def summarize(self, messages, query, *, use_model=False):
        """First summarize chunks, then combine them. Original records remain addressable."""
        chunks = []
        for i in range(0, len(messages), 6):
            group = messages[i : i + 6]
            lines = [
                line for m in group for line in re.split(r"\n|(?<=[.!?])\s+", m.content)
            ]
            lines.sort(key=lambda line: len(terms(line) & terms(query)), reverse=True)
            chunks.append(" ".join(lines[:2])[:400])
        text = "\n".join(chunks)[:1600]
        if use_model and self.gateway and text:
            response = await self.gateway.invoke_model(
                "Summarize evidence for " + clean(query) + "\n" + clean(text)
            )
            text = clean(response.content or text)
        return text

    async def build_context(
        self,
        *,
        session_id,
        request_id,
        execution_id,
        task,
        agent_id,
        prompt="",
        constraints=(),
        project=None,
        results=None,
        messages=(),
        errors=(),
        status="ASSIGNED",
        files=(),
    ):
        history = await self.get_conversation_history(session_id)
        query = task.description + " " + " ".join(task.required_capabilities)
        words = terms(query)
        p = ContextPackage(
            session_id=session_id,
            request_id=request_id,
            execution_id=execution_id,
            task_id=task.task_id,
            agent_id=agent_id,
            current_request=clean(prompt or task.description),
            task_context=sanitize(
                {
                    "description": task.description,
                    "dependencies": task.dependencies,
                    "messages": list(messages),
                    "errors": list(errors),
                    "status": status,
                }
            ),
            project_context=sanitize(project or {}),
            constraints=[clean(x) for x in constraints],
            previous_results=sanitize(
                {k: v for k, v in (results or {}).items() if k in task.dependencies}
            ),
            available_references=[request_id, *[clean(f) for f in files]],
        )
        if p.tokens() > self.budget and prompt:
            p.constraints.extend(protected(p.current_request))
            p.current_request = clean(task.description)
            p.compressed = True
        seen = {p.current_request}
        ranked = []
        for i, m in enumerate(reversed(history)):
            if m.content in seen or m.request_id == request_id:
                continue
            seen.add(m.content)
            critical = protected(m.content)
            if m.role == "SYSTEM" or m.metadata.get("important"):
                critical = [m.content]
            if critical:
                p.constraints.extend(critical)
                p.available_references.append(m.message_id)
            relevance = len(words & terms(m.content))
            if relevance:
                ranked.append((relevance + 1 / (1 + i), m))
        ranked.sort(key=lambda item: -item[0])
        memories = await self.search_memory(query, session_id, execution_id)
        for m in memories:
            if m.content in seen:
                continue
            seen.add(m.content)
            p.available_references.append(m.memory_id)
            p.constraints.extend(
                [m.content] if m.importance >= 0.9 else protected(m.content)
            )
            p.relevant_memories.append(m.summary or m.content)
        for _, m in ranked[:6]:
            p.available_references.append(m.message_id)
            p.relevant_history.append(
                m.content if len(m.content) < 800 else await self.summarize([m], query)
            )
            p.compressed |= len(m.content) >= 800
        older = [m for _, m in ranked[6:]]
        if older:
            p.compressed = True
            p.relevant_history.append(await self.summarize(older, query))
            p.available_references.extend(m.message_id for m in older)
        p.constraints = list(dict.fromkeys(p.constraints))
        p.available_references = list(dict.fromkeys(p.available_references))
        return self.compress_context(p)
