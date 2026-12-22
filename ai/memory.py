"""Conversation records and opt-in reusable memory."""

import os
import re
from datetime import datetime, timedelta
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field

from ai.agents import now
from ai.planner import uid
from shared.token_utils import estimate_tokens

SECRET = re.compile(
    r"(?i)(?:bearer\s+|(?:api[_ -]?key|password|secret|access[_ -]?token|authorization)\s*['\"]?\s*[:=]|sk-[\w-]{8,}|postgres(?:ql)?://|-----BEGIN .*PRIVATE KEY|eyJ[\w-]+\.[\w-]+\.)"
)


def clean(text):
    keys = [
        v
        for k, v in os.environ.items()
        if v
        and len(v) >= 6
        and k.endswith(("_KEY", "_TOKEN", "_PASSWORD", "_SECRET", "_DSN"))
    ]
    if SECRET.search(text) or any(k in text for k in keys):
        return "[sensitive content omitted]"
    return text


def sanitize(value):
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items() if not SECRET.search(k + "=")}
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    return value


def terms(text):
    return set(re.findall(r"[\w.]+", text.casefold())) - {
        "a",
        "in",
        "and",
        "the",
        "to",
        "of",
        "for",
        "it",
        "is",
    }


class Conversation(BaseModel):
    conversation_id: str
    session_id: str
    title: str = "Harness session"
    status: Literal["active", "archived"] = "active"
    metadata: dict = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=now)


class Message(BaseModel):
    message_id: str = Field(default_factory=uid)
    conversation_id: str
    session_id: str
    request_id: str
    role: Literal["SYSTEM", "USER", "ASSISTANT", "AGENT", "TOOL"]
    content: str
    timestamp: datetime = Field(default_factory=now)
    token_estimate: int = Field(ge=0)
    actual_token_usage: dict = Field(default_factory=dict)
    metadata: dict = Field(default_factory=dict)


class Memory(BaseModel):
    memory_id: str = Field(default_factory=uid)
    memory_type: Literal["short", "long"]
    user_id: str
    project_id: str
    session_id: str = Field(min_length=1)
    source_request_id: str = Field(min_length=1)
    execution_id: str | None = None
    content: str = Field(min_length=1)
    summary: str = ""
    tags: list[str] = Field(default_factory=list)
    importance: float = Field(default=0.5, ge=0, le=1)
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)
    last_accessed_at: AwareDatetime | None = None
    expiration_at: AwareDatetime | None = None
    embedding_reference: str | None = None
    metadata: dict = Field(default_factory=dict)
    archived: bool = False


class MemoryManager:
    def __init__(self, store, embeddings=None):
        self.store = store
        self.embeddings = embeddings

    async def create_conversation(self, session_id, title="Harness session"):
        c = Conversation(
            conversation_id=session_id, session_id=session_id, title=clean(title)
        )
        await self.store.write("conversations", session_id, c.model_dump(mode="json"))
        return c

    async def get_conversation(self, key):
        return Conversation.model_validate(await self.store.get("conversations", key))

    async def conversations(self):
        return [
            Conversation.model_validate(c)
            for c in await self.store.rows("conversations")
        ]

    async def update_conversation(self, key, **changes):
        row = await self.store.get("conversations", key)
        if changes.keys() - {"title", "metadata", "status"}:
            raise ValueError("Invalid conversation field")
        c = Conversation.model_validate(row | sanitize(changes))
        await self.store.write(
            "conversations", key, c.model_dump(mode="json"), row["version"]
        )
        return c

    async def archive_conversation(self, key):
        return await self.update_conversation(key, status="archived")

    async def delete_conversation(self, key, *, confirm=False):
        if confirm is not True:
            raise PermissionError("Confirm conversation deletion")
        await self.store.delete("conversations", key)

    async def add_message(self, source, usage=None, **metadata):
        # SessionManager remains responsible for live CLI history and usage totals.
        key = source.session_id
        try:
            c = await self.get_conversation(key)
        except KeyError:
            c = await self.create_conversation(key)
        if c.status != "active":
            raise ValueError("Conversation archived")
        text = clean(source.content)
        msg = Message(
            message_id=source.message_id,
            session_id=key,
            conversation_id=key,
            request_id=source.request_id,
            role=source.role.upper(),
            content=text,
            timestamp=source.timestamp,
            token_estimate=estimate_tokens(text),
            actual_token_usage=sanitize(usage or {}),
            metadata=sanitize(metadata),
        )
        await self.store.write(
            "conversation_messages", msg.message_id, msg.model_dump(mode="json")
        )
        return msg

    async def get_conversation_history(self, key, query=""):
        rows = await self.store.rows("conversation_messages", conversation_id=key)
        return sorted(
            [
                Message.model_validate(m)
                for m in rows
                if query.casefold() in m["content"].casefold()
            ],
            key=lambda m: m.timestamp,
        )

    async def create_memory(
        self,
        content,
        *,
        session_id,
        source_request_id,
        memory_type="short",
        approved=False,
        **fields,
    ):
        if memory_type == "long" and approved is not True:
            raise PermissionError("Reusable memory requires approval")
        if memory_type == "short":
            fields.setdefault("expiration_at", now() + timedelta(hours=24))
        m = Memory(
            user_id=self.store.scope[0],
            project_id=self.store.scope[1],
            memory_type=memory_type,
            session_id=session_id,
            source_request_id=source_request_id,
            content=content,
            **fields,
        )
        return await self._save(m, 0)

    save_memory = create_memory

    async def _save(self, m, version):
        data = m.model_dump(mode="json")
        if sanitize(data) != data:
            raise ValueError("Sensitive content cannot be saved as memory")
        if m.memory_type == "short" and not m.expiration_at:
            raise ValueError("Temporary memories must expire")
        if self.embeddings and m.memory_type == "long" and not m.archived:
            vector = await self.embeddings.embed(m.content)
            m.embedding_reference = uid()
        else:
            m.embedding_reference = None
        await self.store.write(
            "memories", m.memory_id, m.model_dump(mode="json"), version
        )
        if m.embedding_reference:
            await self.store.write(
                "memory_embeddings",
                m.embedding_reference,
                dict(
                    id=m.embedding_reference,
                    memory_id=m.memory_id,
                    model=self.embeddings.collection,
                    vector=vector,
                ),
            )
        return m

    async def update_memory(self, key, **changes):
        if changes.keys() - {
            "content",
            "summary",
            "tags",
            "importance",
            "expiration_at",
            "archived",
            "metadata",
        }:
            raise ValueError("Immutable memory field")
        row = await self.store.get("memories", key)
        m = Memory.model_validate(row | changes | {"updated_at": now()})
        saved = await self._save(m, row["version"])
        if row["embedding_reference"]:
            await self.store.delete("memory_embeddings", row["embedding_reference"])
        return saved

    async def delete_memory(self, key, *, confirm=False):
        if confirm is not True:
            raise PermissionError("Confirm memory deletion")
        await self.store.delete("memories", key)

    async def archive_memory(self, key):
        return await self.update_memory(key, archived=True)

    async def update_importance(self, key, importance):
        return await self.update_memory(key, importance=importance)

    async def list_memories(
        self,
        session_id=None,
        execution_id=None,
        *,
        memory_type=None,
        tags=(),
        importance=0,
    ):
        result = []
        for row in await self.store.rows("memories", archived=False):
            m = Memory.model_validate(row)
            if (m.user_id, m.project_id) != self.store.scope or (
                m.expiration_at and m.expiration_at <= now()
            ):
                continue
            if m.memory_type == "short" and (
                m.session_id != session_id
                or (m.execution_id and m.execution_id != execution_id)
            ):
                continue
            if (
                (not memory_type or memory_type == m.memory_type)
                and set(tags) <= set(m.tags)
                and m.importance >= importance
            ):
                result.append(m)
        return result

    async def retrieve_memory(self, key, **scope):
        for m in await self.list_memories(**scope):
            if m.memory_id == key:
                row = await self.store.get("memories", key)
                if Memory.model_validate(row) != m:
                    raise ValueError("Concurrent memory update")
                m.last_accessed_at = now()
                await self.store.write(
                    "memories", key, m.model_dump(mode="json"), row["version"]
                )
                return m
        raise KeyError(key)

    async def search_memory(
        self, query, session_id=None, execution_id=None, limit=6, **filters
    ):
        candidates = await self.list_memories(session_id, execution_id, **filters)
        scores = {}
        if self.embeddings and any(m.embedding_reference for m in candidates):
            scores = await self.store.similarities(
                self.embeddings.collection, await self.embeddings.embed(clean(query))
            )
        ranked = []
        words = terms(query)
        for m in candidates:
            overlap = words & terms(" ".join([m.content, m.summary, *m.tags]))
            similarity = scores.get(m.embedding_reference, 0)
            if not overlap and similarity < 0.35:
                continue
            age = (now() - m.updated_at).total_seconds() / 86400
            score = (
                similarity
                + len(overlap) / max(1, len(words))
                + 0.3 * m.importance
                + 0.1 / (1 + max(0, age))
            )
            ranked.append((score, m))
        return [m for _, m in sorted(ranked, key=lambda pair: -pair[0])[:limit]]
