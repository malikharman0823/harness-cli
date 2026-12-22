"""Scoped JSON records with optimistic writes. Native LangGraph storage is separate."""

import asyncio
import json
import math
import os
from copy import deepcopy
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

TABLES = {
    "verification_runs",
    "verification_findings",
    "test_runs",
    "code_reviews",
    "security_decisions",
    "recovery_attempts",
    "conversations",
    "conversation_messages",
    "memories",
    "memory_embeddings",
    "execution_states",
    "state_transitions",
    "workflow_checkpoints",
    "tool_definitions",
    "tool_executions",
    "tool_approvals",
    "execution_artifacts",
    "sandboxes",
    "managed_servers",
}


class Conflict(ValueError):
    """An update was based on a stale record."""


class Store:
    def __init__(self, user="local", project="default", *, data=None):
        if not user or not project:
            raise ValueError("Missing scope")
        self.scope = (user, project)
        self.data = {} if data is None else data
        self.saver = InMemorySaver()
        self.conn = None
        self.lock = asyncio.Lock()

    @classmethod
    async def connect(cls, dsn):
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg import AsyncConnection, sql
        from psycopg.rows import dict_row

        conn = await AsyncConnection.connect(
            dsn,
            autocommit=True,
            prepare_threshold=None,
            row_factory=dict_row,
            connect_timeout=10,
        )
        try:
            row = await (
                await conn.execute("""select user_id,project_id,current_user as login
                from harness.memberships where login=current_user and not exists
                (select from pg_roles where rolname=current_user and (rolsuper or rolbypassrls))""")
            ).fetchone()
            if not row:
                raise PermissionError("Dedicated Harness database login required")
            await conn.execute(
                sql.SQL("set search_path to {}, extensions").format(
                    sql.Identifier(row["login"])
                )
            )
            if (await (await conn.execute("select current_schema as name")).fetchone())[
                "name"
            ] != row["login"]:
                raise PermissionError("Private checkpoint schema missing")
            store = cls(str(row["user_id"]), str(row["project_id"]))
            store.conn = conn
            store.saver = AsyncPostgresSaver(conn)
            await store.saver.setup()
            return store
        except BaseException:
            await conn.close()
            raise

    async def close(self):
        if self.conn:
            await self.conn.close()

    async def rows(self, table, key=None, **filters):
        if table not in TABLES:
            raise ValueError("Unknown table")
        if not self.conn:
            return [
                deepcopy(row)
                for (scope, t, k), row in self.data.items()
                if scope == self.scope
                and t == table
                and (key is None or k == key)
                and all(row.get(f) == v for f, v in filters.items())
            ]
        query = f"select data from harness.{table} where user_id=%s and project_id=%s and data @> %s::jsonb"
        args = [*self.scope, json.dumps(filters)]
        if key is not None:
            query += " and id=%s"
            args.append(key)
        async with self.lock:
            result = await self.conn.execute(query + " order by created_at,id", args)
            return [r["data"] for r in await result.fetchall()]

    async def get(self, table, key):
        rows = await self.rows(table, key)
        if not rows:
            raise KeyError(key)
        return rows[0]

    async def write(self, table, key, value, expected=0, *, transition=None):
        if table not in TABLES or not key:
            raise ValueError("Invalid record")
        row = {**value, "version": expected + 1}
        if not self.conn:
            index = (self.scope, table, key)
            if self.data.get(index, {}).get("version", 0) != expected:
                raise Conflict(key)
            self.data[index] = deepcopy(row)
            if transition:
                self.data[self.scope, "state_transitions", str(uuid4())] = deepcopy(
                    transition
                )
            return row
        async with self.lock, self.conn.transaction():
            if expected:
                cur = await self.conn.execute(
                    f"""update harness.{table} set data=%s,updated_at=now()
                    where user_id=%s and project_id=%s and id=%s and (data->>'version')::int=%s""",
                    (json.dumps(row), *self.scope, key, expected),
                )
            else:
                cur = await self.conn.execute(
                    f"""insert into harness.{table}(user_id,project_id,id,data)
                    values(%s,%s,%s,%s) on conflict do nothing""",
                    (*self.scope, key, json.dumps(row)),
                )
            if cur.rowcount != 1:
                raise Conflict(key)
            if transition:
                await self.conn.execute(
                    "insert into harness.state_transitions(user_id,project_id,id,data) values(%s,%s,%s,%s)",
                    (*self.scope, str(uuid4()), json.dumps(transition)),
                )
        return row

    async def delete(self, table, key):
        if table not in TABLES:
            raise ValueError("Unknown table")
        if self.conn:
            async with self.lock:
                await self.conn.execute(
                    f"delete from harness.{table} where user_id=%s and project_id=%s and id=%s",
                    (*self.scope, key),
                )
        else:
            self.data.pop((self.scope, table, key), None)
            for index, row in list(self.data.items()):
                if index[0] != self.scope:
                    continue
                if (
                    table == "conversations"
                    and index[1] == "conversation_messages"
                    and row["conversation_id"] == key
                    or table == "memories"
                    and index[1] == "memory_embeddings"
                    and row["memory_id"] == key
                ):
                    del self.data[index]

    async def similarities(self, model, vector):
        if not self.conn:
            return {
                r["id"]: sum(x * y for x, y in zip(vector, r["vector"], strict=True))
                for r in await self.rows("memory_embeddings", model=model)
            }
        async with self.lock:
            result = await self.conn.execute(
                """select id,1-(embedding <=> %s::vector) as score
                from harness.memory_embeddings where user_id=%s and project_id=%s and data->>'model'=%s
                order by score desc limit 100""",
                (json.dumps(vector), *self.scope, model),
            )
            return {r["id"]: r["score"] for r in await result.fetchall()}


class Embeddings:
    """Model, revision and dimensionality form an indivisible collection key."""

    def __init__(self, provider, model, version, dimensions=1536):
        self.provider = provider
        self.collection = f"{model}:{version}:{dimensions}"
        self.dimensions = dimensions

    @classmethod
    def configured(cls):
        if not os.getenv("HARNESS_EMBEDDING_KEY"):
            return None
        from langchain_openai import OpenAIEmbeddings

        model = os.getenv("HARNESS_EMBEDDING_MODEL", "text-embedding-3-small")
        client = OpenAIEmbeddings(
            model=model,
            api_key=os.environ["HARNESS_EMBEDDING_KEY"],
            base_url=os.getenv("HARNESS_EMBEDDING_URL", "https://api.openai.com/v1"),
            dimensions=1536,
        )
        return cls(client, model, os.getenv("HARNESS_EMBEDDING_VERSION", "1"))

    async def embed(self, text):
        values = await self.provider.aembed_query(text)
        norm = math.hypot(*values)
        if len(values) != self.dimensions or not norm or not math.isfinite(norm):
            raise ValueError("Invalid embedding")
        return [x / norm for x in values]
