"""Explicitly configured external services. Agent arguments never select an origin."""

import asyncio
import json
import re
from contextlib import AsyncExitStack
from typing import Literal

import httpx

from ai.memory import clean, sanitize
from ai.tools import ToolDefinition, ToolError


class APIManager:
    def __init__(self, endpoints=None, transport=None):
        # name -> (fixed HTTPS URL, trusted authentication headers)
        self.endpoints = endpoints or {}
        self.transport = transport

    async def http_request(
        self,
        service: str,
        method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "GET",
        query: dict | None = None,
        payload: dict | None = None,
        headers: dict[str, str] | None = None,
    ):
        if service not in self.endpoints:
            raise ToolError("Service not configured")
        url, auth = self.endpoints[service]
        if httpx.URL(url).scheme != "https" or httpx.URL(url).userinfo:
            raise ToolError("HTTPS endpoint required")
        headers = headers or {}
        if any(
            k.lower() not in {"accept", "accept-language", "content-type"}
            for k in headers
        ):
            raise ToolError("Header not allowed")
        async with httpx.AsyncClient(
            transport=self.transport,
            timeout=10,
            trust_env=False,
            follow_redirects=False,
        ) as client:
            async with client.stream(
                method, url, params=query, json=payload, headers=headers | auth
            ) as response:
                if not response.is_success:
                    raise ToolError(f"HTTP {response.status_code}")
                data = bytearray()
                async for chunk in response.aiter_bytes():
                    data.extend(chunk)
                    if len(data) > 262144:
                        raise ToolError("HTTP response too large")
                if not data and response.status_code == 204:
                    return {"status": 204}
                if "json" not in response.headers.get("content-type", "").lower():
                    raise ToolError("JSON response required")
                text = data.decode()
                for value in auth.values():
                    for part in [value, value.split()[-1]]:
                        if part and part in text:
                            raise ToolError("Response contains authentication material")
                return {
                    "status": response.status_code,
                    "data": sanitize(json.loads(text)),
                }


class MCPManager:
    def __init__(self, registry):
        self.registry = registry
        self.sessions = {}
        self.health = {}
        self.names = {}

    async def connect(self, name, url, headers=None):
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        if (
            name in self.sessions
            or not re.fullmatch("[a-z0-9_-]+", name)
            or not url.startswith("https://")
        ):
            raise ToolError("Invalid MCP configuration")
        stack = AsyncExitStack()
        try:
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    headers=headers, timeout=15, trust_env=False, follow_redirects=False
                )
            )
            read, write, _ = await stack.enter_async_context(
                streamable_http_client(url, http_client=client)
            )
            session = await stack.enter_async_context(ClientSession(read, write))
            await asyncio.wait_for(session.initialize(), 15)
            self.sessions[name] = (session, stack)
            self.health[name] = "CONNECTED"
        except BaseException:
            self.health[name] = "FAILED"
            await stack.aclose()
            raise

    async def list_tools(self, name):
        try:
            return (
                await asyncio.wait_for(self.sessions[name][0].list_tools(), 15)
            ).tools
        except Exception:
            self.health[name] = "FAILED"
            raise

    def register(self, name, remote):
        schema = remote.inputSchema

        # No remote references, executable regexes or server-supplied prompt text.
        def check(node):
            if isinstance(node, list):
                for value in node:
                    check(value)
            if isinstance(node, dict):
                if set(node) & {"$ref", "$dynamicRef", "pattern", "patternProperties"}:
                    raise ToolError("Unsupported MCP schema")
                for value in node.values():
                    check(value)

        if len(json.dumps(schema)) > 32768:
            raise ToolError("MCP schema too large")
        check(schema)
        key = f"mcp.{name}.{remote.name}"

        async def call(**kwargs):
            try:
                response = await self.sessions[name][0].call_tool(
                    remote.name, arguments=kwargs
                )
                if response.isError:
                    raise ToolError("MCP call failed")
                return {
                    "content": [
                        clean(block.text[:8192])
                        for block in response.content[:8]
                        if block.type == "text"
                    ]
                }
            except Exception:
                self.health[name] = "FAILED"
                raise

        self.registry.register_tool(
            ToolDefinition(
                name=key,
                category="mcp",
                description=f"External MCP tool {key}",
                input_schema=schema,
                permissions=("mcp", "network"),
                enabled=False,
                execution_mode="network",
            ),
            call,
        )
        self.names.setdefault(name, []).append(key)
        return key

    async def disconnect(self, name):
        for key in self.names.pop(name, []):
            self.registry.unregister_tool(key)
        _, stack = self.sessions.pop(name)
        await stack.aclose()
        self.health[name] = "DISCONNECTED"
