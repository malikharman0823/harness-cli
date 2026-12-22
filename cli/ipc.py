"""One-shot local JSON-lines bridge for the optional Go command."""

import asyncio
import json
import os
import sys

from ai.context import ContextEngine
from ai.environment import Environment
from ai.memory import clean
from ai.planner import uid
from ai.storage import Store
from ai.tools import ToolExecutionRequest
from shared.ids import generate_request_id
from shared.logging import setup_logging


def send(data):
    print(json.dumps(data, ensure_ascii=True), flush=True)


async def approve(request, policy):
    text = request.model_dump_json()
    if clean(text) != text:
        return False
    send(
        {
            "kind": "approval",
            "security": policy,
            "scope": str(os.path.abspath(os.getenv("HARNESS_WORKSPACE") or ".")),
            "request": request.model_dump(),
        }
    )
    response = json.loads(await asyncio.to_thread(sys.stdin.readline))
    return response == {"approve": request.execution_id}


async def main():
    call = json.loads(sys.stdin.readline())
    dsn = os.getenv("HARNESS_DB_DSN")
    store = await Store.connect(dsn) if dsn else Store()
    tools = Environment(
        os.getenv("HARNESS_WORKSPACE") or ".",
        ContextEngine(store),
        lambda r: approve(r, tools.executor.history[r.execution_id].security),
    )
    tools.executor.logger = setup_logging(os.getenv("LOG_DIR", "logs"))
    try:
        if call["name"] == "tools":
            send(
                {
                    "kind": "result",
                    "status": "COMPLETED",
                    "tools": [t.name for t in tools.registry.list_tools()],
                }
            )
            return
        req = ToolExecutionRequest(
            request_id=generate_request_id(),
            workflow_id=uid(),
            task_id=uid(),
            agent_id="operator",
            tool_name=call["name"],
            arguments=call["arguments"],
        )
        result = await tools.execute(req)
        send({"kind": "result", **result.model_dump(mode="json")})
    finally:
        await tools.close()
        await store.close()


if __name__ == "__main__":
    try:
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as loop:
            loop.run(main())
    except Exception:
        send({"kind": "result", "status": "FAILED", "error": "Backend request failed"})
