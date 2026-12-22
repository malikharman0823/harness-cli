"""Build fixed development commands. Only the provider may launch project code."""

import asyncio
import json
import re
import socket
from pathlib import Path
from typing import Literal

import httpx
import tomllib

from ai.agents import now
from ai.planner import uid
from ai.sandbox import SandboxProvider
from ai.tools import ToolError, current_request

MANIFESTS = {
    "pip": ["requirements.txt", "pyproject.toml"],
    "npm": ["package.json", "package-lock.json"],
    "go": ["go.mod", "go.sum"],
}
PACKAGE = {
    "pip": r"[a-zA-Z0-9][\w.-]*",
    "npm": r"(?:@[\w-]+/)?[a-z0-9][a-z0-9._-]*",
    "go": r"[a-zA-Z0-9][a-zA-Z0-9._-]*(?:/[\w.-]+)*",
}
Manager = Literal["pip", "npm", "go"]


class DependencyManager:
    def __init__(self, workspace, sandbox: SandboxProvider):
        self.files = workspace
        self.sandbox = sandbox

    async def detect_package_manager(self):
        manifests = {
            pm: [f for f in names if self.files.target(f).is_file()]
            for pm, names in MANIFESTS.items()
        }
        return {k: v for k, v in manifests.items() if v}

    async def detect_dependencies(self):
        result = {}
        for pm, names in (await self.detect_package_manager()).items():
            deps = []
            for name in names:
                if name in ("package-lock.json", "go.sum"):
                    continue
                text = (await self.files.read_file(name))["content"]
                if name == "requirements.txt":
                    deps.extend(
                        s.strip()
                        for s in text.splitlines()
                        if s.strip() and not s.startswith("#")
                    )
                elif name == "pyproject.toml":
                    deps.extend(
                        tomllib.loads(text).get("project", {}).get("dependencies", [])
                    )
                elif name == "package.json":
                    data = json.loads(text)
                    deps.extend(
                        f"{k}@{v}"
                        for group in ("dependencies", "devDependencies")
                        for k, v in data.get(group, {}).items()
                    )
                else:
                    deps.extend(
                        re.findall(r"(?m)^\s*(?:require\s+)?([\w./-]+ v[\w.+-]+)", text)
                    )
            result[pm] = {"manifests": names, "dependencies": deps}
        for folder in (".venv", "venv"):
            cfg = self.files.target(".") / folder / "pyvenv.cfg"
            if (
                cfg.parent.exists()
                and not cfg.parent.is_symlink()
                and not getattr(cfg.parent.lstat(), "st_file_attributes", 0) & 1024
                and cfg.is_file()
                and not cfg.is_symlink()
            ):
                result.setdefault("pip", {"manifests": [], "dependencies": []})[
                    "virtual_environment"
                ] = folder
                break
        return result

    list_dependencies = detect_dependencies

    async def report(self, manager, action):
        argv = {
            "pip": {
                "list": ["python", "-m", "pip", "list", "--format=json"],
                "outdated": ["python", "-m", "pip", "list", "--outdated"],
                "audit": ["python", "-m", "pip", "check"],
            },
            "npm": {
                "list": ["npm", "ls", "--depth=0", "--json"],
                "outdated": ["npm", "outdated"],
                "audit": ["npm", "audit"],
            },
            "go": {
                "list": ["go", "list", "-m", "all"],
                "outdated": ["go", "list", "-m", "-u", "all"],
                "audit": ["go", "mod", "verify"],
            },
        }
        return await self.sandbox.execute_in_sandbox(argv[manager][action])

    async def change(self, manager, name, action):
        if (
            not re.fullmatch(PACKAGE[manager], name, re.ASCII)
            or ".." in name
            or len(name) > 180
        ):
            raise ToolError("Invalid package name")
        if manager == "pip":
            cmd = (
                ["python", "-m", "pip"]
                + {
                    "install": ["install"],
                    "update": ["install", "--upgrade"],
                    "remove": ["uninstall", "-y"],
                }[action]
                + [name]
            )
        elif manager == "npm":
            cmd = [
                "npm",
                {"install": "install", "update": "update", "remove": "uninstall"}[
                    action
                ],
                "--ignore-scripts",
                name,
            ]
        else:
            cmd = [
                "go",
                "get",
                name + {"install": "", "update": "@latest", "remove": "@none"}[action],
            ]
        before = await self.report(manager, "list")
        hashes = await self.sandbox.manifests(MANIFESTS[manager])
        result = await self.sandbox.execute_in_sandbox(cmd)
        if manager == "go" and not result["exit_code"]:
            tidy = await self.sandbox.execute_in_sandbox(["go", "mod", "tidy"])
            if tidy["exit_code"]:
                result = tidy
        after = await self.report(manager, "list")
        final = await self.sandbox.manifests(MANIFESTS[manager])
        return result | dict(
            scope="sandbox only",
            before=before["stdout"],
            after=after["stdout"],
            changed_files=[
                f for f in MANIFESTS[manager] if hashes.get(f) != final.get(f)
            ],
        )

    async def install_dependency(self, manager: Manager, name: str):
        return await self.change(manager, name, "install")

    async def update_dependency(self, manager: Manager, name: str):
        return await self.change(manager, name, "update")

    async def remove_dependency(self, manager: Manager, name: str):
        return await self.change(manager, name, "remove")

    async def check_outdated_dependencies(self, manager: Manager):
        return await self.report(manager, "outdated")

    async def audit_dependencies(self, manager: Manager):
        return await self.report(manager, "audit")


RUNTIMES = {
    "py": "python",
    "js": "node",
    "mjs": "node",
    "ts": "tsx",
    "go": "go",
    "c": "cc",
    "cpp": "c++",
    "cc": "c++",
}


class CodeExecutor:
    def __init__(self, workspace, sandbox: SandboxProvider):
        self.files = workspace
        self.sandbox = sandbox
        self.jobs = {}
        self.results = {}

    def detect_language(self, path):
        suffix = Path(path).suffix.lstrip(".").lower()
        if suffix not in RUNTIMES:
            raise ToolError("Unsupported language")
        return suffix

    async def detect_runtime(self, path: str):
        runtime = RUNTIMES[self.detect_language(path)]
        return await self.sandbox.execute_in_sandbox(
            [runtime, "version" if runtime == "go" else "--version"]
        )

    async def run(self, commands):
        request = current_request.get()
        key = request.execution_id if request else uid()
        self.jobs[key] = asyncio.current_task()
        try:
            for argv in commands:
                result = await self.sandbox.execute_in_sandbox(argv)
                self.results[key] = result
                if result["exit_code"]:
                    break
            return result
        finally:
            self.jobs.pop(key, None)

    async def execute_file(self, path: str):
        if not self.files.target(path).is_file():
            raise ToolError("Source file missing")
        ext = self.detect_language(path)
        exe = RUNTIMES[ext]
        name = "./" + path.replace("\\", "/")
        if exe in ("cc", "c++"):
            binary = "/tmp/" + uid()
            return await self.run([[exe, name, "-o", binary], [binary]])
        return await self.run([[exe, "run", name] if exe == "go" else [exe, name]])

    async def execute_project(self, manager: Manager):
        return await self.run(
            [
                {
                    "pip": ["python", "."],
                    "npm": ["npm", "start"],
                    "go": ["go", "run", "."],
                }[manager]
            ]
        )

    async def execute_tests(self, manager: Manager):
        return await self.run(
            [
                {
                    "pip": ["python", "-m", "pytest", "-v"],
                    "npm": ["npm", "test"],
                    "go": ["go", "test", "-json", "./..."],
                }[manager]
            ]
        )

    def get_execution_result(self, key):
        return self.results[key]

    def cancel_execution(self, key):
        return key in self.jobs and self.jobs[key].cancel()


class ServerManager:
    def __init__(self, workspace, sandbox: SandboxProvider, project):
        self.files = workspace
        self.sandbox = sandbox
        self.project = project
        self.servers = {}
        self.listeners = {}

    async def detect_server(self):
        deps = await DependencyManager(self.files, self.sandbox).detect_dependencies()
        names = json.dumps(deps).lower()
        for framework in ("vite", "next", "fastapi", "flask"):
            if framework in names:
                return {"framework": framework}
        return {
            "framework": "go" if "go" in deps else "node" if "npm" in deps else "static"
        }

    def find_available_port(self, port=0):
        if port != 0 and not 1024 <= port <= 65535:
            raise ToolError("Invalid port")
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                raise ToolError("Port unavailable")
            return sock.getsockname()[1]

    async def start_server(
        self,
        port: int = 0,
        framework: Literal[
            "static", "vite", "next", "fastapi", "flask", "go", "node"
        ] = "static",
    ):
        port = self.find_available_port(port)
        key = uid()
        p = str(port)
        commands = {
            "static": ["preview", "index.html"],
            "vite": ["npm", "run", "dev", "--", "--host", "0.0.0.0", "--port", p],
            "next": ["npm", "run", "dev", "--", "-p", p],
            "fastapi": [
                "python",
                "-m",
                "uvicorn",
                "main:app",
                "--host",
                "0.0.0.0",
                "--port",
                p,
            ],
            "flask": ["python", "-m", "flask", "run", "--host", "0.0.0.0", "--port", p],
            "go": ["go", "run", "."],
            "node": ["npm", "start"],
        }
        cwd = current_request.get().working_directory if current_request.get() else "."
        record = dict(
            server_id=key,
            project_id=self.project,
            command=commands[framework],
            working_directory=cwd,
            framework=framework,
            host="127.0.0.1",
            port=port,
            process_id=None,
            status="STARTING",
            started_at=now().isoformat(),
            last_health_check=None,
            logs_reference=key,
            logs=[],
        )
        self.servers[key] = record
        try:
            if framework == "static":
                # Serve one fixed document as inert text, never a directory or script.
                body = (await self.files.read_file("index.html"))["content"].encode()

                async def preview(reader, writer):
                    try:
                        await asyncio.wait_for(reader.read(4096), 2)
                        writer.write(
                            b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\n"
                            + body
                        )
                        await writer.drain()
                        record["logs"] = (record["logs"] + ["HTTP 200"])[-50:]
                    except (OSError, TimeoutError):
                        record["logs"].append("Disconnected")
                    finally:
                        writer.close()

                self.listeners[key] = await asyncio.start_server(
                    preview, "127.0.0.1", port
                )
                record["process_id"] = "listener-" + key
            else:
                record["process_id"] = await self.sandbox.serve(
                    commands[framework], port
                )
            async with asyncio.timeout(15):
                while not (await self.check_server_health(key))["healthy"]:
                    await asyncio.sleep(0.15)
            return record.copy()
        except BaseException:
            if record["process_id"]:
                await self.stop_server(key)
            record["status"] = "FAILED"
            raise

    def _server(self, server_id: str) -> dict:
        record = self.servers.get(server_id)
        if record is None:
            raise ToolError(
                "Unknown server_id in this session. Run /servers to list managed servers."
            )
        return record

    async def check_server_health(self, server_id: str):
        r = self._server(server_id)
        if r["status"] in ("FAILED", "STOPPED"):
            return {"healthy": False}
        r["last_health_check"] = now().isoformat()
        try:
            async with httpx.AsyncClient(timeout=1, trust_env=False) as client:
                async with client.stream(
                    "GET", f"http://127.0.0.1:{r['port']}/"
                ) as response:
                    ok = 200 <= response.status_code < 400
        except httpx.HTTPError:
            ok = False
        r["status"] = "RUNNING" if ok else "UNHEALTHY"
        return {"healthy": ok}

    async def verify_stopped(self, server_id: str) -> bool:
        """Confirm the managed loopback port refuses connections."""
        record = self._server(server_id)
        if record["status"] != "STOPPED":
            return False
        try:
            async with asyncio.timeout(3):
                _, writer = await asyncio.open_connection("127.0.0.1", record["port"])
        except ConnectionRefusedError:
            return True
        writer.close()
        await writer.wait_closed()
        return False

    async def stop_server(self, server_id: str):
        r = self._server(server_id)
        if server_id in self.listeners:
            listener = self.listeners.pop(server_id)
            listener.close()
            await listener.wait_closed()
        elif r["status"] not in ("STOPPED", "FAILED"):
            await self.sandbox.remove_sandbox(r["process_id"])
        r["status"] = "STOPPED"
        return r.copy()

    async def restart_server(self, server_id: str):
        r = await self.stop_server(server_id)
        return await self.start_server(r["port"], r["framework"])

    async def get_server_status(self, server_id: str):
        await self.check_server_health(server_id)
        return self._server(server_id).copy()

    async def get_server_logs(self, server_id: str):
        r = self._server(server_id)
        if r["framework"] != "static" and r["status"] == "RUNNING":
            return await self.sandbox.get_sandbox_logs(r["process_id"])
        return {"logs": r["logs"]}

    async def list_servers(self):
        return {"servers": [r.copy() for r in self.servers.values()]}

    async def close(self):
        for key, r in list(self.servers.items()):
            if r["status"] not in ("STOPPED", "FAILED"):
                await self.stop_server(key)
