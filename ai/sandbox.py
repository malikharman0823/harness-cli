"""Podman owns isolated, disposable copies of approved workspace files."""

import asyncio
import re
import tempfile
from pathlib import Path
from typing import Protocol

from ai.memory import clean
from ai.tools import ToolError, current_request


class SandboxProvider(Protocol):
    network: bool
    records: dict

    async def availability(self) -> dict: ...
    async def create_sandbox(self) -> dict: ...
    async def start_sandbox(self, sandbox_id: str) -> dict: ...
    async def stop_sandbox(self, sandbox_id: str) -> dict: ...
    async def get_sandbox_status(self, sandbox_id: str) -> dict: ...
    async def get_sandbox_logs(self, sandbox_id: str) -> dict: ...
    async def close(self) -> None: ...
    async def execute_in_sandbox(self, command: list[str]) -> dict: ...
    async def manifests(self, names: list[str]) -> dict: ...
    async def serve(self, command: list[str], port: int) -> str: ...
    async def remove_sandbox(self, sandbox_id: str) -> dict: ...


class Podman:
    def __init__(self, terminal, image="", network=False):
        self.terminal = terminal
        self.files = terminal.workspace
        self.image = image
        self.network = network
        self.records = {}
        self.folders = {}
        self.active = {}
        self.lock = asyncio.Lock()

    def apply_resource_limits(self):
        return [
            "--cpus=1",
            "--memory=512m",
            "--pids-limit=128",
            "--cap-drop=all",
            "--security-opt=no-new-privileges",
            "--read-only",
            "--user=65534:65534",
            "--tmpfs=/tmp:rw,exec,nosuid,nodev,size=256m,mode=1777",
        ]

    async def cli(self, *args, check=True, timeout=30):
        result = await self.terminal.run(["podman", *args], timeout=timeout)
        if check and result["exit_code"]:
            raise ToolError(
                "Podman operation failed. Check machine, image and permissions."
            )
        return result

    async def availability(self):
        data = await self.cli(
            "info", "--format", "{{.Host.Security.Rootless}}", timeout=8
        )
        if data["stdout"].strip().lower() != "true":
            raise ToolError("Rootless Podman required")
        return {"available": True}

    def snapshot(self, root, dest):
        size = 0
        count = 0

        def copy(folder):
            nonlocal size, count
            for child in folder.iterdir():
                try:
                    item = self.files.path(str(child.relative_to(self.files.root)))
                except ToolError:
                    continue
                if item.is_dir():
                    copy(item)
                    continue
                try:
                    text, _, data = self.files.read(
                        str(item.relative_to(self.files.root))
                    )
                except ToolError:
                    continue
                if clean(text) != text:
                    continue
                count += 1
                size += len(data)
                if count > 2000 or size > 32 * 1024 * 1024:
                    raise ToolError("Sandbox snapshot limit exceeded")
                target = dest / item.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                target.chmod(0o644)

        copy(root)

    def cwd(self):
        request = current_request.get()
        return request.working_directory if request else "."

    async def create_sandbox(self):
        return await self._create()

    async def _create(self, port=0):
        await self.availability()
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9./_:@-]*", self.image):
            raise ToolError("Configure a trusted, preloaded HARNESS_PODMAN_IMAGE")
        if port and not self.network:
            raise ToolError("Sandbox networking disabled by host policy")
        folder = tempfile.TemporaryDirectory(prefix="harness-snapshot-")
        try:
            dest = Path(folder.name) / "source"
            dest.mkdir(mode=0o755)
            if "," in str(dest) or dest.is_relative_to(self.files.root):
                raise ToolError("Unsafe staging directory")
            await asyncio.to_thread(
                self.snapshot, self.files.directory(self.cwd()), dest
            )
            args = [
                "create",
                "--pull=never",
                *self.apply_resource_limits(),
                "--network=bridge" if self.network else "--network=none",
                "--mount",
                f"type=bind,src={dest},dst=/source,ro=true",
                "--env=HOME=/tmp",
            ]
            if port:
                args.extend(["-p", f"127.0.0.1:{port}:{port}"])
            data = await self.cli(*args, "--entrypoint=sleep", self.image, "3600")
            key = data["stdout"].strip()
            if not re.fullmatch("[0-9a-f]{64}", key):
                raise ToolError("Invalid container identity")
        except BaseException:
            folder.cleanup()
            raise
        self.folders[key] = folder
        self.records[key] = dict(
            sandbox_id=key,
            status="CREATED",
            network=self.network,
            working_directory=self.cwd(),
        )
        return self.records[key].copy()

    def owned(self, key):
        if key not in self.folders:
            raise ToolError("Unknown sandbox")
        return self.records[key]

    async def start_sandbox(self, sandbox_id: str):
        r = self.owned(sandbox_id)
        if r["status"] not in {"CREATED", "STOPPED"}:
            raise ToolError("Invalid sandbox state")
        await self.cli("start", sandbox_id)
        await self.cli("exec", sandbox_id, "mkdir", "-p", "/tmp/work")
        await self.cli("exec", sandbox_id, "cp", "-R", "/source/.", "/tmp/work")
        r["status"] = "RUNNING"
        if not r.get("server"):
            self.active[r["working_directory"]] = sandbox_id
        return r.copy()

    async def stop_sandbox(self, sandbox_id: str):
        r = self.owned(sandbox_id)
        await self.cli("stop", "--time=2", sandbox_id)
        self.active = {k: v for k, v in self.active.items() if v != sandbox_id}
        r["status"] = "STOPPED"
        return r.copy()

    async def remove_sandbox(self, sandbox_id: str):
        r = self.owned(sandbox_id)
        await self.cli("rm", "--force", sandbox_id)
        self.folders.pop(sandbox_id).cleanup()
        r["status"] = "REMOVED"
        self.active = {k: v for k, v in self.active.items() if v != sandbox_id}
        return r.copy()

    async def get_sandbox_status(self, sandbox_id: str):
        r = self.owned(sandbox_id)
        data = await self.cli("inspect", "--format", "{{.State.Status}}", sandbox_id)
        r["status"] = data["stdout"].strip().upper()
        return r.copy()

    async def get_sandbox_logs(self, sandbox_id: str):
        self.owned(sandbox_id)
        if self.records[sandbox_id].get("server"):
            return await self.cli(
                "exec", sandbox_id, "tail", "-n", "100", "/tmp/harness-server.log"
            )
        return await self.cli("logs", "--tail=100", sandbox_id)

    async def provision(self, port=0):
        key = (await self._create(port))["sandbox_id"]
        try:
            self.records[key]["server"] = bool(port)
            await self.start_sandbox(key)
            return key
        except BaseException:
            await self.remove_sandbox(key)
            raise

    async def execute_in_sandbox(self, command: list[str]):
        async with self.lock:
            cwd = self.cwd()
            key = self.active.get(cwd)
            if not key:
                key = self.active[cwd] = await self.provision()
            self.owned(key)
            try:
                data = await self.cli(
                    "exec", "--workdir=/tmp/work", key, *command, check=False
                )
                return data | {"sandbox_id": key}
            except (asyncio.CancelledError, TimeoutError):
                await self.remove_sandbox(key)
                raise

    async def manifests(self, names):
        result = await self.execute_in_sandbox(["sha256sum", *names])
        return {
            line.split()[-1]: line.split()[0]
            for line in result["stdout"].splitlines()
            if len(line.split()) == 2
        }

    async def serve(self, command: list[str], port: int):
        key = await self.provision(port)
        try:
            await self.cli(
                "exec",
                "-d",
                "--workdir=/tmp/work",
                "--env",
                f"PORT={port}",
                key,
                "sh",
                "-c",
                'exec "$@" > /tmp/harness-server.log 2>&1',
                "server",
                *command,
            )
            return key
        except BaseException:
            await self.remove_sandbox(key)
            raise

    async def close(self):
        for key in list(self.folders):
            await self.remove_sandbox(key)
