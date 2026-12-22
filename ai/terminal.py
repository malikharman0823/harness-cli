"""Bounded subprocess capture, including Windows selector-loop applications."""

import asyncio
import os
import shutil
import sys
import threading
from pathlib import Path

from ai.memory import clean
from ai.planner import uid
from ai.tools import ToolError, current_request

PROBES = {
    "python": (sys.executable, "-I", "-S", "--version"),
    "node": ("node", "--version"),
    "go": ("go", "version"),
    "podman": ("podman", "--version"),
}


class TerminalManager:
    @staticmethod
    def podman_executable() -> str:
        # A terminal opened before installation may still have its old PATH.
        if sys.platform == "win32":
            root = os.environ.get("ProgramFiles")
            if root and Path(root).is_absolute():
                installed = Path(root) / "RedHat" / "Podman" / "podman.exe"
                if installed.is_file():
                    return str(installed)
        exe = shutil.which("podman")
        if not exe:
            raise ToolError("Podman unavailable. No host fallback.")
        return exe

    def __init__(self, workspace):
        self.workspace = workspace
        self.records = {}
        self.stops = {}

    def classify(self, command: list[str]) -> str:
        if not command:
            return "denied"
        if any(command == [name, args[-1]] for name, args in PROBES.items()):
            return "read_only"
        name = Path(command[0]).stem.casefold()
        if name in {"sudo", "runas", "su", "reg", "cmdkey", "security"}:
            return "privileged"
        if name in {"rm", "del", "rmdir", "format", "diskpart", "erase", "shred"}:
            return "destructive"
        if name in {"pip", "npm", "git", "mv", "cp", "mkdir", "touch"}:
            return "modifying"
        if name in {"python", "node", "go", "tsc", "cc", "c++"}:
            return "development"
        return "denied"

    async def execute_command(self, command: list[str]):
        """Run an exact runtime version probe without a shell."""
        policy = self.classify(command)
        if policy != "read_only":
            raise ToolError(
                f"Host command denied ({policy}). Only runtime version probes are permitted."
            )
        return await self.run(PROBES[command[0]])

    def execute_async(self, command):
        return asyncio.create_task(self.execute_command(command))

    async def run(self, argv, *, cwd=None, timeout=30):
        """Internal only. Never register this method as an agent tool."""
        key = uid()
        r = current_request.get()
        folder = self.workspace.directory(cwd or (r.working_directory if r else "."))
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper()
            in {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "LANG", "PATHEXT"}
        }
        env.update(GOTOOLCHAIN="local", GOWORK="off", GOENV="off")
        if argv[0] == "go" and os.getenv("GOCACHE"):
            env["GOCACHE"] = os.environ["GOCACHE"]
        if argv[0] == "podman":
            for k in (
                "HOME",
                "USERPROFILE",
                "APPDATA",
                "LOCALAPPDATA",
                "XDG_RUNTIME_DIR",
            ):
                if k in os.environ:
                    env[k] = os.environ[k]
        exe = self.podman_executable() if argv[0] == "podman" else shutil.which(argv[0])
        if not exe or Path(exe).suffix.lower() in {".bat", ".cmd", ".ps1"}:
            raise ToolError("Required executable unavailable")
        stop = self.stops[key] = threading.Event()
        record = self.records[key] = dict(
            process_id=key,
            execution_id=r.execution_id if r else None,
            status="STARTING",
            stdout="",
            stderr="",
            exit_code=None,
        )

        async def launch():
            proc = await asyncio.create_subprocess_exec(
                exe,
                *argv[1:],
                cwd=folder,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                creationflags=0x08000000 if os.name == "nt" else 0,
            )
            record.update(pid=proc.pid, status="RUNNING")

            async def capture(stream, field):
                data = bytearray()
                while chunk := await stream.read(8192):
                    data.extend(chunk[: max(0, 262144 - len(data))])
                    if len(data) >= 262144:
                        record["truncated"] = True
                record[field] = clean(data.decode("utf-8", "replace"))

            readers = [
                asyncio.create_task(capture(proc.stdout, "stdout")),
                asyncio.create_task(capture(proc.stderr, "stderr")),
            ]
            try:
                async with asyncio.timeout(timeout):
                    while proc.returncode is None:
                        if stop.is_set():
                            raise asyncio.CancelledError
                        await asyncio.sleep(0.025)
                    await asyncio.gather(*readers)
            finally:
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                await proc.wait()
                await asyncio.gather(*readers, return_exceptions=True)
                record.update(
                    exit_code=proc.returncode,
                    status="COMPLETED" if proc.returncode == 0 else "FAILED",
                )

        job = asyncio.create_task(asyncio.to_thread(asyncio.run, launch()))
        try:
            await asyncio.shield(job)
            return {
                k: v for k, v in record.items() if k not in ("execution_id", "status")
            }
        except (TimeoutError, asyncio.CancelledError) as exc:
            stop.set()
            await asyncio.gather(job, return_exceptions=True)
            record["status"] = (
                "TIMED_OUT" if isinstance(exc, TimeoutError) else "CANCELLED"
            )
            raise
        except Exception:
            record["status"] = "FAILED"
            raise
        finally:
            del self.stops[key]

    def list_processes(self):
        return [r.copy() for r in self.records.values()]

    def get_process_details(self, key):
        return self.records[key].copy()

    def get_process_status(self, key):
        return self.records[key]["status"]

    def get_process_output(self, key):
        return {f: self.records[key][f] for f in ("stdout", "stderr", "exit_code")}

    def terminate_process(self, key):
        if key not in self.stops:
            return False
        self.stops[key].set()
        return True
