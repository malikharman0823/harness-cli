"""Independent evidence for Stage 4 operations."""

import asyncio
import json
import logging
import re
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal, TypedDict

import yaml
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from ai.memory import clean, sanitize
from ai.planner import uid
from ai.sandbox import Podman
from ai.tools import current_request
from shared.logging import log_event

Status = Literal[
    "PENDING", "RUNNING", "PASSED", "FAILED", "PARTIALLY_PASSED", "SKIPPED", "BLOCKED"
]
Severity = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFORMATIONAL"]


class Finding(BaseModel):
    finding_id: str = Field(default_factory=uid)
    file_path: str = ""
    line: int | None = None
    column: int | None = None
    code: str = ""
    severity: Severity = "HIGH"
    description: str
    correction: str = ""
    tool: str


class Report(BaseModel):
    verification_id: str = Field(default_factory=uid)
    execution_id: str
    status: Status = "PENDING"
    checks: dict[str, Status] = {}
    findings: list[Finding] = []
    details: dict = {}

    def finish(self):
        values = set(self.checks.values())
        if "FAILED" in values:
            self.status = "FAILED"
        elif "BLOCKED" in values:
            self.status = "BLOCKED"
        elif "PARTIALLY_PASSED" in values:
            self.status = "PARTIALLY_PASSED"
        elif "PASSED" in values:
            self.status = "PASSED"
        else:
            self.status = "SKIPPED"
        return self


WRITES = {
    "create_file",
    "update_file",
    "copy_file",
    "move_file",
    "rename_file",
    "delete_file",
}
DEPS = {"install_dependency", "remove_dependency", "update_dependency"}


def syntax(path, source):
    ext = Path(path).suffix.lower()
    try:
        if ext == ".py":
            compile(source, path, "exec", dont_inherit=True)
        elif ext == ".json":
            json.loads(source)
        elif ext in {".yaml", ".yml"}:
            yaml.safe_load(source)
        elif ext in {".htm", ".html"}:
            parser = HTMLParser()
            parser.feed(source)
            parser.close()
            if parser.rawdata or source.count("<!--") != source.count("-->"):
                raise ValueError("Incomplete markup")
        else:
            return "SKIPPED", []
    except (SyntaxError, ValueError, yaml.YAMLError, RecursionError) as e:
        return "FAILED", [
            Finding(
                tool="syntax",
                file_path=path,
                line=getattr(e, "lineno", None),
                column=getattr(e, "offset", getattr(e, "colno", None)),
                code=type(e).__name__,
                description=clean(str(e))[:400],
                correction="Correct the syntax and rerun verification",
            )
        ]
    return "PASSED", []


async def analyze(path, source, box):
    status, findings = syntax(path, source)
    checks = {"syntax": status}
    f = "./" + Path(path).as_posix()
    ext = Path(f).suffix
    commands = {
        ".py": [
            ["ruff", "check", "--isolated", "--output-format", "concise", f],
            ["mypy", "--strict", "--show-column-numbers", f],
        ],
        ".go": [["go", "build", "./..."], ["go", "vet", "./..."], ["gofmt", "-l", f]],
        ".js": [["node", "--check", f], ["eslint", f]],
        ".ts": [["tsc", "--noEmit", f], ["eslint", f]],
    }
    for cmd in commands.get(ext, []):
        tool = " ".join(cmd[:2]) if cmd[0] == "go" else cmd[0]
        checks[tool] = "SKIPPED"
        if not box or status == "FAILED":
            continue
        result = await box.execute_in_sandbox(cmd)
        raw = clean(result["stdout"] + "\n" + result["stderr"]).strip()
        if result["exit_code"] in (126, 127) or "executable file not found" in raw:
            continue
        if result["exit_code"] or (tool == "gofmt" and raw):
            checks[tool] = "FAILED"
            for line in raw.splitlines()[:25] or ["Analysis failed"]:
                match = re.search(r":(\d+):(\d+):?\s*(\w+)?", line)
                findings.append(
                    Finding(
                        tool=tool,
                        file_path=path,
                        line=int(match[1]) if match else None,
                        column=int(match[2]) if match else None,
                        code=(match[3] or "") if match else "",
                        description=line[:500],
                        severity="LOW" if tool == "gofmt" else "MEDIUM",
                        correction="Resolve the reported diagnostic and rerun " + tool,
                    )
                )
        else:
            checks[tool] = "PASSED"
    return checks, findings


RUNNERS = {
    "pytest": ["python", "-m", "pytest", "-v"],
    "unittest": ["python", "-m", "unittest", "discover", "-v"],
    "go": ["go", "test", "-json"],
    "jest": ["jest", "--json", "--runInBand"],
    "vitest": ["vitest", "run", "--reporter=json"],
}
Runner = Literal["pytest", "unittest", "go", "jest", "vitest"]


class TestSummary(BaseModel):
    runner: Runner
    status: Status = "BLOCKED"
    total: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    duration: float = 0
    names: list[str] = []
    passed_names: list[str] = []
    failures: list[str] = []
    failure_messages: list[str] = []
    trace: str = ""
    coverage: float | None = None


class TestEngine:
    def __init__(self, files, box):
        self.files, self.box = files, box

    def discover_tests(self):
        entries = self.files.scan(".", "")["entries"]
        return [
            p
            for p in entries
            if re.search(
                r"^(test.*\.py|.*_test\.(py|go)|.*\.(test|spec)\.[jt]sx?)$",
                Path(p).name,
            )
            and self.files.target(p).is_file()
        ]

    async def run_all_tests(self, runner: Runner):
        return await self.run_specific_test(runner, "")

    async def run_specific_test(self, runner: Runner, path: str):
        import time

        start = time.monotonic()
        cmd = RUNNERS[runner].copy()
        if path:
            target = self.files.target(path)
            if not target.exists():
                raise ValueError("Missing test")
            safe = "./" + target.relative_to(self.files.target(".")).as_posix()
            if runner == "go" and target.is_file():
                cmd.append(
                    "./" + target.parent.relative_to(self.files.target(".")).as_posix()
                )
            elif runner == "unittest":
                cmd += (
                    ["-s", Path(safe).parent.as_posix(), "-p", target.name]
                    if target.is_file()
                    else ["-s", safe]
                )
            else:
                cmd.append(safe)
        elif runner == "go":
            cmd.append("./...")
        try:
            async with asyncio.timeout(90):
                raw = await self.box.execute_in_sandbox(cmd)
            try:
                summary = self.collect_test_results(runner, raw)
            except (ValueError, TypeError, KeyError):
                summary = TestSummary(
                    runner=runner,
                    trace=clean(raw["stdout"] + "\n" + raw["stderr"])[-8000:],
                )
        except TimeoutError:
            summary = TestSummary(runner=runner, status="FAILED", trace="Test timeout")
        summary.duration = time.monotonic() - start
        return summary

    run_tests_for_file = run_specific_test
    run_tests_for_module = run_specific_test

    @staticmethod
    def calculate_test_summary(s, exit_code):
        s.total = s.passed + s.failed + s.skipped
        if exit_code in (126, 127) or "No module named pytest" in s.trace:
            s.status = "BLOCKED"
        elif s.failed or exit_code and not (s.runner == "pytest" and exit_code == 5):
            s.status = "FAILED"
        elif s.passed and exit_code == 0:
            s.status = "PASSED"
        elif s.skipped or "Ran 0 tests" in s.trace or "no tests ran" in s.trace:
            s.status = "SKIPPED"
        return s

    @classmethod
    def collect_test_results(cls, runner, raw):
        log = clean(raw["stdout"] + "\n" + raw["stderr"])
        s = TestSummary(runner=runner, trace=log[:524288])
        counts = {
            "passed": "passed",
            "failed": "failed",
            "error": "failed",
            "errors": "failed",
            "skipped": "skipped",
            "pass": "passed",
            "fail": "failed",
            "skip": "skipped",
            "pending": "skipped",
            "ok": "passed",
        }

        def add(name, state):
            if state not in counts:
                return
            key = counts[state]
            setattr(s, key, getattr(s, key) + 1)
            s.names.append(name)
            if key == "passed":
                s.passed_names.append(name)
            if key == "failed":
                s.failures.append(name)

        if runner == "pytest":
            for name, state in re.findall(
                r"^(\S+::.+?)\s+(PASSED|FAILED|ERROR|SKIPPED)\b", log, re.M
            ):
                add(name, state.lower())
            if not s.names:
                for line in reversed(log.splitlines()):
                    fields = re.findall(
                        r"(\d+) (passed|failed|skipped|errors?)\b", line
                    )
                    if fields:
                        for n, state in fields:
                            setattr(s, counts[state], int(n))
                        break
        elif runner == "unittest":
            for name, state in re.findall(
                r"^(.+?) \.\.\. (ok|FAIL|ERROR|skipped)\b", log, re.M
            ):
                add(name, state.lower())
            if not re.search(r"Ran \d+ tests?", log):
                return s
        elif runner == "go":
            for line in log.splitlines():
                if line.startswith("{"):
                    row = json.loads(line)
                    if row.get("Test"):
                        add(row.get("Package", "") + "::" + row["Test"], row["Action"])
        elif raw["stdout"].strip().startswith("{"):
            for suite in json.loads(raw["stdout"])["testResults"]:
                for case in suite["assertionResults"]:
                    add(case["fullName"], case["status"])
        if s.failed:
            s.failure_messages = [
                line[:500]
                for line in log.splitlines()
                if re.search(r"(?i)error|fail|assert|^E +", line)
            ][:20]
        match = re.search(r"(?:TOTAL\s+.*?\s|coverage:\s*)([\d.]+)%", log)
        if match:
            s.coverage = float(match[1])
        if raw.get("truncated"):
            s.trace = "Truncated runner output. " + s.trace
            return s
        if runner == "unittest":
            count = re.search(r"Ran (\d+) tests?", log)
            if not count or int(count[1]) != s.passed + s.failed + s.skipped:
                return s
        return cls.calculate_test_summary(s, raw["exit_code"])


class VerificationState(TypedDict):
    phase: str


class VerificationEngine:
    def __init__(self, env):
        from ai.review import Regression

        self.env = env
        self.regression = Regression(env.files)
        self.baselines = {}
        self.history = {}
        self.registry = {
            **dict.fromkeys(WRITES, self._check_file_changes),
            **dict.fromkeys(DEPS, self._check_dependencies),
            **dict.fromkeys(
                ["start_server", "restart_server", "check_server_health"],
                self._check_server,
            ),
        }

    async def _check_file_changes(self, r, out, before):
        a = r.arguments
        files = self.env.files
        path = a["path"]
        if r.tool_name == "delete_file":
            return before is not None and not files.target(path).exists()
        dest = a.get("destination", path)
        actual = files.read(dest)[2]
        if "content" in a:
            return files.read(dest)[0] == a["content"] and (before is None) == (
                r.tool_name == "create_file"
            )
        return actual == before and (
            files.read(path)[2] == before
            if r.tool_name == "copy_file"
            else not files.target(path).exists()
        )

    async def _check_server(self, r, out, before):
        key = (
            r.arguments.get("server_id")
            if r.tool_name == "check_server_health"
            else out.result["server_id"]
        )
        return (await self.env.servers.check_server_health(key))["healthy"]

    async def _check_dependencies(self, r, out, before):
        manager, name = r.arguments["manager"], r.arguments["name"]
        probe = await self.env.dependencies.report(manager, "list")
        if probe["exit_code"]:
            return False

        def inventory(raw):
            if manager == "pip":
                return {
                    p["name"].lower().replace("_", "-"): p["version"]
                    for p in json.loads(raw)
                }
            if manager == "npm":
                return {
                    k: v.get("version")
                    for k, v in json.loads(raw)["dependencies"].items()
                }
            return {
                parts[0]: parts[1]
                for line in raw.splitlines()
                if len(parts := line.split()) >= 2
            }

        if manager == "pip":
            name = name.lower().replace("_", "-")
        old = inventory(out.result["before"])
        new = inventory(probe["stdout"])
        if r.tool_name == "remove_dependency":
            return name in old and name not in new
        return bool(new.get(name)) and (
            r.tool_name != "update_dependency" or new[name] != old.get(name)
        )

    async def verify_execution(self, execution_id):
        if execution_id in self.history:
            return self.history[execution_id].model_copy(deep=True)
        return Report.model_validate(
            await self.env.context.store.get("verification_runs", execution_id)
        )

    async def _section(self, execution_id: str, names: set[str]) -> Report:
        # Read the evidence collected at execution time without repeating side effects.
        report = await self.verify_execution(execution_id)
        report.checks = {k: v for k, v in report.checks.items() if k in names}
        return report.finish()

    async def verify_file_changes(self, execution_id: str) -> Report:
        return await self._section(
            execution_id, WRITES | {"regression", "proposed_syntax"}
        )

    async def verify_code(self, execution_id: str) -> Report:
        return await self._section(
            execution_id,
            {
                "syntax",
                "proposed_syntax",
                "compilation",
                "node",
                "tsc",
                "ruff",
                "mypy",
                "eslint",
                "go build",
                "go vet",
                "gofmt",
            },
        )

    async def verify_tests(self, execution_id: str) -> Report:
        return await self._section(execution_id, {"tests"})

    async def verify_server(self, execution_id: str) -> Report:
        return await self._section(
            execution_id,
            {"start_server", "restart_server", "check_server_health", "stopped"},
        )

    async def verify_dependencies(self, execution_id: str) -> Report:
        return await self._section(execution_id, DEPS)

    async def generate_verification_report(self, execution_id):
        return (await self.verify_execution(execution_id)).model_dump(mode="json")

    def publish(self, report):
        self.history[report.execution_id] = report.finish()
        log_event(
            logging.getLogger("harness"),
            logging.INFO,
            "Verification",
            execution_id=report.execution_id,
            status=report.status,
        )
        return report

    async def _check_code(self, path: str, box=None):
        source = self.env.files.read(path)[0]
        return await analyze(path, source, box)

    async def _check_tests(self, box, runner, path=""):
        return await TestEngine(self.env.files, box).run_specific_test(runner, path)

    def fresh(self):
        return Podman(self.env.terminal, getattr(self.env.sandbox, "image", ""), False)

    async def check_source(self, path: str):
        """Run syntax checks and available analyzers in a fresh offline Podman snapshot."""
        box = self.fresh()
        try:
            checks, findings = await self._check_code(path, box)
            return dict(checks=checks, findings=[f.model_dump() for f in findings])
        finally:
            await box.close()

    async def run_suite(self, runner: Runner, path: str = ""):
        """Run selected tests in a fresh offline Podman snapshot."""
        box = self.fresh()
        try:
            tests = TestEngine(self.env.files, box)
            paths = tests.discover_tests()
            summary = await self._check_tests(box, runner, path)
            return dict(tests=summary.model_dump(), discovered=paths)
        finally:
            await box.close()

    async def review_code(self, path: str, requirements: str = ""):
        """Send a bounded sanitized excerpt to the configured model for advisory review."""
        from ai.review import review

        files = self.env.files
        files.target(path)
        diff = await self.regression.git_diff(self.env.terminal, path)
        snapshot, _ = self.regression.capture_baseline([path])
        modules = self.regression.analyze_affected_modules(snapshot, [path])
        related = {p: list(snapshot[p][1])[:12] for p in modules[:5]}
        result = await review(
            files,
            current_request.get().execution_id,
            path,
            requirements,
            diff,
            str(related),
        )
        return dict(review=result.model_dump())

    def related_runner(self, path):
        ext = Path(path).suffix.lower()
        tests = TestEngine(self.env.files, None).discover_tests()
        if ext == ".py":
            python_tests = [p for p in tests if p.endswith(".py")]
            if python_tests:
                return (
                    "unittest"
                    if all(
                        "unittest" in self.env.files.read(p)[0] for p in python_tests
                    )
                    else "pytest"
                )
        if ext == ".go" and any(p.endswith(".go") for p in tests):
            return "go"
        if ext in {".js", ".ts", ".tsx", ".jsx"} and any(
            re.search(r"\.[jt]sx?$", p) for p in tests
        ):
            return (
                "vitest"
                if self.env.files.target("package.json").is_file()
                and "vitest" in self.env.files.read("package.json")[0]
                else "jest"
            )

    def prepare(self, r):
        if r.tool_name not in WRITES:
            return
        paths = [r.arguments[k] for k in ("path", "destination") if k in r.arguments]
        if r.tool_name == "create_file" and self.env.files.target(paths[0]).exists():
            from ai.tools import ToolError

            raise ToolError("File already exists")
        before = None if r.tool_name == "create_file" else self.env.files.read(paths[0])
        paths = [
            str(self.env.files.target(p).relative_to(self.env.files.target(".")))
            for p in paths
        ]
        self.baselines[r.execution_id] = (
            paths,
            before,
            self.regression.capture_baseline(paths),
        )
        if "content" in r.arguments:
            status, errors = syntax(paths[0], r.arguments["content"])
            if errors:
                return self.publish(
                    Report(
                        execution_id=r.execution_id,
                        checks={"proposed_syntax": status},
                        findings=errors,
                        details={"write": "prevented"},
                    )
                )

    async def check(self, r, out):
        key, name = r.execution_id, r.tool_name
        report = Report(execution_id=key, status="RUNNING")
        self.history[key] = report
        checks = report.checks
        paths, old, baseline = self.baselines.pop(key, ([], None, None))
        data = out.result

        async def evidence(state):
            if out.exit_code not in (None, 0):
                checks["exit"] = "FAILED"
            if name in self.registry:
                valid = await self.registry[name](r, out, old[2] if old else None)
                checks[name] = "PASSED" if valid else "FAILED"
            elif name == "read_file":
                checks["content"] = (
                    "PASSED"
                    if data["content"]
                    == clean(self.env.files.read(r.arguments["path"])[0])
                    else "FAILED"
                )
            elif name == "verify_code":
                checks.update(data["checks"])
                for required in ("go build", "node", "tsc"):
                    if checks.get(required) == "SKIPPED":
                        checks["compilation"] = "BLOCKED"
                report.findings = [Finding.model_validate(i) for i in data["findings"]]
            elif name == "review_code":
                report.details["review"] = {
                    k: data["review"][k]
                    for k in ("overall_status", "summary", "findings")
                }
                checks["structured_review"] = "PASSED"
            elif name == "http_request":
                checks["http_status"] = (
                    "PASSED" if 200 <= data.get("status", 0) < 300 else "FAILED"
                )
            elif name in {
                "create_sandbox",
                "start_sandbox",
                "stop_sandbox",
                "remove_sandbox",
            }:
                sandbox = self.env.sandbox
                sid = data["sandbox_id"]
                if name == "remove_sandbox":
                    probe = await sandbox.cli("container", "exists", sid, check=False)
                    valid = probe["exit_code"] == 1
                else:
                    actual = (await sandbox.get_sandbox_status(sid))["status"]
                    valid = (
                        actual
                        in {
                            "create_sandbox": {"CREATED", "CONFIGURED"},
                            "start_sandbox": {"RUNNING"},
                            "stop_sandbox": {"STOPPED", "EXITED"},
                        }[name]
                    )
                checks["container_state"] = "PASSED" if valid else "FAILED"
            elif name == "get_file_metadata":
                target = self.env.files.target(r.arguments["path"])
                checks["metadata"] = (
                    "PASSED"
                    if data["size"] == target.stat().st_size
                    and data["directory"] == target.is_dir()
                    else "FAILED"
                )
            elif name == "stop_server":
                checks["stopped"] = (
                    "PASSED"
                    if data.get("status") == "STOPPED"
                    and data.get("server_id") == r.arguments["server_id"]
                    and await self.env.servers.verify_stopped(r.arguments["server_id"])
                    else "FAILED"
                )
            elif name in {
                "execute_file",
                "execute_project",
                "execute_in_sandbox",
                "execute_command",
            }:
                checks["runtime_output"] = (
                    "PASSED"
                    if out.exit_code == 0
                    and out.stdout.strip()
                    and out.stdout != "[sensitive content omitted]"
                    else "BLOCKED"
                )
                if name != "execute_command":
                    active = await self.env.sandbox.get_sandbox_status(
                        data["sandbox_id"]
                    )
                    checks["sandbox"] = (
                        "PASSED" if active["status"] == "RUNNING" else "FAILED"
                    )
            elif name in {"list_files", "search_files"}:
                listing = self.env.files.scan(
                    r.arguments.get("path", "."), r.arguments.get("query")
                )
                checks["listing"] = "PASSED" if sanitize(listing) == data else "FAILED"
            elif name == "podman_status":
                checks["rootless"] = (
                    "PASSED" if data.get("available") is True else "FAILED"
                )
            elif name not in {"verify_tests", "execute_tests"}:
                checks["response"] = (
                    "PASSED"
                    if (
                        data
                        or out.stdout
                        or name
                        in {
                            "detect_dependencies",
                            "list_dependencies",
                            "detect_package_manager",
                        }
                    )
                    and data.get("ok", True) is not False
                    else "BLOCKED"
                )
            return {"phase": "evidence"}

        async def changes(state):
            dest = paths[-1]
            if old:
                report.details["syntax_before"] = syntax(paths[0], old[0])[0]
            if name != "delete_file" and checks[name] == "PASSED":
                statuses, issues = await self._check_code(dest)
                checks.update(statuses)
                report.findings.extend(issues)
            delta = self.regression.generate_regression_report(baseline, paths)
            report.details["regression"] = delta
            if (
                delta["unexpected"]
                or delta["removed_interfaces"]
                or delta["signature_changes"]
            ):
                checks["regression"] = "PARTIALLY_PASSED"
            checks["tests"] = "SKIPPED"
            if name == "update_file" and "FAILED" not in checks.values():
                if Path(dest).suffix in {".go", ".js", ".ts"}:
                    child = r.model_copy(
                        update=dict(
                            execution_id=uid(),
                            tool_name="verify_code",
                            arguments={"path": dest},
                            approval_required=True,
                            sandbox_required=True,
                        )
                    )
                    result = await self.env.execute(child)
                    checks["compilation"] = result.verification.get("status", "BLOCKED")
                    report.details["code_execution_id"] = child.execution_id
                    if checks["compilation"] != "PASSED":
                        checks["compilation"] = (
                            "BLOCKED"
                            if checks["compilation"] == "SKIPPED"
                            else checks["compilation"]
                        )
                        return {"phase": "changes"}
                runner = self.related_runner(dest)
                if runner:
                    child = r.model_copy(
                        update=dict(
                            execution_id=uid(),
                            tool_name="verify_tests",
                            arguments={"runner": runner},
                            approval_required=True,
                            sandbox_required=True,
                        )
                    )
                    result = await self.env.execute(child)
                    checks["tests"] = result.verification.get("status", "BLOCKED")
                    report.details["test_execution_id"] = child.execution_id
                    report.details["tests"] = result.verification.get(
                        "details", {}
                    ).get("tests", {})
                    if checks["tests"] == "SKIPPED":
                        checks["tests"] = "BLOCKED"
                    if not await self._check_file_changes(r, out, old[2]):
                        checks[name] = "FAILED"
            return {"phase": "changes"}

        async def tests(state):
            if name == "execute_tests":
                runner = {"pip": "pytest", "go": "go", "npm": "jest"}[
                    r.arguments["manager"]
                ]
                data["tests"] = TestEngine.collect_test_results(
                    runner,
                    dict(stdout=out.stdout, stderr=out.stderr, exit_code=out.exit_code),
                ).model_dump()
                data["tests"]["duration"] = (
                    datetime.now(out.started_at.tzinfo) - out.started_at
                ).total_seconds()
            summary = TestSummary.model_validate(data["tests"])
            checks["tests"] = summary.status
            report.details["tests"] = summary.model_dump(
                exclude={
                    "trace",
                    "names",
                    "passed_names",
                    "failures",
                    "failure_messages",
                }
            )
            report.details["regression"] = self.regression.compare_test_results(
                (r.working_directory, summary.runner, r.arguments.get("path", "")),
                summary,
            )
            return {"phase": "tests"}

        graph = StateGraph(VerificationState)
        for node in (evidence, changes, tests):
            graph.add_node(node.__name__, node)
        graph.set_entry_point("evidence")
        graph.add_conditional_edges(
            "evidence",
            lambda state: (
                "changes"
                if paths
                else "tests"
                if name in {"verify_tests", "execute_tests"}
                else END
            ),
        )
        for node in ("changes", "tests"):
            graph.add_edge(node, END)
        try:
            await graph.compile().ainvoke({"phase": "start"})
        except Exception as exc:
            checks["evidence"] = "BLOCKED"
            report.details["error"] = type(exc).__name__
        return self.publish(report)

    async def persist(self, r, out):
        key = r.execution_id
        self.baselines.pop(key, None)
        if not out.verification:
            status = (
                "BLOCKED"
                if out.approval in {"EXPIRED", "REJECTED", "CANCELLED"}
                or out.security.get("outcome") == "DENY"
                else "FAILED"
            )
            report = self.publish(
                Report(execution_id=key, checks={"execution": status})
            )
            out.verification = report.model_dump()
        store = self.env.context.store

        async def save(table, record, id=key):
            await store.write(table, id, sanitize(dict(record, execution_id=key)))

        await save("verification_runs", out.verification)
        for finding in out.verification["findings"]:
            await save("verification_findings", finding, finding["finding_id"])
        for field, table in (("tests", "test_runs"), ("review", "code_reviews")):
            if field in out.result and r.tool_name in {
                "verify_tests",
                "execute_tests",
                "review_code",
            }:
                await save(table, out.result[field])
        recovery = self.env.executor.recovery
        if out.recovery or key in recovery.parents:
            await save(
                "recovery_attempts",
                dict(
                    plan=out.recovery,
                    parent=recovery.parents.get(key),
                    status=out.status.value,
                ),
            )
