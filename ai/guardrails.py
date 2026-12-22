"""Deterministic checks and single-use operator consent."""

import hashlib
import json
import re
from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field

from ai.agents import now
from ai.memory import clean
from ai.planner import uid

Risk = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class PolicyDecision(BaseModel):
    decision_id: str = Field(default_factory=uid)
    execution_id: str
    category: str
    allowed: bool
    risk_level: Risk
    approval_required: bool
    reason: str
    violated_policies: list[str] = []
    restrictions: list[str] = []
    outcome: Literal["ALLOW", "ALLOW_WITH_RESTRICTIONS", "REQUIRE_APPROVAL", "DENY"]


def evaluate(r, tool, workspace):
    name, args = r.tool_name, r.arguments
    category = {
        "file_write": "FILE_MODIFICATION",
        "file_delete": "FILE_DELETION",
        "dependencies": "DEPENDENCY_INSTALLATION",
        "terminal": "TERMINAL_EXECUTION",
        "network": "NETWORK_ACCESS",
        "server": "SERVER_OPERATION",
        "sandbox": "SANDBOX_MODIFICATION",
        "code": "TERMINAL_EXECUTION",
        "database": "DATABASE_MODIFICATION",
        "process": "PROCESS_TERMINATION",
        "credentials": "CREDENTIAL_ACCESS",
        "system": "SYSTEM_CONFIGURATION",
    }.get(tool.permissions[0], "READ")
    if name == "remove_dependency":
        category = "DEPENDENCY_REMOVAL"
    violations = []
    if category in {
        "SYSTEM_CONFIGURATION",
        "CREDENTIAL_ACCESS",
        "DATABASE_MODIFICATION",
    }:
        violations.append("Restricted operation")
    if clean(json.dumps(args)) != json.dumps(args):
        violations.append("Sensitive arguments")
    for field in ("path", "destination", "other"):
        if args.get(field) and hasattr(workspace, "path"):
            try:
                workspace.path(
                    args[field], base=workspace.directory(r.working_directory)
                )
            except Exception:
                violations.append("Workspace boundary or protected path")
            if re.search(
                r"(^|[\\/])(id_rsa|id_ed25519|credentials(?:\.json)?|.*\.(pem|key|pfx))$",
                args[field],
                re.I,
            ):
                violations.append("Credential file")
    if name == "execute_command":
        from ai.terminal import TerminalManager

        if TerminalManager(workspace).classify(args["command"]) != "read_only":
            violations.append("Host command denied")
    if name == "execute_in_sandbox":
        argv = args["command"]
        if not argv or re.search(
            r"(?i)(?:^|[/\s;|])(sudo|rm|mkfs|mount|shutdown|reboot|dd|kill|curl|wget|ssh)(?:\s|$)",
            " ".join(argv),
        ):
            violations.append("Restricted command")
    if name in {"install_dependency", "remove_dependency", "update_dependency"}:
        from ai.development import PACKAGE

        package = args["name"]
        if (
            len(package) > 180
            or ".." in package
            or not re.fullmatch(PACKAGE[args["manager"]], package, re.ASCII)
        ):
            violations.append("Invalid package name")
    restricted = tool.execution_mode == "sandbox"
    high = (
        category
        in {
            "FILE_DELETION",
            "FILE_MODIFICATION",
            "PROCESS_TERMINATION",
            "NETWORK_ACCESS",
            "DEPENDENCY_INSTALLATION",
            "DEPENDENCY_REMOVAL",
        }
        or restricted
        and tool.approval
        or "network" in tool.permissions
    )
    ask = bool(tool.approval or r.approval_required or high)
    return PolicyDecision(
        execution_id=r.execution_id,
        category=category,
        allowed=not violations,
        risk_level="CRITICAL"
        if violations
        else "HIGH"
        if high
        else "MEDIUM"
        if ask
        else "LOW",
        approval_required=ask and not violations,
        reason=", ".join(violations) or f"{category} within granted permissions",
        violated_policies=violations,
        restrictions=["Podman only"] if restricted else [],
        outcome="DENY"
        if violations
        else "REQUIRE_APPROVAL"
        if ask
        else "ALLOW_WITH_RESTRICTIONS"
        if restricted
        else "ALLOW",
    )


class Approval(BaseModel):
    approval_id: str = Field(default_factory=uid)
    user_id: str
    project_id: str
    request_id: str
    execution_id: str
    agent_id: str
    tool_id: str
    tool_name: str
    target: str
    risk_level: Risk
    operation_digest: str
    expires_at: datetime
    decision: Literal["PENDING", "APPROVED", "REJECTED", "EXPIRED", "CANCELLED"] = (
        "PENDING"
    )


class ApprovalManager:
    def __init__(self, scope, root):
        self.scope = scope
        self.root = str(root)
        self.records = {}

    def digest(self, r, tool):
        return hashlib.sha256(
            json.dumps(
                [self.scope, self.root, tool.model_dump(), r.model_dump()],
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def create_approval(self, r, tool, policy, seconds=60):
        if r.execution_id in self.records or not policy.allowed:
            raise ValueError("Invalid approval")
        user, project = self.scope
        item = Approval(
            user_id=str(user),
            project_id=str(project),
            execution_id=r.execution_id,
            request_id=r.request_id,
            agent_id=r.agent_id,
            tool_id=tool.tool_id,
            tool_name=r.tool_name,
            target=clean(str(r.arguments.get("path", ""))),
            risk_level=policy.risk_level,
            operation_digest=self.digest(r, tool),
            expires_at=now() + timedelta(seconds=seconds),
        )
        self.records[r.execution_id] = item
        return item

    def get_approval(self, key):
        item = self.records[key]
        if item.decision == "PENDING" and now() >= item.expires_at:
            item.decision = "EXPIRED"
        return item

    def decide(self, key, decision):
        item = self.get_approval(key)
        if item.decision == "PENDING":
            item.decision = decision
        return item

    def approve_operation(self, r, tool, actor):
        item = self.get_approval(r.execution_id)
        valid = (
            actor == item.user_id
            and actor != item.agent_id
            and self.digest(r, tool) == item.operation_digest
        )
        return self.decide(item.execution_id, "APPROVED" if valid else "REJECTED")

    def reject_operation(self, key):
        return self.decide(key, "REJECTED")

    def expire_approval(self, key):
        return self.decide(key, "EXPIRED")

    def cancel_approval(self, key):
        return self.decide(key, "CANCELLED")

    def list_pending_approvals(self):
        return [
            self.records[k]
            for k in self.records
            if self.get_approval(k).decision == "PENDING"
        ]


class RecoveryPlan(BaseModel):
    execution_id: str
    original_error: str
    category: str
    evidence: str
    recommendation: str
    checkpoints: list[str]
    retry_allowed: bool
    automatic: bool = False


REMEDIES = [
    (
        "RUNTIME",
        "unknown server_id",
        "Copy the server_id from /servers in the session that started the server. "
        "The execution ID and process ID are different.",
    ),
    (
        "PERMISSION",
        "permission|approval|denied|protected",
        "Check access and obtain fresh authorization.",
    ),
    (
        "TIMEOUT",
        "timed out|timeout|timed_out",
        "Check responsiveness and resource limits.",
    ),
    (
        "SYNTAX",
        "syntax|parse|jsondecode",
        "Inspect the reported location and correct the syntax.",
    ),
    (
        "COMPILATION",
        "compile|build|tsc",
        "Inspect compiler diagnostics and interfaces.",
    ),
    ("TEST", "test|assert", "Inspect failing cases and compare with the baseline."),
    (
        "DEPENDENCY",
        "module|dependency|package",
        "Check the manifest and sandbox inventory.",
    ),
    ("RESOURCE", "memory|disk|quota", "Check available resources and sandbox limits."),
    ("NETWORK", "network|connection|dns", "Check connectivity within policy."),
    (
        "SANDBOX",
        "podman|sandbox|image",
        "Check rootless Podman and the preloaded image.",
    ),
    ("RUNTIME", "runtime|traceback|nonzero", "Inspect the runtime trace and inputs."),
]
SAFE = {
    "read_file",
    "get_file_metadata",
    "podman_status",
    "check_server_health",
    "list_files",
    "verify_tests",
    "verify_code",
}


class Recovery:
    def __init__(self):
        self.pending = {}
        self.parents = {}
        self.attempts = {}

    def plan(self, r, out):
        error = clean(out.error or str(out.status))
        evidence = clean(
            " ".join(
                [
                    error,
                    out.stderr,
                    str(out.verification.get("details", {}).get("error", "")),
                    str(
                        [
                            k
                            for k, v in out.verification.get("checks", {}).items()
                            if v in {"FAILED", "BLOCKED"}
                        ]
                    ),
                    str(out.verification.get("findings", [])),
                ]
            )
        )
        category, action = next(
            ((c, a) for c, p, a in REMEDIES if re.search(p, evidence, re.I)),
            ("UNKNOWN", "Inspect the execution evidence before proceeding."),
        )
        allowed = (
            r.tool_name in SAFE
            and r.execution_id not in self.parents
            and out.security.get("outcome") != "DENY"
            and category != "PERMISSION"
            and out.status != "CANCELLED"
        )
        if allowed:
            self.pending[r.execution_id] = r.model_copy(deep=True)
        return RecoveryPlan(
            execution_id=r.execution_id,
            original_error=error,
            category="TEST_FAILURE"
            if category == "TEST"
            else category + "_ERROR"
            if category != "TIMEOUT"
            else category,
            evidence=evidence[:800],
            recommendation=action,
            checkpoints=out.artifacts.copy(),
            retry_allowed=allowed,
        )

    async def retry(self, env, key, evidence):
        if (
            not evidence.strip()
            or clean(evidence) != evidence
            or key not in self.pending
        ):
            raise ValueError("New evidence and eligible operation required")
        original = self.pending.pop(key)
        r = original.model_copy(update=dict(execution_id=uid(), approval_required=True))
        self.parents[r.execution_id] = dict(
            original=key, evidence=clean(evidence)[:400]
        )
        result = await env.execute(r)
        self.attempts[key] = result.execution_id
        return result
