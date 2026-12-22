# Stage 5 verification and guardrails

## Try it locally

Start Harness from the trusted installation with `python main.py`. Set `HARNESS_WORKSPACE` to an isolated project directory. Use an existing rootless Podman machine and a trusted, preloaded `HARNESS_PODMAN_IMAGE`. A standard Python image includes unittest. For pytest, Ruff, mypy, Go, Node, Jest, Vitest, ESLint or tsc, provide a trusted image with the required commands on PATH and the project dependencies available. Harness never pulls a tool image or installs analyzers for verification.

For a disposable project without a file named test_demo.py, try these at the Harness prompt. Each approval applies to the displayed operation only.

```text
/tool podman_status
/tool create_file {"path":"test_demo.py","content":"import unittest\nclass Demo(unittest.TestCase):\n    def test_sum(self): self.assertEqual(1+1,2)\n"}
/verify test_demo.py
/test unittest test_demo.py
/test-all unittest
/review test_demo.py
/verify
/security
/approvals
/regressions
/recovery
```

| Command | Effect |
| --- | --- |
| `/verify [path]` | List recent reports or check syntax and available analyzers on a file. |
| `/review [path]` | List reviews or request read-only model advice. For task details use `/tool review_code {"path":"app.py","requirements":"Keep the public API"}`. |
| `/test runner path` | Select a test file or directory. Go file selection runs its package. |
| `/test-all runner` | Run the suite. Choose pytest, unittest, go, jest or vitest. Default is pytest. |
| `/security` | Show policy decisions, risk and restrictions. |
| `/approvals`, `/pending-approvals` | Show final decisions or current in-process requests. The interactive prompt waits for an answer, so pending requests are normally empty. |
| `/regressions` | Inspect changed files, affected modules, public names and test comparisons. |
| `/recovery` | Inspect failure evidence and plans. |
| `/recovery ID evidence` | Request one new, separately approved execution for an eligible failed check. Include what changed, such as a restored file. |

## What success covers

The Stage 4 executor checks permissions, context, deterministic policy, exact arguments, expiry and handler identity before dispatch. Approval includes the workspace, request, user and project scope, and tool definition in a digest. Final consent is recorded before execution. Rejected or cancelled operations stop. The policy is enforced by the host. The model cannot grant permission.

A file operation verifies the requested effect against the workspace. Python, JSON, YAML and basic HTML checks inspect proposed text before a write. The verifier rereads the resulting file. Invalid proposed syntax prevents the write. For updates with discoverable tests, Harness requests separate consent for the matching language suite. Go, JavaScript and TypeScript updates can request a compiler check first. Creating a file verifies its effect and supported local syntax. Use explicit checks for extended analysis. A failed or declined follow-up can leave the approved edit on disk. Inspect the reported Stage 4 backup before deciding whether to restore it.

Tests and external analyzers use fresh, offline Podman snapshots. A zero exit without test evidence cannot pass. A missing optional analyzer is marked SKIPPED. A missing required compiler blocks compilation. A passing syntax check says nothing about skipped tools. Commands with no verifiable output can be blocked even after exit zero. Runtime checks establish output and container state, not application correctness. HTTP readiness uses a separate health probe. Shutdown verification requires a refused TCP connection on the managed loopback port. An open port fails verification and an inconclusive probe blocks it. Package mutations recheck the sandbox inventory.

Review uses the configured ModelGateway and bounded, sanitized excerpts. A successful review operation means the response was structured. Findings remain advisory. Review never applies fixes. A Git workspace supplies a diff against the HEAD blob when available. Other change evidence uses bounded workspace snapshots. Detection of public interfaces and required parameters is Python-specific. Dependencies use token matching. A change by itself does not prove a regression. Test baselines compare named cases for the same suite and selector during the current process. Each named case is compared separately, even when the earlier suite contained failures or skips. Only previously passing cases count as new failures. A skipped case supplies no passing baseline. Go test names include the package.

## Architecture and data

| Files | Responsibility |
| --- | --- |
| New `ai/verification.py` | Report models, syntax, external checks, test parsing, verification registry and conditional LangGraph workflow. |
| New `ai/review.py` | Structured model review, snapshot comparison, impact and regression evidence. |
| New `ai/guardrails.py` | Policy decisions, approval lifecycle, failure classification and bounded recovery. |
| Updated `ai/tools.py`, `ai/environment.py`, `ai/development.py` | Tool registration, approvals, preflight, verification and test invocations. |
| Updated `ai/orchestrator.py`, `ai/storage.py` | Task summaries, failure propagation and scoped history. |
| Updated `cli/terminal.py`, `cli/display.py`, `cli/ipc.py` | Commands, help, approval details and Go bridge. |
| Updated `requirements.txt`, `README.md` | YAML support and startup guidance. |
| New `tests/test_verification.py` | Temporary workspaces, deterministic fixtures, local HTTP and CLI integration. |

Apply [the Stage 5 migration](supabase/migrations/20261222104443_harness_verification.sql) after Stages 3 and 4 if using PostgreSQL. It adds verification_runs, verification_findings, test_runs, code_reviews, security_decisions and recovery_attempts. Each table references the scoped tool execution and enforces membership-based row-level security. Runtime access is insert and select only. Existing tool_approvals and execution_artifacts remain in use. Without a DSN, history lasts for the process. Recovery and pending consent never resume automatically.

Programmatic callers use `environment.execute(request)`. Retrieve the report through `await environment.checks.verify_execution(execution_id)` or the matching verify_file_changes, verify_code, verify_tests, verify_server or verify_dependencies method. These methods read execution-time evidence without repeating operations. For a fresh check use a new tool request. The orchestrator receives bounded task summaries and stops on failed, partial or blocked verification.

## Limits and validation

Discovery scans up to 500 workspace entries. Snapshot analysis has a 4 MB budget and excludes protected or unreadable files. HTML checks are basic. Test and analyzer output formats vary by version. Unrecognized or truncated test output cannot establish a pass. Runner output is evidence from project code, which can be misleading. The sandbox, host permissions and approval checks remain necessary. Use dedicated workspaces without secrets or competing writers. Recovery only permits one human-approved retry of selected read or verification operations. It never rolls back an edit or installs dependencies automatically.

Run `python -m pytest -q`, `ruff check .`, `go vet cli/harness.go` and `python -m pip check`. Set HARNESS_TEST_DSN only for an isolated migrated test database. The two database integration tests skip without it. The Stage 5 local run passed 90 tests with all migrations applied in a disposable PGlite fixture. Ruff, Go vet and pip check passed. Live rootless Podman executed hello.py and one unittest and checked Python syntax. The Python image lacked Ruff and mypy. Model responses and external analyzer diagnostics use fixtures. Live Podman smoke testing is separate.

## Completion checklist

- [x] Verification evidence and conditional routing
- [x] Code checks and sandbox test runners
- [x] Read-only structured model review
- [x] Change and test baselines
- [x] Security decisions and exact scoped approvals
- [x] Failure classification and limited recovery
- [x] Orchestrator, scoped storage, migration and CLI integration
- [x] Automated regression tests and local setup documentation
