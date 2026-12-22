# Stage 4 verification

The [README](README.md#stage-4-tools) describes setup, manager responsibilities, permissions, commands and example requests. Stage 5 is outside this implementation.

## Files added

```text
ai/
  tools.py          environment.py      files.py
  terminal.py       development.py      sandbox.py
  integrations.py
cli/
  harness.go        ipc.py
supabase/migrations/
  20261222090850_harness_tools.sql
tests/
  test_tools.py
STAGE4.md
```

## Existing files changed

| Files | Change |
| --- | --- |
| ai/orchestrator.py | Added per-run tool dispatch, assignment checks and result IDs. Real executions are excluded from demo recovery. |
| ai/storage.py | Extended the existing repository table allowlist. |
| cli/terminal.py and cli/display.py | Added explicit real execution, approval prompts, progress and diagnostics. |
| shared/logging.py | Added structured tool event fields. |
| requirements.txt | Added JSON Schema validation, HTTPX and the MCP Python SDK. |
| .env.example and .gitignore | Documented host settings and ignored backup files. |
| README.md | Added the Stage 4 guide. |

## Acceptance checklist

| Area | Result and evidence |
| --- | --- |
| Registry, validation, execution | Passed locally. 43 registered operations. Duplicate registration, invalid arguments, disabled tools and execution replay tested. |
| Policy and approval | Passed locally. Denied writes, changed approval arguments, revoked tools, missing permissions, unsupported host commands, traversal and hardlinks tested. |
| File management | Passed locally. Create, read, update, backup, rename, deletion, binary rejection and invalid encoding checked on temporary files. |
| Terminal | Passed locally. stdout, stderr, exit codes, cancellation and timeouts exercised. |
| Dependencies | Detected pip, npm and Go manifests. Installed a synthetic wheel offline in a temporary directory. Full package-manager mutations in Podman still need live validation. |
| Code | Python, Go and JavaScript fixtures ran. Go compile errors and Python runtime errors verified. TypeScript, C and C++ command selection tested with a mock. |
| Servers | Loopback static preview verified, including readiness, a port conflict, logs and cleanup. Framework servers inside Podman remain unverified. |
| Podman | Unavailable locally. Mock checks cover lifecycle, mount filtering, resource flags, network isolation and rejection of foreign container IDs. No live container was created. |
| HTTP and MCP | Mock transport and synthetic MCP session verified. No real endpoints, external credentials or live model calls used. |
| Context, state and orchestration | Mocked model responses passed through the actual analyzer, orchestrator, agent, execution graph, temporary file read, CLI and native checkpoint path. |
| Database and audit | Both migrations applied to a disposable local PGlite PostgreSQL fixture with pgvector. Approval persistence, tool status, artifact references and RLS rejection of a foreign write verified. No hosted project was migrated. |
| Go interface | Built the optional client, discovered tools, declined a write, approved a different request and read the resulting temporary file through JSON IPC. |
| Regression tests | 68 tests passed with the database fixture enabled, including all 48 prior tests and 20 Stage 4 tests. Ruff, pip dependency checks and Go vet passed. |

## Remaining validation

The host has no Podman executable. Live isolation, framework readiness, language images, network policy and package operations inside real containers still need testing on a rootless Podman machine. An approved staging Supabase login and test endpoints are needed for hosted database and external-service acceptance. The test results above do not certify those environments.

The CLI maps a limited set of analyzed operations. It refuses incomplete plans instead of generating file contents or executing arbitrary model-produced commands. There is no general interactive shell. Use the explicit tool interface for unsupported natural-language mappings.
