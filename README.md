# Harness | CLI, orchestration, context and tools

**Plain requests run the simulation.** Use [Stage 4 tools](#stage-4-tools) for real operations. Choose a dedicated workspace before approving changes.

Harness analyzes natural-language requests through the configured model provider. Stage 2 turns the resulting analysis into a dependency graph and simulates task execution locally. **The demo never edits project files, executes commands or starts containers.** Model requests and normal application logging still occur.

## Stage 5 verification and guardrails

See [Stage 5 setup and examples](STAGE5.md) for approval rules, sandbox checks and recovery. Use `/verify` to see recent evidence, `/test-all unittest` for a Python standard-library suite and `/review path.py` for advisory model feedback. If you use PostgreSQL, apply the [Stage 5 migration](supabase/migrations/20261222104443_harness_verification.sql) after Stage 4 before starting this version.

## Features (Stage 1)
- **Interactive CLI** built with `rich` and `prompt_toolkit` (including `/multiline` mode).
- **Centralized Model Gateway** supporting **Ollama**, **Qwen** and **DeepSeek** via LangChain.
- **9-Node LangGraph Request Analyzer** (`receive_prompt` -> `normalize_prompt` -> `analyze_intent` -> `extract_entities` -> `identify_operations` -> `analyze_complexity` -> `identify_constraints` -> `validate_analysis` -> `finalize_request`).
- **Pydantic v2** structured validation.
- **Token & Context Monitoring** distinguishing estimated vs. provider-reported usage.
- **In-Memory Session Management** (ready for future Supabase persistence).
- **Structured JSON Logging** saved to `logs/harness.log`.

## Project layout

- `main.py` loads configuration and starts the terminal.
- `cli/` handles input, commands, display and session history.
- `ai/` contains the model gateway and request analysis. Follow the steps in `analyzer.py` to their implementations in `nodes.py`.
- `shared/` provides configuration, logging, IDs and token utilities.
- `tests/` covers analysis, CLI, orchestration, context and recovery.

Run commands from the project root so Python can find the namespace packages.

## Stage 2

The implementation stays in four flat modules under `ai/` alongside the original analyzer.

| Module | Responsibility |
| --- | --- |
| `planner.py` | Convert a completed `AnalysisResponse` to an immutable plan. Validate task IDs, dependency references and cycles. |
| `agents.py` | Register nine demo profiles, match all required capabilities and route messages through execution-specific task mailboxes. |
| `processes.py` | Track one logical asyncio process per attempt. Only owned asyncio workers can be cancelled. No OS PID is needed. |
| `orchestrator.py` | Run the LangGraph prepare, monitor and finalize steps. Manage a priority queue, progress, errors, retries and cancellation. |

The planner uses Stage 1 operations directly. It infers ordering for repeated targets where possible and adds inspection steps for complex changes. An empty operation list produces one intent task. Approval is required for flagged changes, write actions and recognized modifying capabilities. Declining blocks the plan. Unsupported capabilities block affected tasks and their dependents. The planner does not make another model call.

### Example session

Ask Harness to read main.go, review it and update the connection logic. The actual plan depends on the analyzer. One possible simulated run looks like this.

```text
SIMULATION ONLY
1. read         Read main.go
2. review       Review connection logic       after read
3. inspect-fix  Inspect main.go and constraints after review
4. fix          Update connection logic       after inspect-fix (approval required)
Approve simulation only? [y/N] y
Demo <execution-id> | COMPLETED | 4/4 complete
```

Use `/plan` for prerequisites, `/agents` for availability, `/tasks` for assignments, `/processes` for attempts, `/execution` for progress and `/errors` for failures. Use `/cancel` or `/cancel <execution-id>` during a demo. Reset and exit cancel unfinished work. Only one execution runs at a time. Live workers remain in memory. Stage 3 can persist their state and results.

### Python interface

```python
from ai.orchestrator import Orchestrator

async def preview(response):
    demo = Orchestrator()
    demo.initialize()
    try:
        plan = demo.create_plan(response)
        if plan.approval_requirements:
            return plan  # Show the exact plan and collect approval before execution.
        return await demo.execute_plan(plan)
    finally:
        await demo.shutdown()
```

Use `await demo.submit_request(response)` for combined planning and execution. For background work, `job = demo.start(plan, approved=True)` is appropriate only after approval. Inspect `demo.get_execution()`, `get_execution_status()`, `get_task_status(task_id)`, `get_agent_status(agent_id)`, `get_process_status(process_id)` and `get_execution_errors()`. Call `demo.cancel_execution(demo.current_id)` and await the job to observe cleanup.

The default limits are 256 tasks, 32 agents, depth 3, five children per parent, 64 messages per mailbox and 60 seconds per workflow. Smaller priority numbers run first. One retry is allowed for transient connection or timeout failures on tasks that need no approval. Set limits on the Orchestrator constructor. Task and mailbox capacities are fixed. The async `runner(task)` callback is the integration point for controlled demo results. A future runner needs separate tool authorization and sandboxing. The registry, message bus and workers remain local.

## Installation

Use Python 3.11 or newer.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Configuration

For a new checkout copy `.env.example` to `.env`. Start Ollama and check `ollama list`. If the model is missing, run `ollama pull qwen3:4b`.

```env
MODEL_PROVIDER=ollama
MODEL_NAME=qwen3:4b
MODEL_BASE_URL=http://127.0.0.1:11434/v1
MODEL_API_KEY=
MODEL_TIMEOUT=180
MODEL_CONTEXT_WINDOW=4096
```

Ollama mode ignores cloud keys. Check the loaded context length with `ollama ps`. For a cloud model, choose `qwen` or `deepseek`, supply that provider's model and key and clear `MODEL_BASE_URL` to use its default endpoint.

### Connect Podman on Windows

Harness talks to Ollama directly on the host. Only sandbox tools need Podman.

1. Check `Get-Command podman` in PowerShell. If it is missing, install the CLI with `winget install --id RedHat.Podman --exact --source winget`. [Podman Desktop](https://podman-desktop.io/docs/installation/windows-install) is a separate optional application. After installation, close and reopen the terminal application and check `podman --version`.
2. Check `podman machine list`. If empty, run `podman machine init --rootful=false`. Start a stopped machine with `podman machine start`. Verify `podman info --format '{{.Host.Security.Rootless}}'` prints `true`.
3. For a Python sandbox, run `podman pull docker.io/library/python:3.12-slim`. Set `HARNESS_PODMAN_IMAGE=docker.io/library/python:3.12-slim` and `HARNESS_SANDBOX_NETWORK=0` in `.env`.
4. Restart Harness and enter `/tool podman_status`. To also verify container creation and mounts, enter `/tool execute_in_sandbox {"command":["python","--version"]}` and review the workspace before approving.

## Startup

```bash
python main.py
```

## CLI Commands
- `/help` — Display available commands
- `/multiline` — Enter multiline input mode (finish with `/end`)
- `/history` — Display session history
- `/last` — Display the previous request analysis
- `/context` — Display token and context usage
- `/model` — Display current model configuration
- `/status` — Display system and session status
- `/reset` — Reset current conversation
- `/clear` — Clear terminal display
- `/version` — Display application version
- `/exit` — Exit the application

## Running Tests

```bash
python -m pytest -v
```

## Stage 3 | Context, memory and recovery

Start with `python main.py`. The default store and LangGraph saver are in memory. They disappear at exit. Model analysis still requires the Stage 1 provider. The demo has no external tools.

| Module | Purpose |
| --- | --- |
| `ai/context.py` | Build a Pydantic context package for the assigned agent, select evidence, compress and count tokens. |
| `ai/memory.py` | Persist SessionManager messages, search conversations and manage temporary and approved memories. |
| `ai/storage.py` | Isolate records by identity, enforce versioned writes and select embedding and checkpoint providers. |
| `ai/checkpoints.py` | Validate lifecycle updates, record transitions, index native LangGraph checkpoints and inspect recovery eligibility. |

The terminal records conversation messages with their original IDs, timestamps and roles. Provider usage stays separate from estimates. Reset creates another session. It does not delete stored records. Use `ContextEngine.get_conversation_history(session_id, query)` for filtered history. Archiving prevents new messages. Deleting conversations or memories requires `confirm=True` within the connected scope.

The worker receives a planned task with `task.context` and a stable `task.operation_key`. The builder ranks relevant conversation excerpts by term overlap and recency, pins detected constraints and paths, and includes direct dependency results. Project data, messages, errors and file references come from the current analysis and execution. Agents receive a package, not database access. The default budget is the smaller of 4,096 estimated tokens and the configured context window. Old excerpts are grouped and summarized deterministically. Required evidence exceeding the budget stops the task. `summarize(..., use_model=True)` explicitly opts into the existing gateway.

### Commands

| Command | Behavior |
| --- | --- |
| `/memory` | Show up to ten visible temporary or project memories. |
| `/memory save Use pytest for this project` | Explicitly approve a reusable project memory. |
| `/context` | Show session usage and recent task estimates, sources and compression status. |
| `/state` | Show the current request, workflow, tasks and agents. |
| `/conversations` or `/conversations <session-id>` | List recent conversations and preview the selected history. |
| `/checkpoints` | Show recent checkpoint IDs, execution IDs and progress. |
| `/resume` then `/resume <execution-id>` | Inspect eligible demos and explicitly continue one. |

Temporary results default to a 24-hour lifetime and are scoped to session and execution. Expired and archived records are excluded from retrieval. Expiry is logical, so schedule physical retention separately where required. Long-term memories require explicit approval. Never enter credentials in prompts or memory commands. Pattern filtering is a precaution and cannot recognize all secrets.

### Supabase PostgreSQL setup

1. Install the updated requirements. Use a dedicated database or review existing schemas and roles before applying [the migration](supabase/migrations/20261222085101_harness_context.sql) once as a database administrator. It assumes pgvector lives in `extensions`. If installed elsewhere, adapt the schema qualification and search path first. It creates a private `harness` schema and a non-login role. No public Data API grants are needed.
2. Provision a separate restricted PostgreSQL login and a private checkpoint schema for each authenticated user and authorized project pair. The example below uses a placeholder role and UUIDs. Replace both UUIDs with verified identifiers. Set a strong login password through your database administration tooling. Do not reuse the login for another identity.

```sql
create role harness_example login nosuperuser nobypassrls in role harness_runtime;
create schema harness_example authorization harness_example;
revoke all on schema harness_example from public;
insert into harness.memberships(login,user_id,project_id)
values ('harness_example', '11111111-1111-4111-8111-111111111111',
        '22222222-2222-4222-8222-222222222222');
```

3. Supply `HARNESS_DB_DSN` to the trusted Python runtime using a secret manager. Use a direct TLS connection or session pooler with a verified server certificate. The private search path needs session affinity. Example format is `postgresql://harness_example:<encoded-password>@db.<project-ref>.supabase.co:5432/postgres?sslmode=verify-full&sslrootcert=<CA-file>`. Never use a service-role key, administrator login or shared end-user password. This implementation uses the authenticated database login and a trusted membership mapping. It does not implement a Supabase Auth sign-in UI. Keep the adapter server-side for untrusted clients.
4. Start Harness. The native async PostgreSQL saver runs its setup in the login's private schema. The seven application tables store validated payloads in JSONB with scoped primary keys, timestamps, indexes, foreign keys and forced RLS. State and transition writes share a transaction. Checkpoint metadata references the native saver by thread and checkpoint ID.
5. Optional semantic search uses a separate LangChain embedding client. Configure `HARNESS_EMBEDDING_KEY`, model, version and URL from `.env.example` only if authorized to send approved memory content and task queries to that provider. The database expects 1,536 dimensions. Keep version identifiers unique across providers. Re-embed memories when changing collections. Other dimensions require a migration. Without a key, keyword, importance and recency ranking remain available.

### Recovery and verification

LangGraph stops at planning and task-group boundaries to persist a native snapshot and journal the validated lifecycle changes. The next group starts after that checkpoint. The last complete boundary is the recovery unit. In-flight simulated work since that boundary may repeat. No external action, custom runner or plan requiring approval is resumed. Unknown process ownership, changed checkpoint metadata, stale claims and mismatched state block continuation. The CLI never auto-resumes. A failed claim or incomplete persistence may require manual inspection.

For a controlled restart test use `Orchestrator(context=engine, pause_after_wave=True)` with two dependent read-only tasks. Close the store, reopen the same scoped database, and call `await Orchestrator(context=new_engine).resume_execution(execution_id)`. The first assignment and result remain in the restored execution.

Run `python -m pytest -q` for offline checks. Supply `HARNESS_TEST_DSN` only for an isolated, migrated test database. This enables the PostgreSQL, pgvector, conversation and restart integration test. It writes synthetic records including checkpoint history. No live chat or embedding credentials are required.

## Stage 4 tools

Run `python -m pip install -r requirements.txt` and `python main.py` from the trusted Harness installation. Set `HARNESS_WORKSPACE` to the absolute project directory to authorize. The default is the current directory. Work in a dedicated checkout without credentials or untrusted concurrent writers. If using PostgreSQL, apply [the Stage 4 migration](supabase/migrations/20261222090850_harness_tools.sql) after Stage 3 before starting. Leave the DSN blank for in-memory development.

### Choosing an execution path

- Plain text continues to use simulated agents.
- `/run Read main.py` and `/run Explain hello.py` recognize a single filename locally. For reads, inspections, explanations and reviews, Harness checks the workspace root first and searches allowed subfolders for a bare filename if needed. Choose a number for duplicate names or press Enter to cancel. An explicit path such as `src/hello.py` selects only that location. Explanation uses the configured model after approval. Harness maps the resulting operations to a plan and asks for approval of each exact tool request. Supported mappings cover file reads, inspection, review, explanation, deletion, running a source file and installing a named dependency with a known language. Ambiguous operations require explicit arguments. This is not an autonomous project generator.
- `/tool NAME JSON` selects one operation directly without an analyzer call. JSON must be an object. Use `/tools` to list tools and `/tools NAME` for the schema. Read-only inspection can run without an approval prompt. Writes, model-assisted inspection, code, services, dependencies and remote calls require approval. The local operator is the trusted person at the terminal.
- `/tool-history`, `/executions`, `/processes`, `/servers`, `/sandboxes` and `/dependencies` show recent operations, current-process metrics, processes, servers, containers and manifests. Use `/tasks` and `/execution` for orchestrated work. Direct calls run in the foreground. The programmatic executor supports cancellation. Stage 3 recovery excludes real tool runs.

Try these commands one at a time in a disposable directory. The file examples make real changes if approved.

```text
/tools create_file
/tool create_file {"path":"example.py","content":"print('hello')"}
/tool inspect_file {"path":"example.py"}
/tool read_file {"path":"example.py"}
/tool update_file {"path":"example.py","content":"print('updated')"}
/tool execute_command {"command":["python","--version"]}
/tool podman_status
/tool execute_file {"path":"example.py"}
/tool execute_tests {"manager":"pip"}
/tool install_dependency {"manager":"pip","name":"fastapi"}
/tool start_server {"framework":"vite","port":5173}
/servers
/tool stop_server {"server_id":"<ID returned by start_server>"}
```

### Implementation map

| Module | Responsibility |
| --- | --- |
| `ai/tools.py` | Pydantic contracts, schema registry, permission checks, argument-specific approvals, LangGraph validation, execution and results |
| `ai/environment.py` | Host-owned catalogue, capability mapping, structured operation selection and resource cleanup |
| `ai/files.py` | File management, backups, directory and filename search, metadata, diffs, deterministic parsing and optional model review |
| `ai/terminal.py` | Exact host probes, async subprocess ownership, exit codes, bounded stdout and stderr, timeouts and cancellation |
| `ai/development.py` | pip/npm/Go manifests, dependency commands, runtime selection, source and test execution, server ownership and readiness |
| `ai/sandbox.py` | SandboxProvider contract and rootless Podman lifecycle |
| `ai/integrations.py` | Fixed HTTPS endpoints, MCP sessions and disabled-by-default discovered tools |
| `cli/harness.go` and `cli/ipc.py` | Optional one-shot JSON-lines client and backend |

Trusted application code creates an `Environment(root, context, approve, gateway)`. The callback is async and must explicitly return true for the exact request. Register trusted async functions with `registry.bind` or `register_tool(definition, handler)`. Use `list_tools`, `get_tool`, `get_tools_by_category`, `validate_tool`, `enable_tool`, `disable_tool` and `unregister_tool` to manage them. Duplicate names require an explicit replacement.

Use `await environment.execute(request)` for operator requests. Agents go through `await orchestrator.execute_tools(response, environment, calls, approved=...)` where calls maps every planned task ID to a tool name and arguments pair. A plan approval does not grant tool approval. The active agent, context, user and project must all authorize each operation. The executor validates the tool again after approval. It returns a ToolExecutionResult with duration, status, exit code, output, errors and artifacts. Use `cancel(execution_id)`, `get_execution_logs`, `get_tool_history`, `get_failed_executions` and `get_execution_metrics` on the executor. Always await `environment.close()` on shutdown.

The migration adds only the scoped tool_definitions, tool_executions, tool_approvals, execution_artifacts, managed_servers and sandboxes tables. They reuse Stage 3 membership policies. Logs omit argument values. Approval records contain the target and a digest of the exact operation. Large results use artifact records, with bounded previews for display. Treat logs, artifact storage and backups as private. Pattern filtering is not a guarantee that arbitrary source files are secret-free.

### Boundaries and setup

- File operations are limited to existing workspace directories, regular text files up to 512 KiB, UTF-8 or BOM-marked UTF-16. Hidden paths, traversal, links, reparse points, shared hardlinks and known sensitive names are refused. Destructive operations back up the original under `.harness-backups/`. Restore manually from the returned path. Code inspection uses Python AST, JSON and TOML parsers, with heuristics for other formats. Approving `explain_file` sends the selected source to the configured model.
- The host command tool accepts only Python, Go, Node and Podman version probes. There is no arbitrary host shell or interactive terminal. Only the trusted host may install adapters. Never expose the internal subprocess helper or manager objects to untrusted clients.
- Install rootless Podman separately, start its machine on Windows, and preload a trusted Linux image. Set `HARNESS_PODMAN_IMAGE` to that image, preferably pinned by digest. Harness does not pull images or install missing runtimes. The image needs sleep, mkdir, cp, sha256sum, sh, tail and the chosen runtime. It runs as UID 65534 with dropped capabilities, no new privileges, one CPU, 512 MiB of memory, 128 processes and a 256 MiB temporary filesystem.
- Podman receives a filtered read-only copy of the authorized folder, limited to 2,000 text files and 32 MiB. It works in a writable temporary copy. Reused containers see a snapshot. Remove the sandbox to refresh it after host edits. Package changes stay in the sandbox and disappear with it. A framework server starts in its own snapshot, so include its runtime and required dependencies in the image or prepare them separately. Python uses python and pytest, Go uses go, JS uses node, TypeScript uses tsx and C/C++ use cc/c++. pip check and go mod verify check consistency and integrity, not vulnerability databases.
- Networking is off by default. `HARNESS_SANDBOX_NETWORK=1` enables bridge networking for the session, including outbound access. Enable it only when explicitly authorized. Framework servers publish only on loopback. Without Podman, `/tool start_server {"framework":"static","port":0}` serves only index.html as inert text for local testing. A successful HTTP probe is required before readiness is reported.
- Configure API endpoints through the trusted Environment constructor as a mapping from service names to fixed HTTPS URLs and authentication headers. No destination or credentials are configured by default. For MCP use `await env.mcp.connect(name, url, headers)`, `await env.mcp.list_tools(name)`, then `env.mcp.register(name, remote)`. Review each schema and explicitly enable the selected tool. Network calls need approval. MCP and HTTP integration tests use synthetic services.
- The Go client runs from the trusted repository root with `go run cli/harness.go tools`. It sends one JSON object with name and arguments to `python -m cli.ipc`. The backend replies with an optional approval challenge and a final result. The client sends the approved execution ID or an empty ID for rejection. Use process environment variables for this client. Long-lived servers and sandbox sessions belong in the Python CLI.

### Verification

Run `python -m pytest -q`, `ruff check .`, `go vet cli/harness.go` and `python -m pip check`. To exercise all three migrations set `HARNESS_TEST_DSN` for a disposable, migrated database. The test suite uses temporary directories and synthetic inputs. Its fixture-only runtime provider checks exact source and commands before running tiny Python, Go and JavaScript fixtures. The offline pip case uses a locally generated wheel and a temporary package target. Production execution never falls back to those fixtures. See [Stage 4 verification](STAGE4.md) for the tested scope.
