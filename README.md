# Skyre

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Skyre CI](https://github.com/sanjaykumarbollam21/skyre/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjaykumarbollam21/skyre/actions/workflows/ci.yml)

[Features](#key-features) · [Demo](#demo-in-action) · [Quick Start](#quick-start) · [Configuration](#configuration) · [CLI & API](#usage-and-cli-commands) · [Architecture](#architecture) · [Security](#security-and-permissions)

## Project Overview

**Skyre** is a personal, workspace-scoped AI software engineering assistant built with **LangGraph**, **LangChain**, and **Google Gemini** (`google_genai:gemini-3.5-flash-lite` by default), with optional Bring-Your-Own-Key (BYOK) support for **OpenAI**, **OpenRouter**, and **Anthropic**.

Designed for developers who want local AI coding assistance without sacrificing explicit control, Skyre combines repository intelligence, dependency-aware planning, human-in-the-loop (HITL) approvals, workspace isolation, verification, and SQLite-backed session recovery.

Skyre is available through an interactive **Rich CLI** and a **localhost FastAPI service**.

### Core engineering principles

- **Controlled execution:** Risky operations require explicit human approval.
- **Workspace isolation:** File and repository operations are scoped to the selected workspace.
- **Verifiable changes:** Code changes can be inspected through diff previews and checked with automated verification.
- **Recoverable sessions:** SQLite checkpoints preserve thread state across restarts.
- **Provider flexibility:** Gemini remains the default, while alternative providers can be configured optionally.

## Demo in Action

Skyre was tested against a disposable task-board repository containing two intentional defects.

The workflow involved inspecting failing tests, identifying root causes, creating a structured plan, requesting approval for each code change, and verifying the fixes with the complete test suite.

### 1. Human-in-the-loop approval

Skyre presented the proposed changes before modifying either file.

**Fixing combined status and priority filtering**

![Skyre approval preview for the task filtering fix](docs/images/approval-store.png)

**Fixing remaining-hours calculation**

![Skyre approval preview for the remaining-hours fix](docs/images/approval-reporting.png)

### 2. Automated verification

Both defects were fixed, and the complete demo test suite passed.

**5 passed, 0 failed.**

![Skyre demo test results](docs/images/demo-tests-passed.png)

### 3. Execution reporting

Skyre's `/changes` and `/report` commands provide turn-level change tracking and execution summaries.

![Skyre execution report and change tracking](docs/images/demo-execution-report.png)

*These screenshots show a real demonstration using a separate disposable workspace, not a simulated terminal transcript.*

## Key Features

### AI coding and repository intelligence

- **Workspace-scoped filesystem tools:** `read_file`, `write_file`, `edit_file`, `glob_search`, and `grep_search`, confined to the active `WORKDIR`.
- **Repository analysis:** AST-based, non-executing `project_overview` and `python_outline`.
- **Code navigation:** `repo_map`, `import_graph`, `symbol_search`, `symbol_references`, and `impact_analysis`.
- **Read-only Git inspection:** `git_status`, `git_diff`, and `git_log`, with repository hook/include neutralization.

### Planning and controlled execution

- **Dependency-aware planning:** `create_plan`, `update_plan_step`, `get_plan`, and `clear_plan`.
- Structured plan steps support dependencies, advisory target files, and suggested verification.
- **Human-in-the-loop approvals:** Explicit approval for risky operations, with options to approve once, allow an exact call within the current thread and process, or deny.
- **Pre-approval diff previews:** File snapshots, same-file conflict detection, and review before editing.
- **Terminal execution:** Approval-gated commands running in the selected workspace with restricted subprocess environment and secret redaction.

### Verification and reliability

- Static syntax verification through `verify_syntax`.
- Read-only `run_pyright` and `run_ruff` analysis.
- Approval-gated `run_pytest`.
- Bounded transient LLM retries and structured execution reports.
- SQLite-backed persistence and restart recovery.
- SHA-256-verified rollback through `/rollback`.
- Context compaction that preserves important verification and error information.

### Runtime and developer experience

- Multi-provider BYOK support with runtime `/provider` and `/model` switching.
- Masked temporary API key entry.
- Portable checkpoint message projection.
- Per-thread execution locking and runtime lifecycle gating.
- CLI commands for status, diagnostics, traces, changes, reports, and recovery.
- Optional voice dictation, text-to-speech, and multilingual support.

## Quick Start

### Prerequisites

- Windows PowerShell
- Python 3.13+ (verified on Python 3.15.2)
- Git (required for Git inspection tools)

### 1. Clone the repository

```powershell
git clone https://github.com/sanjaykumarbollam21/skyre.git
cd skyre
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Activation is optional. You can invoke `.venv\Scripts\python.exe` directly instead.

### 3. Install dependencies

Without activating `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
```

Or inside an activated `.venv`:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.lock
```

The lockfile contains pinned dependencies used for verification and CI, including the supported model providers, FastAPI/Uvicorn, pytest, Pyright, and Ruff.

Alternatively, install the minimum runtime dependency bounds:

```powershell
pip install -r requirements.txt
```

### 4. Configure credentials

Create `.env` from the example:

```powershell
Copy-Item .env.example .env
```

Configure the API key for your selected provider.

- **Default Gemini setup:** Set `GOOGLE_API_KEY`.
- **OpenAI:** Set `OPENAI_API_KEY` when selecting OpenAI.
- **OpenRouter:** Set `OPENROUTER_API_KEY` when selecting OpenRouter.
- **Anthropic:** Set `ANTHROPIC_API_KEY` when selecting Anthropic.

Only the selected provider's key is required. Additional provider keys are optional.

Never commit `.env`.

### 5. Launch Skyre

Start the interactive CLI:

```powershell
.\.venv\Scripts\python.exe skyre.py
```

Or start the localhost API:

```powershell
.\.venv\Scripts\python.exe api.py --workdir .\my_project --port 8000
```

Open the interactive API documentation at:

`http://127.0.0.1:8000/docs`

### Troubleshooting

- **Python version mismatch:** Check `python --version` (Python 3.13+ required). If multiple Python versions are installed, use `py -3.13 -m venv .venv`.
- **PowerShell blocks activation:** Activation is optional when invoking `.\.venv\Scripts\python.exe` directly. Alternatively, allow it for the current session with `Set-ExecutionPolicy -Scope Process Bypass`.
- **Missing `.env` or wrong directory:** Run from the repository root (`cd skyre`) so `.env` and `.\.venv\Scripts\python.exe` resolve correctly, and run `Copy-Item .env.example .env`.
- **Missing provider key:** Startup fails if the selected provider's API key is unset (`GOOGLE_API_KEY` by default for Gemini, or the key matching `SKYRE_PROVIDER` / `--provider`). Switch providers interactively with `/provider` or `/model`.
- **Unsupported provider/model combination:** Conflicting prefixes (for example `--provider openai` with a `google_genai:...` model) are rejected at startup. Check supported providers with `/provider` or specify a compatible model with `--model` / `/model <model>`.
- **Dependency problems:** Ensure Python 3.13+ inside `.venv`, upgrade `pip`, reinstall from `requirements.lock`, and verify with `.\.venv\Scripts\python.exe -m pip check`.
- **Workspace errors:** `--workdir PATH` must reference an existing, accessible directory; omit `--workdir` to use and auto-seed `./my_project`. Skyre rejects drive roots, Windows system directories, protected `.env` paths, and external symlinks/junctions.
- **Provider connectivity or quota issues:** Skyre performs bounded retries on transient rate limits (429), 5xx errors, and timeouts. If failures persist, check internet/proxy access, wait for quota reset, or switch providers with `/provider`. Use `/diagnostics` and `/trace` to inspect sanitized error categories.
- **API startup or port conflicts:** If `api.py` fails to bind on `127.0.0.1:8000`, pass another port (`--port 8001`). Run `.\.venv\Scripts\python.exe api.py --help` to inspect options without needing an API key, and check `http://127.0.0.1:<port>/health` once running.
- **Optional voice features:** Text-based coding workflows do not require voice features. `/voice` dictation requires a microphone, `ASSEMBLYAI_API_KEY`, and `sounddevice`/`soundfile`/`numpy`/`assemblyai`; English `/tts` uses local `pyttsx3`, while Telugu and Hindi `/tts` use `gTTS` and Windows MCI playback.

## Configuration

Environment variables are loaded from `.env`. See [`.env.example`](.env.example).

| Variable | Required | Purpose |
| --- | --- | --- |
| `GOOGLE_API_KEY` | Yes (for default `gemini`) | Google Gemini API key (default provider) |
| `OPENAI_API_KEY` | Only if `openai` selected | OpenAI API key for BYOK `--provider openai` / `/provider openai` |
| `OPENROUTER_API_KEY` | Only if `openrouter` selected | OpenRouter API key for BYOK `--provider openrouter` / `/provider openrouter` |
| `ANTHROPIC_API_KEY` | Only if `anthropic` selected | Anthropic API key for BYOK `--provider anthropic` / `/provider anthropic` |
| `SKYRE_PROVIDER` | No | Optional default provider (`gemini`, `openai`, `openrouter`, `anthropic`; defaults to `gemini`) |
| `SKYRE_MODEL` | No | Optional default model ID for the selected provider |
| `TAVILY_API_KEY` | No | Enables `tavily_search` web search (legacy `tavilyAPI` is also accepted) |
| `ASSEMBLYAI_API_KEY` | No | Enables `/voice` speech-to-text transcription via AssemblyAI (`universal-2`) |

The default model in [`config.py`](config.py) is:

`google_genai:gemini-3.5-flash-lite`

### Configuration precedence

1. Explicit CLI/API startup flags.
2. Existing shell environment variables.
3. `.env` values (`load_dotenv(..., override=False)`).
4. Built-in defaults.

### Persistent state

SQLite checkpoints are stored outside target workspaces:

`<repo_root>/.codingagent/checkpoints.db`

Checkpoint state is partitioned by canonical workspace ID and thread ID.

Project instructions (`CLAUDE.md`) and saved notes (`MEMORY.md`) are stored inside the active workspace.

## Usage and CLI Commands

### Launch options

```powershell
.\.venv\Scripts\python.exe skyre.py

.\.venv\Scripts\python.exe skyre.py --workdir C:\path\to\your\repo --thread feature-auth

.\.venv\Scripts\python.exe skyre.py --provider openai --model gpt-4o

.\.venv\Scripts\python.exe skyre.py --help
```

| Flag | Description |
| --- | --- |
| `--workdir PATH` | Scope operations to an existing directory. Defaults to `./my_project`, which is auto-seeded with starter files. |
| `--thread ID` | Resume or create a persisted conversation thread. |
| `--provider PROVIDER` | Select Gemini, OpenAI, OpenRouter, or Anthropic. |
| `--model MODEL` | Select a model compatible with the active provider. |
| `--help` | Display CLI options. |

### Slash commands

Available at the `[English] >` prompt:

| Command | Description |
| --- | --- |
| `/help [command]` | Show grouped commands or details for a command. |
| `/plan` | Show the active task plan. |
| `/changes` | Show files created or modified by the agent during the current turn. |
| `/rollback [file_path]` | Preview and confirm reverting a supported tracked file change. |
| `/report` | Show a concise current-turn execution report. |
| `/status` | Show model, workspace, thread, language, TTS, and feature modes. |
| `/diagnostics` | Show process, thread, and turn diagnostics. |
| `/trace` | Show current-turn execution trace events. |
| `/trace all` | Show retained thread trace history. |
| `/clear` | Clear active thread history, approvals, traces, and plan. |
| `/provider [p] [m]` | Inspect or switch providers and models. |
| `/model <model>` | Switch the model within the active provider. |
| `/lang` | Switch between English, Telugu, and Hindi. |
| `/voice` | Record and transcribe microphone input. |
| `/tts` | Toggle spoken responses. |
| `/exit` | Quit Skyre. |

**Temporary provider keys:** When switching via `/provider` to a provider whose key is not already configured in `.env` or the shell environment, Skyre prompts with a masked password input (`Prompt.ask(..., password=True)`). Entered keys remain in memory for the current session only and are never written to `.env`, workspace files, SQLite checkpoints, or logs.

Runtime provider switching is blocked while any thread has pending HITL approvals or interrupted operations.

## Local HTTP API

Skyre provides a localhost FastAPI service in [`api.py`](api.py), exposing non-interactive runtime services, HITL approvals, SQLite persistence, and per-thread locking.

### Start the server

```powershell
.\.venv\Scripts\python.exe api.py --workdir .\my_project --port 8000
```

With an alternative provider:

```powershell
.\.venv\Scripts\python.exe api.py --workdir .\my_project --provider openai --model gpt-4o --port 8000
```

### Readiness and documentation

- Health endpoint: `http://127.0.0.1:8000/health`
- Interactive OpenAPI documentation: `http://127.0.0.1:8000/docs`

Check readiness from PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Stop the server with `Ctrl+C`.

### Implemented endpoints

| Method and route | Purpose |
| --- | --- |
| `GET /health` | Return runtime readiness, `workspace_id`, `workdir`, `provider`, and `model`. |
| `POST /threads/{thread_id}/turns` | Run an agent turn (`{"prompt": "...", "recursion_limit": 25}`). |
| `GET /threads/{thread_id}/approvals` | Inspect pending HITL approvals. |
| `POST /threads/{thread_id}/resume` | Resume with `{"decisions": {"<call_id>": "yes" \| "always" \| "no"}}` or `{"resume_interrupted_tools": true}`. |
| `POST /threads/{thread_id}/rollback/preview` | Preview a tracked file rollback (`{"file_path": "..."}`) without modifying disk. |
| `POST /threads/{thread_id}/rollback/execute` | Execute an eligible rollback (`{"file_path": "..."}`) and update checkpoint state. |
| `GET /threads/{thread_id}/plan` | Inspect the current task plan (`has_plan`, `plan`, `formatted`). |
| `GET /threads/{thread_id}/changes` | Inspect current-turn tracked file changes and `summary`. |
| `GET /threads/{thread_id}/report` | Retrieve the formatted current-turn execution report. |
| `GET /threads/{thread_id}/diagnostics` | Retrieve structured process (`provider`, `model_name`, modes), thread, and turn diagnostics. |
| `GET /threads/{thread_id}/trace` | Retrieve thread trace events (`?current_turn_only=true\|false`). |
| `GET /threads/{thread_id}/progress` | Inspect live or checkpointed operation progress (`stage`, `status`, `pending_approval_count`, `recent_stages`). |
| `POST /threads/{thread_id}/clear` | Clear thread checkpoint, permission, and runtime trace state (preserves workspace files and other threads). |

### Typical API workflows

**Agent execution and approvals**

1. Submit a request through `POST /threads/{thread_id}/turns`.
2. If `status` is `"interrupted"`, inspect `pending_approvals` via `GET /threads/{thread_id}/approvals`.
3. Submit per-call decisions via `POST /threads/{thread_id}/resume` (stale or duplicate resumes, as well as cross-workspace isolation conflicts, return HTTP `409`).

**Rollback**

1. Call `POST /threads/{thread_id}/rollback/preview` with `{"file_path": "..."}` to inspect the diff and eligibility.
2. Review the proposed rollback.
3. Call `POST /threads/{thread_id}/rollback/execute` to revert the file on disk and update checkpoint state.

### API operational and security boundaries

- **Localhost and single-worker operation:** `api.py` binds exclusively to `127.0.0.1` with `workers=1` and supports one active workspace per process.
- **Host and CSRF protections:** Requests with `X-Forwarded-Host` or `Forwarded` headers, or untrusted `Host` headers, are rejected (`400`). Mutating routes (`POST`, `PUT`, `PATCH`, `DELETE`) enforce `Origin` and `Sec-Fetch-Site` checks (`403`) against browser cross-origin/CSRF requests while keeping local non-browser programmatic clients working.

## Architecture

Skyre uses a **LangGraph StateGraph** with persistent SQLite checkpointing through `WorkspaceScopedSqliteSaver`.

Checkpoint storage is located outside target workspaces at:

`CONFIG.base_dir/.codingagent/checkpoints.db`

### Execution flow

```mermaid
flowchart LR
    START((START)) --> llm[LLM]
    llm --> route{Route}
    route -->|No tool calls| END((END))
    route -->|Safe tool calls| tools[Tools]
    tools --> llm
    route -->|Risky tool calls| prepare_review[Prepare review]
    prepare_review --> human_review[Human review]
    human_review -->|Approved| tools
    human_review -->|Denied| approval_denied[Approval denied]
    approval_denied --> END
```

### Core components

- **Runtime context and workspace isolation:** `RuntimeContext` groups active runtime components, while `WorkspaceBoundGraph` enforces active-workspace checks and rejects stale or cross-workspace runtime access.
- **Human-in-the-loop execution:** `prepare_review` and `human_review` capture pre-approval file snapshots and diff previews, detect same-file batch conflicts, and pause execution for approval of risky tools.
- **Persistence and restart recovery:** SQLite checkpoints preserve messages, plans, change state, failure state, and trace state, partitioned by workspace and thread.
- **Recovery safeguards:** Pending approvals require explicit confirmation after restart. Interrupted tool execution also requires confirmation before resuming.
- **Context management:** `build_model_messages()` projects bounded conversation history, preserves important error and verification information, and compacts superseded duplicate read-only tool outputs.
- **Project memory and plan trust boundaries:** `CLAUDE.md`, `MEMORY.md`, and `task_plan` (`target_files`, `verification`) are treated strictly as untrusted/advisory context data and never override security rules or HITL approval requirements.

## Security and Permissions

Skyre is designed around explicit execution control and workspace boundaries.

### Workspace confinement

- File, analysis, Git, and terminal working-directory paths are validated against the active `WORKDIR`.
- External symlinks and junctions are checked.
- Protected `.env` and `.env.*` paths are blocked from file operations and relevant Git inspection.

### Approval requirements

The following operations require explicit approval:

- `write_file`
- `edit_file`
- `run_pytest`
- `terminal`
- `tavily_search`

Approval options:

- `1` — approve once.
- `2` — allow the exact normalized tool name and arguments for the current thread and process.
- `3` — deny.

The "Always" permission does not persist across process restarts.

### Execution boundaries

Approved `terminal` and `run_pytest` commands execute locally with the current Windows user's permissions.

**Skyre does not provide an OS-level subprocess sandbox.**

Unapproved `run_pyright` and `run_ruff` analysis uses trusted environment analyzers rather than untrusted workspace virtual-environment binaries.

### Additional safeguards

- Secret redaction in terminal, Git, repository analysis, and verification outputs.
- Restricted subprocess environments for analyzer execution.
- SQLite checkpoint storage (`.codingagent/checkpoints.db` and SQLite WAL/SHM sidecars) outside target workspaces.
- Untrusted data boundaries: `CLAUDE.md`, `MEMORY.md`, and `task_plan` (`target_files`, `verification`) are treated strictly as advisory context data and never bypass security or approval gates.
- On POSIX, Skyre applies `0700`/`0600` permissions to persistent state. On multi-user Windows hosts, restrict `.codingagent/` ACLs to your user account (for example: `icacls .codingagent /inheritance:r /grant:r "${env:USERNAME}:(OI)(CI)F"`).

## Testing and Development

### Install development dependencies

Install development tools (`pytest`, `pyright`, and `ruff`) on top of runtime requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

For exact pinned package versions from the lockfile (also used by CI):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip check
```

When updating `requirements.txt` or `requirements-dev.txt`, regenerate `requirements.lock` from a clean virtual environment (`pip freeze > requirements.lock`) and verify consistency with `pip check` and `pytest`.

### Run the test suite

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The automated test suite runs offline with mocked LLM calls and does not require live provider API keys.

### Static analysis

Run project-wide Ruff and Pyright checks using the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pyright --pythonpath .\.venv\Scripts\python.exe
```

Both `run_pyright` and `run_ruff` agent tools require Pyright and Ruff in Skyre's trusted project `.venv` (never an arbitrary virtual environment inside the target workspace) or as trusted `.exe` binaries on `PATH` (`.cmd`/`.bat` shims are rejected). `run_pyright` invokes Pyright with `--outputjson`, and `run_ruff` runs Ruff in check-only mode (`check --no-fix --output-format json`) via `python -I -m ...` or a trusted `.exe` binary so it never modifies source files automatically.

## Repository Structure

```text
repository/
├── skyre.py                # Main CLI, LangGraph orchestration, Rich UI
├── api.py                  # Localhost FastAPI service
├── config.py               # Configuration and workspace validation
├── setup_workspace.py      # Starter workspace initialization
├── agent/                  # Runtime, planning, HITL, recovery, reports
│   ├── approval_preview.py
│   ├── changes.py
│   ├── diagnostics.py
│   ├── errors.py
│   ├── messages.py
│   ├── permissions.py
│   ├── persistence.py
│   ├── planning.py
│   ├── prompts.py
│   ├── providers.py
│   ├── recovery.py
│   ├── reports.py
│   └── tracing.py
├── tools/                  # Workspace-scoped tools
│   ├── analysis.py
│   ├── filesystem.py
│   ├── git.py
│   ├── repo_index.py
│   ├── terminal.py
│   └── verification.py
├── memory/                 # Project instructions and saved memory
├── voice/                  # Dictation and text-to-speech
├── tests/                  # Automated test suite
├── requirements.txt
├── requirements-dev.txt
├── requirements.lock
├── .env.example
├── .gitignore
├── README.md
└── LICENSE
```

## Current Limitations and Roadmap

### Current limitations

- **Single active workspace per process:** The runtime isolates the selected workspace but does not concurrently execute multiple workspaces in one process.
- **Windows-first support:** Development and CI target Windows PowerShell and Python 3.13+. POSIX support is partial.
- **No OS-level subprocess sandbox:** Approved terminal and pytest execution use the current user's OS permissions.
- **Local API trust boundary:** The API binds to `127.0.0.1` and applies Host, Origin, and Sec-Fetch-Site checks, but does not provide per-user HTTP authentication for untrusted local accounts.
- **Supply-chain scanning:** CI uses pinned dependencies and `pip check`, but automated `pip-audit` CVE scanning and `--require-hashes` are not yet configured.

### Future direction

Potential improvements include:

- Concurrent multi-workspace isolation.
- Optional local bearer-token authentication.
- OS-level command sandboxing.
- Automated dependency vulnerability and hash verification in CI.

## License

Skyre is licensed under the MIT License. See [LICENSE](LICENSE) for details.
