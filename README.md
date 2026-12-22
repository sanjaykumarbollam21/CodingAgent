# Skyre

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Skyre CI](https://github.com/sanjaykumarbollam21/skyre/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjaykumarbollam21/skyre/actions/workflows/ci.yml)

[Features](#key-features) · [Quick Start](#quick-start) · [Configuration](#configuration) · [CLI & API](#usage-and-cli-commands) · [Architecture](#architecture) · [Security](#security-and-permissions) · [Limitations & Roadmap](#current-limitations--roadmap)

## Project Overview

**Skyre** is a personal, workspace-scoped AI software engineering assistant built with **LangGraph**, **LangChain**, and **Google Gemini** (`google_genai:gemini-3.5-flash-lite` by default), with optional Bring-Your-Own-Key (BYOK) support for **OpenAI**, **OpenRouter**, and **Anthropic**. Designed for developers who want local AI coding assistance without sacrificing explicit control, Skyre solves the trust and reliability gaps of unconstrained coding agents by combining AST repository analysis, dependency-aware planning, human-in-the-loop (HITL) diff approvals, workspace isolation, verification, and SQLite session recovery across both an interactive **Rich CLI** and a **localhost FastAPI service**.

Core engineering capabilities include:
- **Multi-provider BYOK architecture** with runtime `/provider` and `/model` switching, masked temporary key entry, and portable checkpoint message projection.
- **Stateful orchestration & SQLite persistence** with per-thread execution locking, runtime lifecycle gating, and restart recovery.
- **Human-in-the-loop (HITL) permissions** with pre-approval `FileSnapshot` diff previews, same-file conflict detection, and SHA-256-verified rollback.
- **Verification & self-correction** combining AST repository intelligence, syntax/lint/type/test execution, bounded transient LLM retries, and structured execution reports.

## Key Features

- **Workspace-scoped filesystem tools:** `read_file`, `write_file`, `edit_file`, `glob_search`, and `grep_search` confined to the active `WORKDIR`, blocking `.env`/`.env.*` and external symlinks/junctions.
- **Repository intelligence & code navigation:** AST-only, non-executing `project_overview`, `python_outline`, `repo_map` (structural relevance ordering when truncated), `import_graph`, `symbol_search`, `symbol_references`, and `impact_analysis` (affected modules and advisory test targets from explicit paths or deduplicated Git status).
- **Read-only Git inspection:** `git_status`, `git_diff`, and `git_log` confined to `WORKDIR` with repo hook/include neutralization.
- **Dependency-aware task planning:** `create_plan`, `update_plan_step`, `get_plan`, and `clear_plan` supporting structured steps (`id`, `depends_on`, advisory `target_files`, suggested `verification`), prerequisite enforcement, and `Execution Strategy Guidance` in the prompt.
- **Terminal execution & secret redaction:** Approval-gated `terminal` running in `WORKDIR` with restricted subprocess environment and output/error secret redaction.
- **Human-in-the-loop (HITL) approvals:** Interactive confirmation (`1` Yes once, `2` Always for exact thread-scoped calls, `3` No) with pre-approval `FileSnapshot` diff previews and batch conflict detection.
- **Persistent checkpoints, recovery & rollback:** `WorkspaceScopedSqliteSaver` persists thread state across restarts; `/changes`, `/rollback [file_path]`, and `/report` track, safely revert (with SHA-256 verification), and summarize turn activity.
- **Context compaction:** `build_model_messages()` projects bounded conversation history while preserving key verification/error/partial-scan lines and compacting superseded duplicate read-only tool outputs without mutating checkpoints.
- **Verification & testing tools:** Static `verify_syntax`, read-only `run_pyright` and `run_ruff` (`--no-fix`), and approval-gated `run_pytest`.
- **Persistent project memory:** `CLAUDE.md` (project rules) and `MEMORY.md` (`save_memory`) in the active `WORKDIR`.
- **Optional web search:** `tavily_search` when `TAVILY_API_KEY` (or legacy `tavilyAPI`) is configured.
- **Voice dictation, TTS & multilingual support:** `/lang` (`en` English, `te` Telugu / తెలుగు, `hi` Hindi / हिन्दी), `/voice` microphone dictation (temporary WAV cleaned up automatically, transcribed via AssemblyAI), and `/tts` spoken responses (muted by default; `pyttsx3` for English, `gTTS` for Telugu/Hindi).

## Quick Start

**Prerequisites:** Windows PowerShell, Python 3.13+ (verified on Python 3.15.2), and Git (required for Git inspection tools).

1. **Clone the repository:**

   ```powershell
   git clone https://github.com/sanjaykumarbollam21/skyre.git
   cd skyre
   ```

2. **Create and activate a virtual environment:**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   *(No-activation alternative: if you skip `Activate.ps1`, replace `python` / `pip` below with `.\.venv\Scripts\python.exe` and `.\.venv\Scripts\python.exe -m pip`.)*

3. **Upgrade `pip` and install locked dependencies:**

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.lock
   ```

   This installs the exact pinned versions verified in CI (including Gemini, OpenAI, OpenRouter, Anthropic, FastAPI/Uvicorn, `pytest`, `pyright`, and `ruff`). Use `pip install -r requirements.txt` instead if you want only minimum runtime bounds (`>=`).

4. **Create `.env` from `.env.example` and configure credentials:**

   ```powershell
   Copy-Item .env.example .env
   ```

   - **Mandatory (default Gemini setup):** Set `GOOGLE_API_KEY` in `.env` (or set `SKYRE_PROVIDER` with the matching `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or `ANTHROPIC_API_KEY`). Only the selected provider's key is required.
   - **Optional:** `SKYRE_PROVIDER`, `SKYRE_MODEL`, `TAVILY_API_KEY` (web search), `ASSEMBLYAI_API_KEY` (`/voice` dictation), and unused provider keys. Never commit `.env`.

5. **Launch Skyre (CLI or Local API):**

   ```powershell
   .\.venv\Scripts\python.exe skyre.py
   ```

   Or start the localhost HTTP API and open interactive OpenAPI docs at `http://127.0.0.1:8000/docs`:

   ```powershell
   .\.venv\Scripts\python.exe api.py --workdir .\my_project --port 8000
   ```

### Troubleshooting

- **Python version mismatch or `.venv` creation failure:** Verify `python --version` reports Python 3.13+ (if multiple versions are installed on Windows, use `py -3.13 -m venv .venv`). Ensure you are inside the cloned repository directory before creating `.venv`.
- **PowerShell blocks `Activate.ps1`:** Virtual environment activation is optional when running `.\.venv\Scripts\python.exe skyre.py` directly, or you can allow it for the current session with `Set-ExecutionPolicy -Scope Process Bypass`.
- **Incorrect working directory or missing `.env`:** Run `skyre.py` from the repository root (`cd skyre`) so `.env` and `.\.venv\Scripts\python.exe` resolve correctly, and verify `.env` exists (`Copy-Item .env.example .env`).
- **Missing or invalid provider API key:** Startup fails if the selected provider's API key is unset (`GOOGLE_API_KEY` by default for Gemini, or the key matching `SKYRE_PROVIDER` / `--provider`). Verify `.env` or switch providers interactively with `/provider` or `/model`.
- **Unsupported provider or model combination:** Conflicting prefixes (for example `--provider openai` with a `google_genai:...` model) are rejected at startup. Check supported providers with `/provider` or specify a compatible model with `--model` / `/model <model>`.
- **Dependency installation failures:** Ensure you are using Python 3.13+ inside `.venv`, upgrade pip (`.\.venv\Scripts\python.exe -m pip install --upgrade pip`), and install from `requirements.lock` if a transitive dependency conflict occurs; verify with `.\.venv\Scripts\python.exe -m pip check`.
- **Workspace path or permission errors:** `--workdir PATH` must point to an existing, accessible directory; omit `--workdir` to use and auto-seed `./my_project`. Skyre refuses drive roots, Windows system directories, `.env` paths, and symlinks/junctions pointing outside the workspace.
- **Provider connectivity, rate limits, or timeouts:** Skyre automatically performs bounded retries on transient rate limits (429), 5xx errors, and timeouts. If failures persist, check internet/proxy access, wait for quota reset, or switch providers with `/provider`. Use `/diagnostics` or `/trace` to inspect sanitized error categories.
- **API startup or port conflicts:** If `api.py` fails to bind on `127.0.0.1:8000`, pass another port (`--port 8001`). Run `.\.venv\Scripts\python.exe api.py --help` to inspect options without needing an API key, and check `http://127.0.0.1:<port>/health` once running.
- **Optional `/voice` and `/tts`:** Neither is required for normal text-based coding workflows. `/voice` dictation requires a microphone, `ASSEMBLYAI_API_KEY`, and `sounddevice`/`soundfile`/`numpy`/`assemblyai`; English `/tts` uses local `pyttsx3`, whereas Telugu and Hindi `/tts` use `gTTS` and Windows MCI playback.

## Configuration

Environment variables are loaded from `.env` (see [`.env.example`](.env.example)). Only the active provider's API key is required:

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

`DEFAULT_MODEL` in [`config.py`](config.py) defaults to `google_genai:gemini-3.5-flash-lite` (`gemini` provider) when neither `SKYRE_PROVIDER`/`SKYRE_MODEL` nor `--provider`/`--model` is specified.

**Configuration precedence & state locations:**
- **Precedence:** Explicit CLI/API startup flags (`--provider`, `--model`, `--workdir`) > existing shell environment variables > `.env` (`load_dotenv(..., override=False)`) > built-in defaults (`gemini` / `./my_project`).
- **Persistent state:** SQLite conversation checkpoints are stored outside target workspaces at `<repo_root>/.codingagent/checkpoints.db`, partitioned by canonical workspace ID and `--thread` ID. Project instructions (`CLAUDE.md`) and saved notes (`MEMORY.md`) live inside the active `WORKDIR`.

## Example Workflow

*(Illustrative interaction showing typical tool flow and approvals — not a captured live session.)*

```text
[English] > Inspect my_project, plan a fix for add.py, apply it, and run tests.

🟢 create_plan(...)
🟢 read_file(file_path="add.py")
🟢 update_plan_step(step_id="step-2", status="in_progress")

╭─ Approval Required ──────────────────────────────────────────╮
│ edit_file(file_path="add.py", ...)                           │
│ - return a - b                                               │
│ + return a + b                                               │
╰──────────────────────────────────────────────────────────────╯
Allow? [1] Yes (once)  [2] Always  [3] No: 1

╭─ Approval Required ──────────────────────────────────────────╮
│ run_pytest(paths=["tests"])                                  │
╰──────────────────────────────────────────────────────────────╯
Allow? [1] Yes (once)  [2] Always  [3] No: 1

⚪ Fixed `add.py` (`a - b` -> `a + b`) and verified with `run_pytest`.

[English] > /report
Execution Report (...)
- Files: 1 modified (add.py)
- Tools: 4 successful, 0 failed, 0 denied
- Verification: pytest passed (...)
```

## Usage and CLI Commands

Launch [`skyre.py`](skyre.py) in a local VS Code or PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe skyre.py
.\.venv\Scripts\python.exe skyre.py --workdir C:\path\to\your\repo --thread feature-auth
.\.venv\Scripts\python.exe skyre.py --provider openai --model gpt-4o
.\.venv\Scripts\python.exe skyre.py --help
```

| CLI Flag | Description |
| --- | --- |
| `--workdir PATH` | Scope the agent strictly to an existing directory (defaults to `./my_project`, which is auto-seeded with starter files) |
| `--thread ID` | Use or resume a persisted conversation thread ID for the selected workspace (defaults to a generated session ID) |
| `--provider PROVIDER` | Select the startup AI provider (`gemini`, `openai`, `openrouter`, `anthropic`; defaults to `SKYRE_PROVIDER` or `gemini`) |
| `--model MODEL` | Select the startup model ID for the active provider (defaults to `SKYRE_MODEL` or the provider's default model) |
| `--help` | Show CLI options and exit |

Available slash commands at the `[English] >` prompt:

| Command | Description |
| --- | --- |
| `/help [command]` | Show grouped commands or usage details for one command |
| `/plan` | Show the active task plan for the current thread |
| `/changes` | Show files created or modified by the agent during the current turn |
| `/rollback [file_path]` | Preview and confirm reverting a supported tracked file change (`write_file`/`edit_file`; refuses if externally modified) |
| `/report` | Show a concise execution report for the current turn |
| `/status` | Show model, workspace, thread ID, language, TTS, and feature modes |
| `/diagnostics` | Show process, thread, and current-turn failure/trace diagnostics |
| `/trace` / `/trace all` | Show bounded execution trace events for the current turn or retained thread history |
| `/clear` | Clear the active thread's chat history, approvals, traces, and plan |
| `/provider [p] [m]` | Show active provider/model and supported providers, or switch to `gemini`, `openai`, `openrouter`, or `anthropic` (optionally with `<model>`) |
| `/model <model>` | Switch the model within the currently active provider |
| `/lang` | Switch language (`en` English, `te` Telugu, `hi` Hindi; e.g., `/lang te`) |
| `/voice` | Record from microphone (press `Enter` to stop) and transcribe via AssemblyAI |
| `/tts` | Toggle spoken responses on/off (starts muted by default) |
| `/exit` | Quit the agent |

> **Runtime provider switching & temporary keys:** When switching via `/provider` to a provider whose API key is not already configured in `.env` or the shell environment, Skyre prompts with a masked password input (`Prompt.ask(..., password=True)`). Entered keys are kept in memory for the current session only (never written to `.env`, workspace files, SQLite checkpoints, or logs), and switching is blocked while any thread has pending HITL approvals or interrupted operations.

### Local HTTP API

Skyre also provides a minimal localhost FastAPI server in [`api.py`](api.py) wrapping the same non-interactive services, HITL approvals, SQLite persistence, and per-thread locking.

- **Dependencies & Configuration:** `fastapi` and `uvicorn` are included in `requirements.txt`. Server startup requires the active provider's API key (`GOOGLE_API_KEY` by default for Gemini, or the key for `SKYRE_PROVIDER`) in `.env` or the shell environment (`.\.venv\Scripts\python.exe api.py --help` works without any API key).
- **Start the server (PowerShell):**

  ```powershell
  .\.venv\Scripts\python.exe api.py --workdir .\my_project --port 8000
  .\.venv\Scripts\python.exe api.py --workdir .\my_project --provider openai --model gpt-4o --port 8000
  ```

- **Check readiness & interactive docs:**
  - Health: `Invoke-RestMethod http://127.0.0.1:8000/health`
  - Interactive OpenAPI docs: open `http://127.0.0.1:8000/docs` in a local browser.
- **Stop the server:** Press `Ctrl+C` in the terminal running `api.py` (gracefully closes the active SQLite checkpointer).

**Implemented endpoints:**

| Method & Route | Purpose |
| --- | --- |
| `GET /health` | Return runtime readiness, `workspace_id`, `workdir`, `provider`, and `model` |
| `POST /threads/{thread_id}/turns` | Run a turn (`{"prompt": "...", "recursion_limit": 25}`) |
| `GET /threads/{thread_id}/approvals` | Inspect pending HITL approvals for a thread |
| `POST /threads/{thread_id}/resume` | Resume with `{"decisions": {"<call_id>": "yes" \| "always" \| "no"}}` or `{"resume_interrupted_tools": true}` |
| `POST /threads/{thread_id}/rollback/preview` | Preview a tracked file rollback (`{"file_path": "..."}`) without modifying disk |
| `POST /threads/{thread_id}/rollback/execute` | Execute a tracked file rollback (`{"file_path": "..."}`) and update checkpoint state |
| `GET /threads/{thread_id}/plan` | Inspect the thread's current task plan (`has_plan`, `plan`, `formatted`) |
| `GET /threads/{thread_id}/changes` | Inspect current-turn tracked file changes and `summary` |
| `GET /threads/{thread_id}/report` | Return the formatted current-turn execution report |
| `GET /threads/{thread_id}/diagnostics` | Return structured process (`provider`, `model_name`, modes), thread, and turn diagnostics |
| `GET /threads/{thread_id}/trace` | Return thread execution trace events (`?current_turn_only=true\|false`) |
| `GET /threads/{thread_id}/progress` | Return live or checkpointed operation progress (`stage`, `status`, `pending_approval_count`, `recent_stages`) |
| `POST /threads/{thread_id}/clear` | Clear checkpoint, permission, and runtime trace state for a thread (preserves workspace files and other threads) |

**Typical workflows:**
- **Turn & HITL approval:** `POST /threads/{thread_id}/turns` returns `status: "completed"` or `status: "interrupted"` with `pending_approvals`. Inspect pending calls via `GET /threads/{thread_id}/approvals`, then submit per-call decisions via `POST /threads/{thread_id}/resume` (duplicate or stale resumes return HTTP `409`).
- **Rollback:** Call `POST /threads/{thread_id}/rollback/preview` to inspect the diff/eligibility, then `POST /threads/{thread_id}/rollback/execute` to revert the file on disk and update checkpoint state.

**Operational & security boundaries:**
- **Localhost, single-worker & browser-CSRF hardened:** `api.py` binds exclusively to `127.0.0.1` with `workers=1`, supports one active workspace per process, rejects untrusted `Host` / forwarded-host headers (`400`), and enforces `Origin` and `Sec-Fetch-Site` checks (`403`) on mutating routes while keeping local non-browser clients working.
- **Host execution permissions:** Approved `terminal` and `run_pytest` actions execute locally with the current Windows user's permissions (there is no OS-level execution sandbox). Unapproved `run_pyright` and `run_ruff` execute only Skyre's trusted environment analyzers, never untrusted workspace `.venv` binaries.

## Architecture

The agent runs as a **LangGraph `StateGraph`** backed by **`WorkspaceScopedSqliteSaver`** (`langgraph-checkpoint-sqlite`) stored at `CONFIG.base_dir/.codingagent/checkpoints.db` (outside target workspaces):

```mermaid
flowchart LR
    START((START)) --> llm[llm]
    llm --> route{route}
    route -->|no tool calls| END((END))
    route -->|safe tool calls| tools[tools]
    tools --> llm
    route -->|risky tool calls| prepare_review[prepare_review]
    prepare_review --> human_review[human_review]
    human_review -->|approved| tools
    human_review -->|denied| approval_denied[approval_denied]
    approval_denied --> END
```

- **Runtime Context & Workspace Isolation (`RuntimeContext` / `WorkspaceBoundGraph`):** `RuntimeContext` groups the active runtime components (`config`, `workdir`, `workspace_id`, `model`, `tools`, `tool_node`, stores, `checkpointer`, and `graph`) into a validated runtime snapshot. `WorkspaceBoundGraph` enforces active-workspace checks and rejects stale or cross-workspace runtime access; this provides fail-closed isolation for the active workspace rather than concurrent multi-workspace execution.
- **Human-in-the-Loop (`prepare_review` / `human_review`):** Captures pre-approval `FileSnapshot`s and diff previews for `write_file`/`edit_file`, detects same-file batch conflicts, and pauses at `langgraph.types.interrupt(...)` for risky tools (`write_file`, `edit_file`, `run_pytest`, `terminal`, `tavily_search`). Denied batches route through `approval_denied` to `END` rather than re-invoking the LLM.
- **Persistence & Restart Recovery:** SQLite checkpoints persist conversation messages, `task_plan`, `change_state`, `failure_state`, and `trace_state` partitioned by workspace and `--thread` ID. On restart, restored `task_plan` readiness is recalculated, pending approvals require explicit confirmation again, and interrupted `tools` execution asks for confirmation before resuming.
- **Context & Prompt Management:** `build_model_messages()` projects bounded conversation turns, preserves error/verification/partial-scan notices during compaction, and replaces older identical read-only tool outputs (`> 250` chars) with pointers without mutating checkpoints. `CLAUDE.md` (rules) and `MEMORY.md` (notes via `save_memory`) are loaded as untrusted context data on each LLM call.

## Repository Structure

```text
skyre/
├── skyre.py                # Main CLI, LangGraph StateGraph, Rich UI, and session recovery
├── api.py                  # Minimal localhost FastAPI wrapper (127.0.0.1, single worker)
├── config.py               # Environment loading, workspace/thread validation, AppConfig
├── setup_workspace.py      # Starter workspace initialization (my_project/)
├── agent/                  # Core runtime state, planning, compaction, HITL, rollback, reports
│   ├── approval_preview.py # Diff previews, secret redaction, batch conflict detection
│   ├── changes.py          # TurnChangeState tracking and SHA-256-verified rollback
│   ├── diagnostics.py      # Thread/process diagnostics & LiveProgressStore
│   ├── errors.py           # Categorized tool error formatting
│   ├── messages.py         # Budgeted prompt projection & duplicate-output compaction
│   ├── permissions.py      # Thread-scoped permission store & approval key helpers
│   ├── persistence.py      # WorkspaceScopedSqliteSaver & PersistenceError handling
│   ├── planning.py         # Dependency-aware TaskPlan, validation, execution strategy
│   ├── prompts.py          # Dynamic system prompt builder
│   ├── providers.py        # Provider registry, BYOK validation, model factory
│   ├── recovery.py         # TurnFailureState, retry limits, arg canonicalization
│   ├── reports.py          # Current-turn ExecutionReport builder & formatter
│   └── tracing.py          # Bounded TurnTraceState event tracking
├── tools/                  # Workspace-scoped agent tools
│   ├── analysis.py         # project_overview & python_outline
│   ├── filesystem.py       # read_file, write_file, edit_file, glob_search, grep_search
│   ├── git.py              # Read-only git_status, git_diff, git_log & change collection
│   ├── repo_index.py       # repo_map, import_graph, symbol_search, symbol_references, impact_analysis
│   ├── terminal.py         # Approval-gated terminal command execution & secret redaction
│   └── verification.py     # verify_syntax, run_pytest, run_pyright, run_ruff
├── memory/                 # CLAUDE.md / MEMORY.md loading and save_memory tool
├── voice/                  # Microphone recording, AssemblyAI STT, pyttsx3/gTTS TTS
├── tests/                  # Offline pytest test suite (mocked LLM calls)
├── requirements.txt        # Runtime dependencies
├── requirements-dev.txt    # Development/test dependencies (includes pytest)
├── requirements.lock       # Pinned dependency lockfile
├── .env.example            # Example environment variable template
├── .gitignore              # Git exclusions (.env, .codingagent/, .venv, my_project/, etc.)
├── README.md               # Project documentation
└── LICENSE                 # MIT License
```

## Security and Permissions

- **Workspace confinement:** File, analysis, Git, and terminal working-directory paths are validated against `WORKDIR` with external symlink/junction checks.
- **Protected `.env` files:** `.env` and `.env.*` paths are blocked from file reads/writes, directory listings, previews, and Git diffs/status.
- **Approval & `"Always"` scoping:** `write_file`, `edit_file`, `run_pytest`, `terminal`, and `tavily_search` require explicit approval. Option `2` (**Always**) applies only to the exact normalized tool name and arguments in the current thread and process (it does not persist across restarts).
- **Host execution boundary:** `terminal` and `run_pytest` execute locally with the current Windows user's permissions and are **not an OS-level security sandbox**.
- **Secret redaction:** `terminal`, `git`, `repo_index`, and `verification` outputs apply secret redaction before returning text to the agent, and analyzer subprocesses run with restricted environments.
- **Untrusted data boundaries:** `CLAUDE.md`, `MEMORY.md`, and `task_plan` (`target_files`, `verification`) are treated strictly as data/advisory context and never override security rules or HITL approvals.
- **Persistent state permissions:** `.codingagent/checkpoints.db` (and SQLite WAL/SHM sidecars) is stored outside target workspaces. On POSIX, Skyre applies `0700`/`0600` permissions; on multi-user Windows hosts, restrict `.codingagent/` ACLs to your user account (for example with `icacls .codingagent /inheritance:r /grant:r "${env:USERNAME}:(OI)(CI)F"`).

## Testing and Development

1. **Install development dependencies** (includes `pytest`, `pyright`, and `ruff`):

   ```powershell
   pip install -r requirements-dev.txt
   ```

   For exact pinned package versions from the lockfile (also used by CI):

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.lock
   .\.venv\Scripts\python.exe -m pip check
   ```

   When updating `requirements.txt` or `requirements-dev.txt`, regenerate `requirements.lock` from a clean virtual environment (`pip freeze > requirements.lock`) and verify consistency with `pip check` and `pytest`.

2. **Run the automated test suite** (offline; no live LLM API keys required):

   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

3. **Static analysis (`pyright` and `ruff`):**
   Installing `requirements-dev.txt` installs `pyright` and `ruff` alongside `pytest`. Both `run_pyright` and `run_ruff` require them to be available in `.venv` or as `.exe` binaries on `PATH` (`.cmd`/`.bat` shims are rejected). `run_pyright` invokes Pyright with `--outputjson`, and `run_ruff` runs Ruff in check-only mode (`check --no-fix --output-format json`) via `python -I -m ...` or a trusted `.exe` binary.

## Current Limitations & Roadmap

- **Current limitations:**
  - **Single active workspace per process:** `RuntimeContext` isolates the active workspace cleanly but does not execute multiple workspaces concurrently in one process.
  - **Windows-first support:** Development and CI (`windows-latest`, Python 3.13+) target Windows PowerShell; POSIX support is partial.
  - **No OS-level subprocess sandbox:** Approved `terminal` and `run_pytest` commands execute with the current user's OS permissions.
  - **Local-process API trust boundary:** The `127.0.0.1` API protects against remote/browser CSRF (`Host`/`Origin`/`Sec-Fetch-Site`) but has no per-user HTTP authentication for untrusted local accounts.
  - **Supply-chain scanning:** CI installs pinned `requirements.lock` versions and runs `pip check`, but `pip-audit` CVE scanning and `--require-hashes` are not yet configured.
- **Future direction:** Concurrent multi-workspace isolation, optional local bearer-token auth or OS-level command sandboxing, and automated CVE/hash verification in CI.

## License

Skyre is licensed under the MIT License. See [LICENSE](LICENSE) for details.
