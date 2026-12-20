# Skyre

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Skyre CI](https://github.com/sanjaykumarbollam21/skyre/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjaykumarbollam21/skyre/actions/workflows/ci.yml)

## Project Overview

**Skyre** is an interactive, workspace-scoped AI coding assistant for Windows built with **LangGraph**, **LangChain**, and **Google Gemini** (`google_genai:gemini-3.5-flash-lite`). Designed for safe local software engineering, it combines AST-based repository intelligence, dependency-aware task planning, human-in-the-loop (HITL) diff approvals, SQLite checkpoint persistence, safe file rollback, and optional voice/TTS interaction.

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

3. **Install dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

4. **Create `.env` from `.env.example` and add your API key:**

   ```powershell
   Copy-Item .env.example .env
   ```

   Edit `.env` and set `GOOGLE_API_KEY` (do not commit `.env`).

5. **Start Skyre:**

   ```powershell
   .\.venv\Scripts\python.exe skyre.py
   ```

### Troubleshooting

- **PowerShell blocks `Activate.ps1`:** Virtual environment activation is optional when running `.\.venv\Scripts\python.exe skyre.py` directly, or you can allow it for the current session with `Set-ExecutionPolicy -Scope Process Bypass`.
- **Missing `GOOGLE_API_KEY` or stale key:** Startup fails if `GOOGLE_API_KEY` is unset. Existing shell environment variables take precedence over `.env` (`load_dotenv(..., override=False)`).
- **`--workdir` directory does not exist:** Passing `--workdir PATH` requires an existing directory; omit `--workdir` to use and auto-seed `./my_project`.
- **Optional `/voice` and `/tts`:** Neither is required for normal text-based coding workflows. `/voice` dictation requires a microphone, `ASSEMBLYAI_API_KEY`, and `sounddevice`/`soundfile`/`numpy`/`assemblyai`; English `/tts` uses local `pyttsx3`, whereas Telugu and Hindi `/tts` use `gTTS` and Windows MCI playback.

## Configuration

Environment variables are loaded from `.env` (see [`.env.example`](.env.example)):

| Variable | Required | Purpose |
| --- | --- | --- |
| `GOOGLE_API_KEY` | Yes | Google Gemini API key used by `skyre.py` |
| `TAVILY_API_KEY` | No | Enables `tavily_search` web search (legacy `tavilyAPI` is also accepted) |
| `ASSEMBLYAI_API_KEY` | No | Enables `/voice` speech-to-text transcription via AssemblyAI (`universal-2`) |

`DEFAULT_MODEL` is currently defined in [`config.py`](config.py) as `google_genai:gemini-3.5-flash-lite` (it is not configured via an environment variable).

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
.\.venv\Scripts\python.exe skyre.py --help
```

| CLI Flag | Description |
| --- | --- |
| `--workdir PATH` | Scope the agent strictly to an existing directory (defaults to `./my_project`, which is auto-seeded with starter files) |
| `--thread ID` | Use or resume a persisted conversation thread ID for the selected workspace (defaults to a generated session ID) |
| `--help` | Show CLI options and exit |

Available slash commands at the `[English] >` prompt:

| Command | Description |
| --- | --- |
| `/help` | Show available commands |
| `/plan` | Show the active task plan for the current thread |
| `/changes` | Show files created or modified by the agent during the current turn |
| `/rollback [file_path]` | Preview and confirm reverting a supported tracked file change (`write_file`/`edit_file`; refuses if externally modified) |
| `/report` | Show a concise execution report for the current turn |
| `/status` | Show model, workspace, thread ID, language, TTS, and feature modes |
| `/diagnostics` | Show process, thread, and current-turn failure/trace diagnostics |
| `/trace` / `/trace all` | Show bounded execution trace events for the current turn or retained thread history |
| `/clear` | Clear the active thread's chat history, approvals, traces, and plan |
| `/lang` | Switch language (`en` English, `te` Telugu, `hi` Hindi; e.g., `/lang te`) |
| `/voice` | Record from microphone (press `Enter` to stop) and transcribe via AssemblyAI |
| `/tts` | Toggle spoken responses on/off (starts muted by default) |
| `/exit` | Quit the agent |

## Architecture

The agent runs as a **LangGraph `StateGraph`** backed by **`WorkspaceScopedSqliteSaver`** (`langgraph-checkpoint-sqlite`) stored at `CONFIG.base_dir/.codingagent/checkpoints.db` (outside target workspaces):

```text
START ─▶ llm ─▶ route ─┬─ (no tool calls) ──────────────▶ END
                       ├─ (safe tool calls) ────────────▶ tools ─▶ llm
                       └─ (risky tool calls) ─▶ prepare_review ─▶ human_review ─┬─ (approved) ─▶ tools ─▶ llm
                                                                                └─ (denied) ───▶ approval_denied ─▶ END
```

- **Runtime Context & Workspace Isolation (`RuntimeContext` / `WorkspaceBoundGraph`):** `RuntimeContext` groups the active runtime components (`config`, `workdir`, `workspace_id`, `model`, `tools`, `tool_node`, stores, `checkpointer`, and `graph`) into a validated runtime snapshot. `WorkspaceBoundGraph` enforces active-workspace checks and rejects stale or cross-workspace runtime access; this provides fail-closed isolation for the active workspace rather than concurrent multi-workspace execution.
- **Human-in-the-Loop (`prepare_review` / `human_review`):** Captures pre-approval `FileSnapshot`s and diff previews for `write_file`/`edit_file`, detects same-file batch conflicts, and pauses at `langgraph.types.interrupt(...)` for risky tools (`write_file`, `edit_file`, `run_pytest`, `terminal`, `tavily_search`). Denied batches route through `approval_denied` to `END` rather than re-invoking the LLM.
- **Persistence & Restart Recovery:** SQLite checkpoints persist conversation messages, `task_plan`, `change_state`, `failure_state`, and `trace_state` partitioned by workspace and `--thread` ID. On restart, restored `task_plan` readiness is recalculated, pending approvals require explicit confirmation again, and interrupted `tools` execution asks for confirmation before resuming.
- **Context & Prompt Management:** `build_model_messages()` projects bounded conversation turns, preserves error/verification/partial-scan notices during compaction, and replaces older identical read-only tool outputs (`> 250` chars) with pointers without mutating checkpoints. `CLAUDE.md` (rules) and `MEMORY.md` (notes via `save_memory`) are loaded as untrusted context data on each LLM call.

## Repository Structure

```text
skyre/
├── skyre.py                # Main CLI, LangGraph StateGraph, Rich UI, and session recovery
├── config.py               # Environment loading, workspace/thread validation, AppConfig
├── setup_workspace.py      # Starter workspace initialization (my_project/)
├── agent/                  # Core runtime state, planning, compaction, HITL, rollback, reports
│   ├── approval_preview.py # Diff previews, secret redaction, batch conflict detection
│   ├── changes.py          # TurnChangeState tracking and SHA-256-verified rollback
│   ├── diagnostics.py      # Thread/process diagnostics formatting
│   ├── errors.py           # Categorized tool error formatting
│   ├── messages.py         # Budgeted prompt projection & duplicate-output compaction
│   ├── permissions.py      # Thread-scoped permission store & approval key helpers
│   ├── persistence.py      # WorkspaceScopedSqliteSaver & PersistenceError handling
│   ├── planning.py         # Dependency-aware TaskPlan, validation, execution strategy
│   ├── prompts.py          # Dynamic system prompt builder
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

## Testing and Development

1. **Install development dependencies** (includes `pytest`, `pyright`, and `ruff`):

   ```powershell
   pip install -r requirements-dev.txt
   ```

   For exact pinned package versions from the lockfile:

   ```powershell
   pip install -r requirements.lock
   ```

2. **Run the automated test suite** (offline; no live LLM API keys required):

   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

3. **Static analysis (`pyright` and `ruff`):**
   Installing `requirements-dev.txt` installs `pyright` and `ruff` alongside `pytest`. Both `run_pyright` and `run_ruff` require them to be available in `.venv` or as `.exe` binaries on `PATH` (`.cmd`/`.bat` shims are rejected). `run_pyright` invokes Pyright with `--outputjson`, and `run_ruff` runs Ruff in check-only mode (`check --no-fix --output-format json`) via `python -I -m ...` or a trusted `.exe` binary.

## License

Skyre is licensed under the MIT License. See [LICENSE](LICENSE) for details.
