# CodingAgent

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An interactive AI coding agent built with **LangGraph**, **LangChain**, and **Google Gemini** (`google_genai:gemini-3.5-flash-lite`). It combines workspace-scoped file tools, shell execution, optional Tavily web search, human-in-the-loop (HITL) approval, persistent rules/memory, multi-language support (**English**, **Telugu**, **Hindi**), local microphone voice dictation (`/voice`), and text-to-speech (`/tts`).

## Repository Structure

- [`CodingAgent.py`](CodingAgent.py) — **Complete standalone CLI agent** with Rich UI, workspace-scoped tools, HITL permissions, SQLite checkpoint persistence and resumption, persistent memory, multi-language support (`English`, `Telugu`, `Hindi` via `/lang`), local voice dictation (`/voice` via `sounddevice` + `soundfile` + AssemblyAI), and spoken final responses (`pyttsx3` for English, `gTTS` for Telugu/Hindi, with `/tts` toggle).
- [`requirements.txt`](requirements.txt) — Python dependencies for the CLI agent, voice dictation, and TTS.
- `my_project/` — Workspace-scoped agent workspace (`WORKDIR`, gitignored and auto-seeded locally by `CodingAgent.py` with `hello.py`, an intentionally buggy `add.py` (`a - b`) for debugging demos, `utils/calculator.py`, and `CLAUDE.md`).
- [`.vscode/settings.json`](.vscode/settings.json) — Configures VS Code to load `.env` and use `.venv\Scripts\python.exe`.
- [`.gitignore`](.gitignore) — Excludes `.env`, `.env.*`, `.codingagent/`, `.vscode/`, `__pycache__/`, `*.pyc`, `*.wav`, `.ipynb_checkpoints/`, and `my_project/`.

## Architecture & Workflow

The agent runs as a **LangGraph `StateGraph`** backed by **`WorkspaceScopedSqliteSaver`** (`langgraph-checkpoint-sqlite`) stored at `CONFIG.base_dir/.codingagent/checkpoints.db` (outside target workspaces):

```text
START ─▶ llm ─▶ route ─┬─ (no tool calls) ──────────────▶ END
                         ├─ (safe tool calls) ────────────▶ tools ─▶ llm
                         └─ (risky tool calls) ─▶ human_review ─┬─ (approved) ─▶ tools ─▶ llm
                                                                └─ (denied) ───▶ llm
```

1. **Part 1 — LLM & Workspace Tools (`WORKDIR = my_project` by default)**:
   - **Filesystem tools:** `read_file`, `write_file`, `edit_file`, `glob_search`, `grep_search` (workspace-scoped, blocks `.env`/`.env.*` and external symlinks/junctions)
   - **Repository intelligence tools:** `project_overview`, `python_outline`, `repo_map`, `import_graph`, `symbol_search`, `symbol_references`, `impact_analysis` (AST-based, non-executing; `repo_map` prioritizes structurally important modules when truncated, `project_overview` and `python_outline` enforce bounded output and top-level definition priority, and `impact_analysis` reports affected modules and advisory test targets from explicit paths or deduplicated Git working-tree changes)
   - **Read-only Git tools:** `git_status`, `git_diff`, `git_log` (confined to `WORKDIR`, neutralizing repo hooks/includes)
   - **Planning tools:** `create_plan`, `update_plan_step`, `get_plan`, `clear_plan` (in-thread dependency-aware planning state; `create_plan` accepts string titles or structured steps with `id`, `depends_on`, advisory `target_files`, and suggested `verification`; `update_plan_step` enforces prerequisite completion; does not modify workspace files)
   - **Verification tools:** `verify_syntax` (static AST syntax check), `run_pyright` and `run_ruff` (read-only static type and `--no-fix` lint checks via isolated `-I -m` or trusted `.exe` binaries with restricted environments), and `run_pytest` (approval-gated structured pytest runner)
   - **Terminal and web search tools:** `terminal` (executed inside `WORKDIR` with restricted environment and secret redaction; runs with current Windows user permissions, not an OS security sandbox) and `tavily_search` (optional `TavilySearch`, enabled when `TAVILY_API_KEY` or `tavilyAPI` is set)
   - **Memory:** `save_memory` (appends user preferences and corrections to `MEMORY.md` in the active `WORKDIR` without an approval prompt)
2. **Part 2 — Human-in-the-Loop, Persistence & Memory**:
   - **Permission gating**: Risky tools (`write_file`, `edit_file`, `run_pytest`, `terminal`, `tavily_search`) pause at `human_review` using `langgraph.types.interrupt(...)` and resume via `Command(resume=answer)`:
     1. **Yes (once)** — approve this call once
     2. **Always (allow ...)** — applies to the exact normalized tool name and arguments, is scoped to the current thread, and exists only within the current process (`PERMISSION_STORE` does not survive application restarts)
     3. **No (deny this action)** — reject the tool call and return a denial `ToolMessage` to the LLM
   - **SQLite Checkpoints, Context Compaction & Restart Recovery**: `WorkspaceScopedSqliteSaver` persists conversation history, `task_plan`, `change_state`, `failure_state`, and `trace_state` across restarts in `CONFIG.base_dir/.codingagent/checkpoints.db`, isolated by workspace and `--thread` ID. `build_model_messages()` projects bounded conversation context while preserving verification/error/partial-scan notices and compacting superseded duplicate read-only tool outputs without mutating checkpoints. `system_prompt()` surfaces recalculated `Execution Strategy Guidance` (ready, in-progress, waiting, and blocked steps) and turn failure/denial context while treating `task_plan` strictly as untrusted tracking data. When resuming after a restart:
     - Restored pending approvals require explicit confirmation again (with pre-approval `FileSnapshot` checks).
     - Interrupted `tools` execution (such as `terminal` or `run_pytest`, which may have already had side effects) requires explicit user confirmation before resuming.
     - Process-scoped `"Always"` approvals (`PERMISSION_STORE`) and uncaught runtime error traces (`RUNTIME_TRACE_STORE`) do not persist across restarts.
     - Restored `task_plan` readiness is recalculated from persisted step statuses without auto-completing steps or replaying interrupted mutations.
   - **Checkpoints vs. `CLAUDE.md` / `MEMORY.md`**: SQLite checkpoints (`CONFIG.base_dir/.codingagent/checkpoints.db`) store per-workspace, per-thread conversation and task-resumption state across restarts, whereas `CLAUDE.md` (project rules) and `MEMORY.md` (agent notes) are Markdown files inside the active workspace re-read before every LLM call as context data only.
3. **Part 3 — Rich Terminal UI**:
   - `show_messages()` streams AI text (`⚪`), tool invocations (`🟢`), and the first line of each tool output.
   - `ask_permission()` renders a Rich `Panel` to collect `1`, `2`, or `3`.
4. **Part 4 — Voice Dictation, Text-to-Speech & Multi-Language (`CodingAgent.py`)**:
   - **Language Selection (`/lang`)**: Switch at runtime between **English (`en`)**, **Telugu (`te` / తెలుగు)**, and **Hindi (`hi` / हिन्दी)** using `/lang` (interactive menu) or `/lang te` / `/lang hi` / `/lang en`. `system_prompt()` instructs the LLM to reply in the active language while preserving file paths, code, and commands.
   - **Speech-to-Text (`/voice`)**: `record_voice()` captures mono 16 kHz microphone audio via `sounddevice` until `Enter` is pressed and writes a temporary WAV file via `soundfile` (cleaned up automatically afterward). `speech_to_text()` transcribes it in the active language via AssemblyAI (`universal-2`) and submits the text as a normal task.
   - **Text-to-Speech (`/tts`)**: Starts muted (disabled) by default. When enabled with `/tts`, `speak()` reads the agent's final response out loud using `pyttsx3` (English) or `gTTS` + Windows MCI playback (Telugu and Hindi).

## Setup

**Prerequisites:** Windows PowerShell, Python 3.13+ (verified on Python 3.15.2), and Git (required for `git_status`, `git_diff`, and `git_log`).

1. **Create and activate a virtual environment**:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:

   ```powershell
   pip install -r requirements.txt
   # Optional for running the automated pytest test suite (also includes requirements.txt):
   pip install -r requirements-dev.txt
   ```

3. **Configure `.env`** in the project root (ignored by Git; see [`.env.example`](.env.example)):

   ```env
   GOOGLE_API_KEY=your_google_gemini_api_key
   # Optional: enables Tavily web search (tavilyAPI is also accepted)
   TAVILY_API_KEY=your_tavily_api_key
   # Optional: enables /voice speech-to-text transcription
   ASSEMBLYAI_API_KEY=your_assemblyai_api_key
   ```

4. **Run the automated test suite** (after installing `requirements-dev.txt`; no live LLM API calls required):

   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

## Usage

Run [CodingAgent.py](CodingAgent.py) in a local VS Code or PowerShell terminal (required so Python can access your microphone and speakers):

```powershell
.\.venv\Scripts\python.exe CodingAgent.py
```

Optional CLI flags:
- `--workdir PATH` — run scoped strictly to an existing project directory (does not create starter files; defaults to `./my_project`)
- `--thread ID` — use or resume a persisted conversation thread ID for the selected workspace (defaults to a generated safe session ID)
- `--help` — show CLI options and exit

Examples:

```powershell
.\.venv\Scripts\python.exe CodingAgent.py --workdir C:\path\to\your\repo --thread feature-auth
.\.venv\Scripts\python.exe CodingAgent.py --help
```

Available commands at `>`:
- Type any coding task directly
- `/help` — show available commands
- `/plan` — show the active task plan for the current thread
- `/changes` — show files created or modified by the agent during the current turn
- `/rollback [file_path]` — preview and request explicit confirmation before reverting a supported tracked file change (`write_file`/`edit_file`; refuses if externally modified)
- `/report` — show a concise execution report for the current turn
- `/status` — show model, workspace, thread ID, language, TTS, and feature modes
- `/diagnostics` — show process, thread, and current-turn failure/trace diagnostics
- `/trace` / `/trace all` — show bounded execution trace events for the current turn or retained thread history
- `/clear` — clear the active thread's chat history, approvals, traces, and plan
- `/lang` — switch language (`en` English, `te` Telugu, `hi` Hindi; or e.g. `/lang te`)
- `/voice` — record from microphone (press `Enter` to stop) and transcribe via AssemblyAI
- `/tts` — toggle spoken responses on/off (starts muted by default)
- `/exit` — quit the agent

## License

CodingAgent is licensed under the MIT License. See [LICENSE](LICENSE) for details.
