# CodingAgent

An interactive AI coding agent built with **LangGraph**, **LangChain**, and **Google Gemini** (`google_genai:gemini-3.5-flash-lite`). It combines workspace-scoped file tools, shell execution, optional Tavily web search, human-in-the-loop (HITL) approval, persistent rules/memory, local microphone voice dictation (`/voice`), and offline text-to-speech (`/tts`).

## Repository Structure

- [`CodingAgent.py`](CodingAgent.py) — **Complete standalone CLI agent** with Rich UI, workspace-scoped tools, HITL permissions, persistent memory, local voice dictation (`/voice` via `sounddevice` + `soundfile` + AssemblyAI), and spoken final responses (`pyttsx3` + `/tts` toggle).
- [`CodingAgent.ipynb`](CodingAgent.ipynb) — **Step-by-step tutorial notebook** progressing from a basic LangGraph loop to file tools, path sandboxing, shell/web tools, `interrupt()` approval, `InMemorySaver` checkpointing, `CLAUDE.md`/`MEMORY.md`, plus a **Consolidated coding agent** section at the end.
- `my_project/` — Sandboxed agent workspace (`WORKDIR`, gitignored and auto-seeded locally by `CodingAgent.py` with `hello.py`, an intentionally buggy `add.py` (`a - b`) for debugging demos, `utils/calculator.py`, and `CLAUDE.md`).
- [`.vscode/settings.json`](.vscode/settings.json) — Configures VS Code to load `.env` and use `.venv\Scripts\python.exe`.
- [`.gitignore`](.gitignore) — Excludes `.env`, `.env.*`, `.vscode/`, `__pycache__/`, `*.pyc`, `*.wav`, `.ipynb_checkpoints/`, and `my_project/`.

## Architecture & Workflow

The agent runs as a **LangGraph `StateGraph`** backed by **`InMemorySaver`** (`thread_id="1"`):

```text
START ─▶ llm/agent ─▶ route ─┬─ (no tool calls) ──────────────▶ END
                             ├─ (safe tool calls) ────────────▶ tools ─▶ llm/agent
                             └─ (risky tool calls) ─▶ human_review ─┬─ (approved) ─▶ tools ─▶ llm/agent
                                                                    └─ (denied) ───▶ llm/agent
```

1. **Part 1 — LLM & Workspace Tools (`WORKDIR = my_project`)**:
   - `read_file`, `write_file` (`FileManagementToolkit`, rooted at `WORKDIR`)
   - `glob_search`, `grep_search` (`FilesystemFileSearchMiddleware`, rooted at `WORKDIR`; leading `/` in returned paths is stripped before calling file tools)
   - `edit_file` (exact single-match string replacement; verifies `p.is_relative_to(WORKDIR)`)
   - `shell` / `terminal` (`ShellTool`, executed inside `WORKDIR`)
   - `tavily_search` (optional `TavilySearch`, enabled when `TAVILY_API_KEY` or `tavilyAPI` is set)
   - `save_memory` (appends user preferences and corrections to `my_project/MEMORY.md`)
2. **Part 2 — Human-in-the-Loop & Memory**:
   - **Permission gating**: Risky tools (`write_file`, `edit_file`, `terminal` / `shell`, `tavily_search` / `web_search`, and `save_memory` in the notebooks) pause at `human_review` using `langgraph.types.interrupt(...)` and resume via `Command(resume=answer)`:
     1. **Yes** — approve this call once
     2. **Yes, and don't ask again** — approve for the rest of the session (`terminal`/`shell` approval is scoped to that exact command)
     3. **No** — reject the tool call and return a denial `ToolMessage` to the LLM
   - **Conversation & Cross-Session Memory**: `InMemorySaver` preserves conversation state per `thread_id`, while `system_prompt()` re-reads `my_project/CLAUDE.md` (project rules) and `my_project/MEMORY.md` (agent notes) before every LLM call.
3. **Part 3 — Rich Terminal UI**:
   - `show_messages()` streams AI text (`⚪`), tool invocations (`🟢`), and the first line of each tool output.
   - `ask_permission()` renders a Rich `Panel` to collect `1`, `2`, or `3`.
4. **Part 4 — Voice Dictation & Text-to-Speech (`CodingAgent.py`)**:
   - **Speech-to-Text (`/voice`)**: `record_voice()` captures mono 16 kHz microphone audio via `sounddevice` until `Enter` is pressed and writes `my_project/voice.wav` via `soundfile`. `speech_to_text()` transcribes it via AssemblyAI (`aai.Transcriber().transcribe(...)`) and submits the text as a normal task.
   - **Text-to-Speech (`/tts`)**: When a task finishes, `speak()` reads the agent's final response out loud locally using `pyttsx3` (toggle on/off at runtime with `/tts`).

## Notebook vs. Script Differences

| Feature | `CodingAgent.ipynb` | `CodingAgent.py` |
| --- | --- | --- |
| Execution environment | Jupyter / VS Code Notebook (`%pip`, `display(Image(...))`) | Local Python CLI (`.venv\Scripts\python.exe CodingAgent.py`) |
| LLM node name | `agent` | `llm` |
| `save_memory` permission | Prompts in `NEEDS_PERMISSION` | Runs without prompting |
| Voice input (`/voice`) | Not included | Local mic recording + AssemblyAI transcription |
| Spoken output (TTS) | Not included | Offline `pyttsx3` playback + `/tts` toggle |

## Setup

1. **Create and activate a virtual environment**:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:

   ```powershell
   pip install -U python-dotenv langchain langchain-google-genai langgraph langchain-community langchain-experimental langchain-tavily rich ipython ipykernel assemblyai sounddevice soundfile pyttsx3
   ```

3. **Configure `.env`** in the project root (ignored by Git):

   ```env
   GOOGLE_API_KEY=your_google_gemini_api_key
   # Optional: enables Tavily web search (tavilyAPI is also accepted)
   TAVILY_API_KEY=your_tavily_api_key
   # Optional: enables /voice speech-to-text transcription
   ASSEMBLYAI_API_KEY=your_assemblyai_api_key
   ```

## Usage

### Option 1: `CodingAgent.py` (Recommended — Full CLI + Voice + TTS)
Run in a local VS Code or PowerShell terminal (required so Python can access your microphone and speakers):

```powershell
.\.venv\Scripts\python.exe CodingAgent.py
```

Available commands at `>`:
- Type any coding task directly
- `/voice` — record from microphone (press `Enter` to stop) and transcribe via AssemblyAI
- `/tts` — toggle spoken responses on/off
- `/exit` — quit the agent

### Option 2: `CodingAgent.ipynb` (Tutorial + Consolidated Agent)
1. Open [`CodingAgent.ipynb`](CodingAgent.ipynb) in VS Code and select the `.venv` Python kernel.
2. Run only the **Consolidated coding agent** setup cell (avoid **Run All**, as earlier tutorial cells run live model calls and modify files).
3. Run the `chat()` cell to start chatting (`You >`, `/exit` to quit).
