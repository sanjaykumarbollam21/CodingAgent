# CodingAgent

An interactive AI coding agent built with **LangGraph**, **LangChain**, and **Google Gemini** (`google_genai:gemini-3.5-flash-lite`), featuring workspace-scoped file management, code search, shell execution, optional web search, persistent rules/memory, and human-in-the-loop (HITL) approval for risky tool calls.

## Repository Structure

- [`CodingAgent.ipynb`](CodingAgent.ipynb) — Step-by-step tutorial notebook progressing from a minimal LangGraph graph to a full coding agent, plus a **Consolidated coding agent** section at the end for interactive use (`chat()`).
- [`Coding_Agent.ipynb`](Coding_Agent.ipynb) — Standalone, single-cell consolidated version of the interactive coding agent with Rich terminal UI.
- [`my_project/`](my_project/) — Sample workspace directory used while testing file creation, editing, search, project rules (`CLAUDE.md`), and agent memory (`MEMORY.md`).
- [`secret.txt`](secret.txt) — Sample file outside `my_project/` used in notebook exercises to verify workspace path sandboxing.
- [`.gitignore`](.gitignore) — Excludes `.env`, `.env.*`, `.vscode/`, `__pycache__/`, `*.pyc`, and `.ipynb_checkpoints/`.

## Key Features

- **LangGraph Workflow (`StateGraph` + `InMemorySaver`)**:
  - `agent` node invokes Gemini bound to the registered tools and injects dynamic system instructions.
  - `route` checks whether tool calls require user confirmation.
  - `human_review` node uses `langgraph.types.interrupt` to pause execution and request user approval before running risky tools.
  - `tools` node executes approved tools via `ToolNode`.
- **Tools**:
  - `read_file`, `write_file` (`FileManagementToolkit`, rooted at `WORKDIR`)
  - `glob_search`, `grep_search` (`FilesystemFileSearchMiddleware`, rooted at `WORKDIR`)
  - `edit_file` (exact single-match string replacement scoped inside `WORKDIR`)
  - `shell` (`ShellTool` for terminal command execution)
  - `save_memory` (appends user preferences and corrections to `MEMORY.md`)
  - `tavily_search` (optional `TavilySearch` web search when `TAVILY_API_KEY` is configured)
- **Human-in-the-Loop Permissions**:
  - Risky tools (`write_file`, `edit_file`, `terminal` / `shell`, `tavily_search` / `web_search`, `save_memory`) prompt for confirmation:
    1. **Yes** — approve once
    2. **Yes, and don't ask again** — approve for the session (for `shell`/`terminal`, scoped to the exact command)
    3. **No** — deny and feed the rejection back to the agent
- **Project Rules & Persistent Memory**:
  - Reads `CLAUDE.md` (project instructions) and `MEMORY.md` (agent-saved notes) from `WORKDIR` on every LLM call.

## Setup

1. **Create and activate a virtual environment**:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:

   ```powershell
   pip install -U python-dotenv langchain langchain-google-genai langgraph langchain-community langchain-experimental langchain-tavily rich ipython
   ```

3. **Configure environment variables**:

   Create a `.env` file in the project root (ignored by Git):

   ```env
   GOOGLE_API_KEY=your_google_gemini_api_key
   # Optional: enables Tavily web search
   TAVILY_API_KEY=your_tavily_api_key
   ```

## Usage

### Option 1: `CodingAgent.ipynb` (Recommended)
1. Open [`CodingAgent.ipynb`](CodingAgent.ipynb) in VS Code or Jupyter and select your `.venv` Python kernel.
2. Run only the **Consolidated coding agent** setup cell (avoid **Run All**, as earlier tutorial cells run live model calls and modify files).
3. Run the `chat()` cell, enter your coding task at the `You >` prompt, review permission prompts (`1`, `2`, or `3`), and type `/exit` to quit.

### Option 2: `Coding_Agent.ipynb`
1. Open [`Coding_Agent.ipynb`](Coding_Agent.ipynb) and select your `.venv` Python kernel.
2. Run the cell to initialize the graph and start `chat()`.
