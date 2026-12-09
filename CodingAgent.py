import os
from pathlib import Path
import assemblyai as aai
import numpy as np
import pyttsx3
import sounddevice as sd
import soundfile as sf

from dotenv import load_dotenv
from langchain.agents.middleware import FilesystemFileSearchMiddleware
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_community.agent_toolkits import FileManagementToolkit
from langchain_community.tools import ShellTool
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    raise ValueError("GOOGLE_API_KEY is missing from .env.")

model = init_chat_model(
    "google_genai:gemini-3.5-flash-lite",
    api_key=google_api_key,
)

WORKDIR = (BASE_DIR / "my_project").resolve()
WORKDIR.mkdir(exist_ok=True)
(WORKDIR / "hello.py").write_text('print("Hello, World!")\n', encoding="utf-8")
(WORKDIR / "add.py").write_text("a = 2\nb = 3\nprint('Sum:', a - b)\n", encoding="utf-8")
(WORKDIR / "utils").mkdir(exist_ok=True)
(WORKDIR / "utils" / "calculator.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
(WORKDIR / "CLAUDE.md").write_text("# Project rules\n- Use Python 3.\n- Keep functions short.\n", encoding="utf-8")

toolkit = FileManagementToolkit(
    root_dir=str(WORKDIR),
    selected_tools=["read_file", "write_file"],
)
read_file, write_file = toolkit.get_tools()

search = FilesystemFileSearchMiddleware(root_path=str(WORKDIR))
glob_search, grep_search = search.tools

@tool
def edit_file(file_path: str, old_text: str, new_text: str) -> str:
    """Replace old_text with new_text in a file.
    old_text must appear exactly once."""
    p = (WORKDIR / file_path).resolve()
    if not p.is_relative_to(WORKDIR):
        return f"Error: {file_path} is outside the workspace."
    if not p.is_file():
        return f"Error: {file_path} does not exist."
    content = p.read_text(encoding="utf-8")
    count = content.count(old_text)
    if count != 1:
        return f"Error: old_text found {count} times in {file_path}; it must appear exactly once."
    p.write_text(content.replace(old_text, new_text), encoding="utf-8")
    return f"Updated {file_path}."

os.chdir(WORKDIR)
shell = ShellTool()
tavily_api_key = os.getenv("TAVILY_API_KEY") or os.getenv("tavilyAPI")
web_search = (
    TavilySearch(max_results=5, tavily_api_key=tavily_api_key)
    if tavily_api_key
    else None
)

TOOLS = [read_file, write_file, glob_search,
    grep_search, edit_file, shell]
if web_search is not None:
    TOOLS.append(web_search)

NEEDS_PERMISSION = {"write_file", "edit_file",
    "terminal", "tavily_search"}

ALLOWED_THIS_SESSION = set()

def permission_key(call):
    """A 'don't ask again' for terminal covers
    that exact command, not every command."""
    if call["name"] == "terminal":
        return ("terminal", str(call["args"].get("commands")))
    return (call["name"], None)

def needs_asking(call) -> bool:
    return (call["name"] in NEEDS_PERMISSION
            and permission_key(call) not in ALLOWED_THIS_SESSION)

CLAUDE_MD = WORKDIR / "CLAUDE.md"
MEMORY_MD = WORKDIR / "MEMORY.md"

@tool
def save_memory(note: str) -> str:
    """Save one short note to remember in future conversations,
    like a preference or a correction from the user."""
    with MEMORY_MD.open("a", encoding="utf-8") as f:
        f.write(f"- {note.strip()}\n")
    return "Saved 1 memory."

TOOLS.append(save_memory)

def system_prompt() -> SystemMessage:
    """Our rules, plus CLAUDE.md and MEMORY.md.
    Read again before every LLM call."""
    rules = CLAUDE_MD.read_text(encoding="utf-8") if CLAUDE_MD.exists() else "No rules yet."
    notes = MEMORY_MD.read_text(encoding="utf-8") if MEMORY_MD.exists() else "No notes yet."
    return SystemMessage(content=f"""You are a coding agent like Claude Code. You work in {WORKDIR}.

Rules:
- glob_search and grep_search give paths that start with "/". Remove that "/" before you use the path with another file tool.
- When the user tells you a preference or corrects you, save it with save_memory.
- Don't save what is already in the code or in CLAUDE.md.

Project rules from CLAUDE.md:
{rules}

Your notes from MEMORY.md:
{notes}""")

def llm(state: MessagesState):
    """The LLM reads the system prompt and the conversation,
    and asks for a tool or replies."""
    model_with_tools = model.bind_tools(TOOLS)
    return {"messages": [model_with_tools.invoke(
        [system_prompt()] + state["messages"])]}

def tools(state: MessagesState):
    """Run the tools the LLM asked for."""
    return ToolNode(TOOLS, handle_tool_errors=True).invoke(state)

def route(state: MessagesState):
    """No tool call means the task is done.
    Risky tool calls go to review first."""
    last_msg = state["messages"][-1]
    calls = last_msg.tool_calls if isinstance(last_msg, AIMessage) else []
    if not calls:
        return END
    if any(needs_asking(c) for c in calls):
        return "human_review"
    return "tools"


def human_review(state: MessagesState):
    """Pause the graph, and ask us about the risky tool calls."""
    last_msg = state["messages"][-1]
    calls = last_msg.tool_calls if isinstance(last_msg, AIMessage) else []
    answer = interrupt([{"tool": c["name"], "args": c["args"]}
                        for c in calls if needs_asking(c)])
    if answer == "no":
        denied = [ToolMessage(
            content="The user said no, so this tool call "
                    "was not run. Ask what to do instead.",
            tool_call_id=c["id"]) for c in calls]
        return {"messages": denied}
    if answer == "always":
        for c in calls:
            if c["name"] in NEEDS_PERMISSION:
                ALLOWED_THIS_SESSION.add(permission_key(c))
    return {}

def after_review(state: MessagesState):
    """After a 'no', the LLM reads the denial.
    Otherwise, the tools run."""
    if state["messages"][-1].type == "tool":
        return "llm"
    return "tools"


checkpointer = InMemorySaver()

builder = StateGraph(MessagesState)
builder.add_node("llm", llm)
builder.add_node("human_review", human_review)
builder.add_node("tools", tools)
builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", route,
    ["human_review", "tools", END])
builder.add_conditional_edges("human_review", after_review,
    ["tools", "llm"])
builder.add_edge("tools", "llm")
claude_code = builder.compile(checkpointer=checkpointer)


console = Console()


def show_messages(messages, already_shown):
    for m in messages[already_shown:]:
        if isinstance(m, AIMessage):
            if m.text:
                console.print(f"\n:white_circle: {escape(m.text)}")
            for call in m.tool_calls:
                console.print(f"\n:green_circle: [bold]{call['name']}[/] {escape(str(call['args']))}")
        elif isinstance(m, ToolMessage):
            first_line = str(m.content).split("\n")[0]
            console.print(f"   [grey50]{escape(first_line)}[/]")
    return len(messages)

def ask_permission(calls):
    text = "\n".join(f"{c['tool']} {escape(str(c['args']))}"
                     for c in calls)
    console.print(Panel(f"{text}\n\nDo you want to proceed?\n"
                        "1. Yes\n2. Yes, and don't ask again\n3. No",
                        title="Permission"))
    choice = console.input("Choose 1, 2, or 3: ")
    if choice == "1":
        return "yes"
    if choice == "2":
        return "always"
    return "no"

def record_voice():
    """Record microphone audio until the user presses Enter and save voice.wav."""
    chunks = []

    def save_chunk(indata, frames, time, status):
        chunks.append(indata.copy())

    with sd.InputStream(samplerate=16000, channels=1, callback=save_chunk):
        console.input("[bold red]● Recording[/] Press Enter to stop ")
    if not chunks:
        return None
    voice_path = WORKDIR / "voice.wav"
    sf.write(voice_path, np.concatenate(chunks), 16000)
    return str(voice_path)

aai.settings.api_key = os.getenv("ASSEMBLYAI_API_KEY") or ""

def speech_to_text(audio_path):
    """Transcribe an audio file to text using AssemblyAI."""
    if not audio_path:
        return ""
    if not aai.settings.api_key:
        raise ValueError("ASSEMBLYAI_API_KEY is missing from .env.")
    transcript = aai.Transcriber().transcribe(audio_path)
    if transcript.status == aai.TranscriptStatus.error:
        raise RuntimeError(transcript.error or "Transcription failed.")
    return (transcript.text or "").strip()

def speak(text: str):
    """Read the agent's final response out loud using local TTS."""
    cleaned = text.replace("`", "").strip()
    if not cleaned:
        return
    try:
        engine = pyttsx3.init()
        engine.say(cleaned)
        engine.runAndWait()
        engine.stop()
    except Exception as exc:
        console.print(f"[yellow]TTS unavailable:[/] {escape(str(exc))}")

def chat():
    console.print(Panel.fit(
        "Welcome to our Claude Code!\n"
        "Commands: /voice to speak, /tts to toggle speech, /exit to quit."))
    config: RunnableConfig = {"configurable": {"thread_id": "1"}}
    shown = 0
    tts_enabled = True
    while True:
        task = console.input("\n[bold]>[/] ").strip()
        if not task:
            continue
        if task == "/exit":
            break
        if task == "/tts":
            tts_enabled = not tts_enabled
            state_label = "enabled" if tts_enabled else "muted"
            console.print(f"[cyan]Text-to-speech {state_label}.[/]")
            continue
        if task == "/voice":
            try:
                audio_path = record_voice()
                task = speech_to_text(audio_path)
            except Exception as exc:
                console.print(f"[red]Voice input failed:[/] {escape(str(exc))}")
                continue
            if not task:
                console.print("[yellow]No speech detected.[/]")
                continue
            console.print(f"[bold]You said:[/] {escape(task)}")
        result = claude_code.invoke(
            {"messages": [HumanMessage(content=task)]}, config)
        shown = show_messages(result["messages"], shown)
        while "__interrupt__" in result:
            answer = ask_permission(result["__interrupt__"][0].value)
            result = claude_code.invoke(Command(resume=answer), config)
            shown = show_messages(result["messages"], shown)
        final_msg = result["messages"][-1]
        if tts_enabled and isinstance(final_msg, AIMessage) and final_msg.text and not final_msg.tool_calls:
            speak(final_msg.text)

if __name__ == "__main__":
    chat()