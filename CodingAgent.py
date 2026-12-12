import ctypes
import os
import tempfile
from pathlib import Path
import assemblyai as aai
from gtts import gTTS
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

SUPPORTED_LANGUAGES: dict[str, dict[str, str]] = {
    "en": {"name": "English", "native": "English", "aai_code": "en", "tts_code": "en"},
    "te": {"name": "Telugu", "native": "తెలుగు", "aai_code": "te", "tts_code": "te"},
    "hi": {"name": "Hindi", "native": "हिन्दी", "aai_code": "hi", "tts_code": "hi"},
}

LANGUAGE_ALIASES: dict[str, str] = {
    "1": "en", "en": "en", "english": "en",
    "2": "te", "te": "te", "telugu": "te", "తెలుగు": "te",
    "3": "hi", "hi": "hi", "hindi": "hi", "हिन्दी": "hi", "हिंदी": "hi",
}

CURRENT_LANGUAGE = "en"


def resolve_language(value: str) -> str | None:
    """Resolve a language name, code, or menu number to a supported language key."""
    return LANGUAGE_ALIASES.get(value.strip().lower())


def system_prompt() -> SystemMessage:
    """Our rules, plus CLAUDE.md and MEMORY.md.
    Read again before every LLM call."""
    rules = CLAUDE_MD.read_text(encoding="utf-8") if CLAUDE_MD.exists() else "No rules yet."
    notes = MEMORY_MD.read_text(encoding="utf-8") if MEMORY_MD.exists() else "No notes yet."
    lang_info = SUPPORTED_LANGUAGES[CURRENT_LANGUAGE]
    if CURRENT_LANGUAGE == "en":
        lang_rule = "- Always respond to the user in English, even if earlier messages used another language."
    else:
        lang_rule = (
            f"- IMPORTANT: Always respond to the user in {lang_info['name']} ({lang_info['native']}) "
            f"using natural {lang_info['name']} script, even if earlier messages in the conversation "
            "used a different language. Keep file paths, code, symbol names, and terminal commands unchanged."
        )
    return SystemMessage(content=f"""You are a coding agent like Claude Code. You work in {WORKDIR}.

Rules:
- glob_search and grep_search give paths that start with "/". Remove that "/" before you use the path with another file tool.
- When the user tells you a preference or corrects you, save it with save_memory.
- Don't save what is already in the code or in CLAUDE.md.
{lang_rule}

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

def speech_to_text(audio_path: str | None, language_code: str = "en") -> str:
    """Transcribe an audio file to text in the selected language using AssemblyAI."""
    if not audio_path:
        return ""
    if not aai.settings.api_key:
        raise ValueError("ASSEMBLYAI_API_KEY is missing from .env.")
    lang_info = SUPPORTED_LANGUAGES.get(language_code, SUPPORTED_LANGUAGES["en"])
    config = aai.TranscriptionConfig(
        language_code=lang_info["aai_code"],
        speech_models=["universal-2"],
    )
    transcript = aai.Transcriber().transcribe(audio_path, config=config)
    if transcript.status == aai.TranscriptStatus.error:
        raise RuntimeError(transcript.error or "Transcription failed.")
    return (transcript.text or "").strip()


def _play_mp3_windows(path: str):
    """Play an MP3 file synchronously using the built-in Windows MCI API."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        raise RuntimeError("Windows MCI playback is only supported on Windows.")
    mci = windll.winmm
    buf = ctypes.create_unicode_buffer(256)
    try:
        for cmd in (
            f'open "{path}" type mpegvideo alias tts_audio',
            "play tts_audio wait",
        ):
            err = mci.mciSendStringW(cmd, buf, 256, 0)
            if err != 0:
                mci.mciGetErrorStringW(err, buf, 256)
                raise RuntimeError(f"Audio playback error {err}: {buf.value}")
    finally:
        mci.mciSendStringW("close tts_audio", None, 0, 0)


def speak(text: str, language_code: str = "en"):
    """Read the agent's final response out loud in the active language."""
    cleaned = text.replace("`", "").replace("*", "").replace("#", "").strip()
    if not cleaned:
        return
    try:
        if language_code == "en":
            engine = pyttsx3.init()
            engine.say(cleaned)
            engine.runAndWait()
            engine.stop()
            return
        tts_code = SUPPORTED_LANGUAGES.get(language_code, SUPPORTED_LANGUAGES["en"])["tts_code"]
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            gTTS(text=cleaned, lang=tts_code).save(tmp_path)
            _play_mp3_windows(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    except Exception as exc:
        console.print(f"[yellow]TTS unavailable:[/] {escape(str(exc))}")


def select_language(arg: str = "") -> str | None:
    """Switch the active language interactively or from a /lang argument."""
    if arg:
        resolved = resolve_language(arg)
        if resolved is None:
            console.print("[red]Unsupported language.[/] Choose English (`en`), Telugu (`te`), or Hindi (`hi`).")
        return resolved
    console.print(Panel(
        "1. English (en)\n"
        "2. Telugu / తెలుగు (te)\n"
        "3. Hindi / हिन्दी (hi)",
        title="Select Language",
    ))
    choice = console.input("Choose 1, 2, or 3 (or en/te/hi): ")
    resolved = resolve_language(choice)
    if resolved is None:
        console.print("[red]Invalid choice.[/] Keeping current language.")
    return resolved


def chat():
    global CURRENT_LANGUAGE
    console.print(Panel.fit(
        "Welcome to our Claude Code!\n"
        "Languages: English (en), Telugu (te), Hindi (hi)\n"
        "Commands: /voice to speak, /lang to switch language, /tts to toggle speech, /exit to quit."))
    config: RunnableConfig = {"configurable": {"thread_id": "1"}}
    shown = 0
    tts_enabled = True
    while True:
        lang_name = SUPPORTED_LANGUAGES[CURRENT_LANGUAGE]["name"]
        task = console.input(f"\n[bold][{lang_name}] >[/] ").strip()
        if not task:
            continue
        if task == "/exit":
            break
        if task == "/tts":
            tts_enabled = not tts_enabled
            state_label = "enabled" if tts_enabled else "muted"
            console.print(f"[cyan]Text-to-speech {state_label}.[/]")
            continue
        if task == "/lang" or task.startswith("/lang "):
            arg = task[5:].strip()
            selected = select_language(arg)
            if selected:
                CURRENT_LANGUAGE = selected
                info = SUPPORTED_LANGUAGES[CURRENT_LANGUAGE]
                console.print(f"[cyan]Language set to {info['name']} ({info['native']}).[/]")
            continue
        if task == "/voice":
            try:
                audio_path = record_voice()
                task = speech_to_text(audio_path, CURRENT_LANGUAGE)
            except Exception as exc:
                console.print(f"[red]Voice input failed:[/] {escape(str(exc))}")
                continue
            if not task:
                console.print("[yellow]No speech detected.[/]")
                continue
            console.print(f"[bold]You said:[/] {escape(task)}")
        prompt_text = task if CURRENT_LANGUAGE == "en" else f"[Respond in {lang_name}] {task}"
        result = claude_code.invoke(
            {"messages": [HumanMessage(content=prompt_text)]}, config)
        shown = show_messages(result["messages"], shown)
        while "__interrupt__" in result:
            answer = ask_permission(result["__interrupt__"][0].value)
            result = claude_code.invoke(Command(resume=answer), config)
            shown = show_messages(result["messages"], shown)
        final_msg = result["messages"][-1]
        if tts_enabled and isinstance(final_msg, AIMessage) and final_msg.text and not final_msg.tool_calls:
            speak(final_msg.text, CURRENT_LANGUAGE)

if __name__ == "__main__":
    chat()