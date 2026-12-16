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

from collections.abc import Mapping
from typing import Any, NotRequired

from langchain.chat_models import init_chat_model
from langchain.tools import tool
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

from agent.permissions import (
    NEEDS_PERMISSION,
    ThreadPermissionStore,
    always_scope_description,
    get_thread_id,
    needs_asking as check_needs_asking,
    parse_resume_decisions,
    permission_key,
)
from config import load_config
from setup_workspace import initialize_workspace
from tools.filesystem import create_filesystem_tools
from tools.terminal import create_terminal_tool

BASE_DIR = Path(__file__).resolve().parent
CONFIG = load_config(BASE_DIR)

model = init_chat_model(
    CONFIG.model_name,
    api_key=CONFIG.google_api_key,
)

WORKDIR = CONFIG.workdir
initialize_workspace(WORKDIR)

read_file, write_file, glob_search, grep_search, edit_file = create_filesystem_tools(
    WORKDIR
)

os.chdir(WORKDIR)
shell = create_terminal_tool(WORKDIR)
tavily_api_key = CONFIG.tavily_api_key
web_search = (
    TavilySearch(max_results=5, tavily_api_key=tavily_api_key)
    if tavily_api_key
    else None
)

TOOLS = [read_file, write_file, glob_search,
    grep_search, edit_file, shell]
if web_search is not None:
    TOOLS.append(web_search)

PERMISSION_STORE = ThreadPermissionStore()
ALLOWED_THIS_SESSION = PERMISSION_STORE


def needs_asking(call: Mapping[str, Any], *, thread_id: str | None = None) -> bool:
    return check_needs_asking(call, thread_id=thread_id, store=PERMISSION_STORE)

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
- glob_search and grep_search return workspace-relative paths without a leading "/". Use those relative paths directly with file tools.
- When the user tells you a preference or corrects you, save it with save_memory.
- Don't save what is already in the code or in CLAUDE.md.
{lang_rule}

Project rules from CLAUDE.md:
{rules}

Your notes from MEMORY.md:
{notes}""")

class AgentState(MessagesState):
    denied_call_ids: NotRequired[list[str]]


TOOL_NODE = ToolNode(TOOLS, handle_tool_errors=True)


def llm(state: AgentState):
    """The LLM reads the system prompt and the conversation,
    and asks for a tool or replies."""
    model_with_tools = model.bind_tools(TOOLS)
    return {"messages": [model_with_tools.invoke(
        [system_prompt()] + state["messages"])]}


def tools(state: AgentState):
    """Run approved and safe tool calls, preserving original order with any denials."""
    last_msg = state["messages"][-1]
    if not isinstance(last_msg, AIMessage):
        return {"messages": [], "denied_call_ids": []}

    denied_ids = set(state.get("denied_call_ids") or [])
    if not denied_ids:
        result = TOOL_NODE.invoke({"messages": [last_msg]})
        return {"messages": result["messages"], "denied_call_ids": []}

    allowed_calls = [c for c in last_msg.tool_calls if str(c["id"]) not in denied_ids]
    executed_by_id: dict[str, ToolMessage] = {}
    if allowed_calls:
        filtered_ai = AIMessage(content=last_msg.content, tool_calls=allowed_calls)
        exec_result = TOOL_NODE.invoke({"messages": [filtered_ai]})
        for msg in exec_result["messages"]:
            if isinstance(msg, ToolMessage):
                executed_by_id[str(msg.tool_call_id)] = msg

    ordered_messages: list[ToolMessage] = []
    for call in last_msg.tool_calls:
        cid = str(call["id"])
        if cid in denied_ids:
            ordered_messages.append(
                ToolMessage(
                    content=(
                        "The user said no, so this tool call "
                        "was not run. Ask what to do instead."
                    ),
                    tool_call_id=cid,
                )
            )
        elif cid in executed_by_id:
            ordered_messages.append(executed_by_id[cid])

    return {"messages": ordered_messages, "denied_call_ids": []}


def route(state: AgentState, config: RunnableConfig):
    """No tool call means the task is done.
    Risky tool calls go to review first."""
    last_msg = state["messages"][-1]
    calls = last_msg.tool_calls if isinstance(last_msg, AIMessage) else []
    if not calls:
        return END
    thread_id = get_thread_id(config)
    if any(needs_asking(c, thread_id=thread_id) for c in calls):
        return "human_review"
    return "tools"


def human_review(state: AgentState, config: RunnableConfig):
    """Pause the graph and collect independent approval for each sensitive tool call."""
    last_msg = state["messages"][-1]
    calls = last_msg.tool_calls if isinstance(last_msg, AIMessage) else []
    thread_id = get_thread_id(config)
    pending_calls = [c for c in calls if needs_asking(c, thread_id=thread_id)]
    if not pending_calls:
        return {"denied_call_ids": []}

    resume_value = interrupt(
        [{"tool": c["name"], "args": c["args"]} for c in pending_calls]
    )
    decisions = parse_resume_decisions(resume_value, pending_calls)

    denied_ids: list[str] = []
    for call in pending_calls:
        cid = str(call["id"])
        decision = decisions[cid]
        if decision == "always" and thread_id is not None:
            PERMISSION_STORE.allow(thread_id, permission_key(call))
        elif decision == "no":
            denied_ids.append(cid)

    if len(denied_ids) == len(calls):
        denied_messages = [
            ToolMessage(
                content=(
                    "The user said no, so this tool call "
                    "was not run. Ask what to do instead."
                ),
                tool_call_id=c["id"],
            )
            for c in calls
        ]
        return {"messages": denied_messages, "denied_call_ids": []}

    return {"denied_call_ids": denied_ids}


def after_review(state: AgentState):
    """If all calls were denied, return denials to the LLM; otherwise run approved/safe tools."""
    if state["messages"][-1].type == "tool":
        return "llm"
    return "tools"


checkpointer = InMemorySaver()

builder = StateGraph(AgentState)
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

_SENSITIVE_ARG_KEYS = ("api_key", "apikey", "secret", "token", "password")


def _redact_secret_text(text: str) -> str:
    """Mask configured credential values if they appear inside display text."""
    redacted = text
    for secret in (CONFIG.google_api_key, CONFIG.tavily_api_key, CONFIG.assemblyai_api_key):
        if secret and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _format_call_details(call: dict[str, Any]) -> str:
    """Format a sensitive tool call clearly for user confirmation without secrets."""
    tool_name = str(call.get("tool", ""))
    args = call.get("args") or {}
    lines = [f"[bold cyan]{escape(tool_name)}[/]"]
    if isinstance(args, dict):
        for k, v in args.items():
            key_lower = str(k).lower()
            if any(marker in key_lower for marker in _SENSITIVE_ARG_KEYS):
                val_str = "'[REDACTED]'"
            else:
                val_str = _redact_secret_text(repr(v))
                if len(val_str) > 300:
                    val_str = val_str[:297] + "..."
            lines.append(f"  [bold]{escape(str(k))}:[/] {escape(val_str)}")
    else:
        lines.append(f"  {escape(_redact_secret_text(str(args)))}")
    return "\n".join(lines)


def ask_permission(calls: list[dict[str, Any]]) -> list[str]:
    """Prompt independently for each sensitive tool call and validate user input."""
    decisions: list[str] = []
    batch_always_keys: set[tuple[Any, ...]] = set()
    total = len(calls)

    for idx, call in enumerate(calls, start=1):
        call_obj = {"name": call["tool"], "args": call.get("args") or {}}
        key = permission_key(call_obj)
        if key in batch_always_keys:
            console.print(
                f"[cyan]Auto-approved ({idx}/{total}) {escape(str(call['tool']))} "
                "via 'Always' selected earlier in this batch.[/]"
            )
            decisions.append("always")
            continue

        scope_desc = always_scope_description(call_obj)
        title = "Permission" if total == 1 else f"Permission ({idx}/{total})"
        details = _format_call_details(call)
        console.print(
            Panel(
                f"{details}\n\n"
                "Do you want to proceed?\n"
                "1. Yes (once)\n"
                f"2. Always (allow {escape(scope_desc)})\n"
                "3. No (deny this action)",
                title=title,
            )
        )
        while True:
            choice = console.input("Choose 1, 2, or 3: ").strip()
            if choice == "1":
                decisions.append("yes")
                break
            if choice == "2":
                decisions.append("always")
                batch_always_keys.add(key)
                break
            if choice == "3":
                decisions.append("no")
                break
            console.print("[yellow]Invalid choice. Please enter 1, 2, or 3.[/]")

    return decisions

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

aai.settings.api_key = CONFIG.assemblyai_api_key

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