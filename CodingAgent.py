import os
import re
from pathlib import Path
import assemblyai as aai

from collections.abc import Mapping, Sequence
from typing import Any, NotRequired

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphBubbleUp, GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from agent.approval_preview import (
    FILESYSTEM_MUTATION_TOOLS,
    build_approval_preview,
    detect_same_file_conflicts,
    normalize_conflict_path,
)
from agent.errors import (
    ToolCallValidationResult,
    build_tool_error_handler,
    classify_tool_output,
    normalize_tavily_error_response,
    sanitize_tool_exception,
    validate_tool_call,
)
from agent.messages import build_model_messages
from agent.permissions import (
    NEEDS_PERMISSION,
    ThreadPermissionStore,
    always_scope_description,
    get_thread_id,
    needs_asking as check_needs_asking,
    parse_resume_decisions,
    permission_key,
)
from agent.planning import (
    PLANNING_TOOL_NAMES,
    create_planning_tools,
    format_task_plan,
)
from agent.prompts import build_system_prompt
from config import load_config
from memory.store import create_save_memory_tool
from setup_workspace import initialize_workspace
from tools.analysis import create_analysis_tools
from tools.filesystem import (
    FileSnapshot,
    bind_expected_file_snapshot,
    capture_file_snapshot_and_text,
    create_filesystem_tools,
)
from tools.terminal import create_terminal_tool
from voice.audio import (
    LANGUAGE_ALIASES,
    SUPPORTED_LANGUAGES,
    cleanup_temp_audio,
    record_voice as _record_voice_impl,
    resolve_language,
    speak as _speak_impl,
    speech_to_text,
)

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
project_overview, python_outline = create_analysis_tools(WORKDIR)
create_plan, update_plan_step, get_plan, clear_plan = create_planning_tools()

os.chdir(WORKDIR)
shell = create_terminal_tool(WORKDIR)
tavily_api_key = CONFIG.tavily_api_key
web_search = (
    TavilySearch(max_results=5, tavily_api_key=tavily_api_key)
    if tavily_api_key
    else None
)

TOOLS = [
    read_file,
    write_file,
    glob_search,
    grep_search,
    edit_file,
    project_overview,
    python_outline,
    create_plan,
    update_plan_step,
    get_plan,
    clear_plan,
    shell,
]
if web_search is not None:
    TOOLS.append(web_search)

PERMISSION_STORE = ThreadPermissionStore()
ALLOWED_THIS_SESSION = PERMISSION_STORE


def needs_asking(call: Mapping[str, Any], *, thread_id: str | None = None) -> bool:
    return check_needs_asking(call, thread_id=thread_id, store=PERMISSION_STORE)

CLAUDE_MD = WORKDIR / "CLAUDE.md"
MEMORY_MD = WORKDIR / "MEMORY.md"

save_memory = create_save_memory_tool(
    WORKDIR,
    known_secrets=(
        CONFIG.google_api_key,
        CONFIG.tavily_api_key,
        CONFIG.assemblyai_api_key,
    ),
)

TOOLS.append(save_memory)
KNOWN_TOOL_NAMES: frozenset[str] = frozenset(t.name for t in TOOLS)

CURRENT_LANGUAGE = "en"
DEFAULT_RECURSION_LIMIT = 25

_SENSITIVE_ARG_KEYS = ("api_key", "apikey", "secret", "token", "password")
_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"tvly-[0-9A-Za-z\-_]{12,}"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{16,}"),
    re.compile(r"\bgh[pousr]_[0-9A-Za-z]{20,}"),
    re.compile(r"\bBearer\s+[0-9A-Za-z._\-]{16,}", re.IGNORECASE),
)


def _redact_secret_text(text: str) -> str:
    """Mask configured credential values and common token formats in display text."""
    redacted = text
    for secret in (CONFIG.google_api_key, CONFIG.tavily_api_key, CONFIG.assemblyai_api_key):
        if secret and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    for pattern in _SECRET_VALUE_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def system_prompt(task_plan: Mapping[str, Any] | None = None) -> SystemMessage:
    """Our rules, plus CLAUDE.md, MEMORY.md, and the active thread's task plan.
    Read again before every LLM call."""
    return build_system_prompt(
        WORKDIR,
        current_language=CURRENT_LANGUAGE,
        supported_languages=SUPPORTED_LANGUAGES,
        task_plan=task_plan,
    )

class AgentState(MessagesState):
    denied_call_ids: NotRequired[list[str]]
    task_plan: NotRequired[dict[str, Any] | None]
    pending_approvals: NotRequired[dict[str, dict[str, Any]]]
    expected_file_states: NotRequired[dict[str, dict[str, Any]]]


TOOL_NODE = ToolNode(
    TOOLS,
    handle_tool_errors=build_tool_error_handler(redact_fn=_redact_secret_text),
)


def llm(state: AgentState):
    """The LLM reads the system prompt and a deterministic bounded conversation
    projection (without mutating checkpointed state['messages'])."""
    model_with_tools = model.bind_tools(TOOLS)
    sys_msg = system_prompt(task_plan=state.get("task_plan"))
    projected_messages = build_model_messages(
        sys_msg,
        state["messages"],
        redact_fn=_redact_secret_text,
    )
    return {"messages": [model_with_tools.invoke(projected_messages)]}


def _collect_tool_node_outputs(
    exec_result: Any,
    executed_by_id: dict[str, ToolMessage],
    state_updates: dict[str, Any],
) -> None:
    """Normalize dict or Command/list results returned by ToolNode.invoke."""
    items = exec_result if isinstance(exec_result, list) else [exec_result]
    for item in items:
        if isinstance(item, Command):
            update = item.update if isinstance(item.update, Mapping) else {}
        elif isinstance(item, Mapping):
            update = item
        else:
            continue

        for msg in update.get("messages", ()):
            if isinstance(msg, ToolMessage):
                executed_by_id[str(msg.tool_call_id)] = msg
        for key, value in update.items():
            if key != "messages":
                state_updates[key] = value


def _validate_batch_calls(
    calls: Sequence[Any],
) -> tuple[bool, list[ToolCallValidationResult], list[dict[str, Any]]]:
    """Validate every tool call in an AIMessage, preserving usable IDs and structure."""
    seen_ids: set[str] = set()
    results: list[ToolCallValidationResult] = []
    valid_calls: list[dict[str, Any]] = []
    all_usable = True
    for call in calls:
        res = validate_tool_call(
            call,
            known_tools=KNOWN_TOOL_NAMES,
            seen_ids=seen_ids,
            redact_fn=_redact_secret_text,
        )
        results.append(res)
        if not res.has_usable_id or res.call_id is None:
            all_usable = False
        elif res.is_valid:
            valid_calls.append({"id": res.call_id, "name": res.tool_name, "args": res.args})
    return all_usable, results, valid_calls


def _normalize_executed_tool_message(
    msg: ToolMessage,
    *,
    tool_name: str,
) -> tuple[ToolMessage, bool]:
    """Normalize ToolMessage error status, redact leaked secrets, and detect uncertain mutations."""
    raw_content = msg.content
    raw_status = getattr(msg, "status", None)

    if tool_name == "tavily_search":
        tavily_err = normalize_tavily_error_response(
            raw_content,
            redact_fn=_redact_secret_text,
        )
        if tavily_err is not None:
            return (
                msg.model_copy(
                    update={"content": tavily_err.message, "status": "error"}
                ),
                tavily_err.uncertain_mutation,
            )

    classified = classify_tool_output(
        raw_content,
        tool_name=tool_name,
        status=raw_status,
        redact_fn=_redact_secret_text,
    )
    if classified is None:
        return msg, False

    updates: dict[str, Any] = {}
    if raw_status != "error":
        updates["status"] = "error"
    if isinstance(raw_content, str):
        safe_text = _redact_secret_text(raw_content)
        if safe_text != raw_content:
            updates["content"] = safe_text
    updated_msg = msg.model_copy(update=updates) if updates else msg
    return updated_msg, classified.uncertain_mutation


def tools(state: AgentState, config: RunnableConfig):
    """Run approved and safe tool calls sequentially where needed, preserving order and state."""
    last_msg = state["messages"][-1]
    if not isinstance(last_msg, AIMessage):
        return {
            "messages": [],
            "denied_call_ids": [],
            "pending_approvals": {},
            "expected_file_states": {},
        }

    all_usable, validations, valid_calls = _validate_batch_calls(last_msg.tool_calls)
    if not all_usable:
        return {
            "messages": [],
            "denied_call_ids": [],
            "pending_approvals": {},
            "expected_file_states": {},
        }

    denied_ids = set(state.get("denied_call_ids") or [])
    expected_map = dict(state.get("expected_file_states") or {})

    executed_by_id: dict[str, ToolMessage] = {}
    for v in validations:
        if not v.is_valid and v.call_id is not None and v.call_id not in denied_ids:
            err_msg = v.error.message if v.error is not None else "Error [invalid_arguments]: Invalid tool call."
            executed_by_id[v.call_id] = ToolMessage(
                content=err_msg,
                name=v.tool_name or None,
                tool_call_id=v.call_id,
                status="error",
            )

    allowed_calls = [c for c in valid_calls if str(c["id"]) not in denied_ids]

    state_updates: dict[str, Any] = {}
    working_state: dict[str, Any] = dict(state)
    aborted_by_uncertain_failure: str | None = None

    if allowed_calls:
        fs_calls = [c for c in allowed_calls if c["name"] in FILESYSTEM_MUTATION_TOOLS]
        conflict_keys = detect_same_file_conflicts(WORKDIR, fs_calls)
        for fcall in fs_calls:
            cid = str(fcall["id"])
            raw_fp = str((fcall.get("args") or {}).get("file_path", ""))
            if normalize_conflict_path(WORKDIR, raw_fp) in conflict_keys:
                executed_by_id[cid] = ToolMessage(
                    content=(
                        f"Error: conflicting mutations target '{raw_fp}' in the same batch; "
                        "no conflicting change was executed. Re-inspect the file and submit one operation per turn."
                    ),
                    name=str(fcall["name"]),
                    tool_call_id=cid,
                    status="error",
                )

        runnable_calls = [c for c in allowed_calls if str(c["id"]) not in executed_by_id]

        # Execute runnable calls in their original assistant-message order,
        # binding per-call expected snapshots sequentially for filesystem
        # mutations and propagating state updates (e.g. task_plan).
        # If an earlier call fails with an uncertain partial mutation (e.g.
        # terminal timeout or mid-execution internal error), halt remaining
        # runnable calls rather than continuing blindly.
        for call in runnable_calls:
            cid = str(call["id"])
            name = str(call["name"])
            if aborted_by_uncertain_failure is not None:
                executed_by_id[cid] = ToolMessage(
                    content=(
                        f"Error [batch_aborted]: Skipped '{name}' because an earlier call "
                        f"('{aborted_by_uncertain_failure}') failed with an uncertain partial "
                        "mutation. Re-inspect workspace state before continuing."
                    ),
                    name=name,
                    tool_call_id=cid,
                    status="error",
                )
                continue

            single_ai = AIMessage(content=last_msg.content, tool_calls=[call])
            step_messages: dict[str, ToolMessage] = {}
            step_updates: dict[str, Any] = {}
            try:
                if name in FILESYSTEM_MUTATION_TOOLS:
                    raw_fp = str((call.get("args") or {}).get("file_path", ""))
                    if cid in expected_map:
                        try:
                            snapshot = FileSnapshot.from_dict(expected_map[cid])
                        except Exception as snap_exc:
                            classified_snap = sanitize_tool_exception(
                                snap_exc,
                                tool_name=name,
                                redact_fn=_redact_secret_text,
                            )
                            executed_by_id[cid] = ToolMessage(
                                content=classified_snap.message,
                                name=name,
                                tool_call_id=cid,
                                status="error",
                            )
                            continue
                    else:
                        snapshot, _ = capture_file_snapshot_and_text(WORKDIR, raw_fp, read_text=False)
                    with bind_expected_file_snapshot(snapshot):
                        exec_result = TOOL_NODE.invoke({**working_state, "messages": [single_ai]}, config)
                else:
                    exec_result = TOOL_NODE.invoke({**working_state, "messages": [single_ai]}, config)
                _collect_tool_node_outputs(exec_result, step_messages, step_updates)
            except GraphBubbleUp:
                raise
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                classified_exc = sanitize_tool_exception(
                    exc,
                    tool_name=name,
                    redact_fn=_redact_secret_text,
                )
                executed_by_id[cid] = ToolMessage(
                    content=classified_exc.message,
                    name=name,
                    tool_call_id=cid,
                    status="error",
                )
                if classified_exc.uncertain_mutation:
                    aborted_by_uncertain_failure = name
                continue

            raw_msg = step_messages.get(cid)
            if raw_msg is None:
                executed_by_id[cid] = ToolMessage(
                    content=f"Error [internal_error]: Tool '{name}' produced no result message.",
                    name=name,
                    tool_call_id=cid,
                    status="error",
                )
            else:
                norm_msg, uncertain = _normalize_executed_tool_message(raw_msg, tool_name=name)
                executed_by_id[cid] = norm_msg
                if uncertain:
                    aborted_by_uncertain_failure = name

            for extra_id, extra_msg in step_messages.items():
                if extra_id != cid:
                    executed_by_id[extra_id] = extra_msg

            if step_updates:
                state_updates.update(step_updates)
                working_state.update(step_updates)

    ordered_messages: list[ToolMessage] = []
    for v in validations:
        cid = v.call_id
        if cid is None:
            continue
        if cid in denied_ids:
            ordered_messages.append(
                ToolMessage(
                    content=(
                        "The user said no, so this tool call "
                        "was not run. Ask what to do instead."
                    ),
                    name=v.tool_name or None,
                    tool_call_id=cid,
                )
            )
        elif cid in executed_by_id:
            ordered_messages.append(executed_by_id[cid])

    return {
        "messages": ordered_messages,
        "denied_call_ids": [],
        "pending_approvals": {},
        "expected_file_states": {},
        **state_updates,
    }


def route(state: AgentState, config: RunnableConfig):
    """No tool call means the task is done.
    Malformed calls without valid IDs fail safely; risky tool calls go to prepare_review."""
    last_msg = state["messages"][-1]
    calls = last_msg.tool_calls if isinstance(last_msg, AIMessage) else []
    if not calls:
        return END
    all_usable, _validations, valid_calls = _validate_batch_calls(calls)
    if not all_usable:
        return "tool_call_error"
    thread_id = get_thread_id(config)
    if any(needs_asking(c, thread_id=thread_id) for c in valid_calls):
        return "prepare_review"
    return "tools"


def tool_call_error(state: AgentState):
    """Fail safely at graph level when model tool calls lack valid unique IDs."""
    _ = state
    return {
        "messages": [
            AIMessage(
                content=(
                    "Error [invalid_arguments]: The model produced a malformed tool call "
                    "without a valid unique call ID, so no tools were executed."
                )
            )
        ],
        "denied_call_ids": [],
        "pending_approvals": {},
        "expected_file_states": {},
    }


def prepare_review(state: AgentState, config: RunnableConfig):
    """Capture pre-approval snapshots and diff previews once before entering human_review."""
    last_msg = state["messages"][-1]
    calls = last_msg.tool_calls if isinstance(last_msg, AIMessage) else []
    all_usable, _validations, valid_calls = _validate_batch_calls(calls)
    if not all_usable or not valid_calls:
        return {"pending_approvals": {}, "denied_call_ids": [], "expected_file_states": {}}
    thread_id = get_thread_id(config)
    pending_calls = [c for c in valid_calls if needs_asking(c, thread_id=thread_id)]
    if not pending_calls:
        return {"pending_approvals": {}, "denied_call_ids": [], "expected_file_states": {}}

    conflict_keys = detect_same_file_conflicts(WORKDIR, valid_calls)
    pending_approvals: dict[str, dict[str, Any]] = {}
    for call in pending_calls:
        cid = str(call["id"])
        name = str(call["name"])
        if name in FILESYSTEM_MUTATION_TOOLS:
            snapshot, preview = build_approval_preview(
                WORKDIR,
                call,
                redact_fn=_redact_secret_text,
            )
            raw_fp = str((call.get("args") or {}).get("file_path", ""))
            if preview and normalize_conflict_path(WORKDIR, raw_fp) in conflict_keys:
                preview += (
                    "\n[Batch conflict warning: multiple calls in this response target this file; "
                    "conflicting approved mutations will be rejected without changes.]"
                )
            pending_approvals[cid] = {
                "id": cid,
                "tool": name,
                "args": call["args"],
                "preview": preview,
                "snapshot": snapshot.to_dict(),
            }
        else:
            pending_approvals[cid] = {
                "id": cid,
                "tool": name,
                "args": call["args"],
                "preview": None,
                "snapshot": None,
            }

    return {
        "pending_approvals": pending_approvals,
        "denied_call_ids": [],
        "expected_file_states": {},
    }


def human_review(state: AgentState, config: RunnableConfig):
    """Pause using checkpointed prepare_review metadata and collect independent decisions."""
    last_msg = state["messages"][-1]
    calls = last_msg.tool_calls if isinstance(last_msg, AIMessage) else []
    all_usable, _validations, valid_calls = _validate_batch_calls(calls)
    if not all_usable:
        return {"denied_call_ids": [], "pending_approvals": {}, "expected_file_states": {}}
    thread_id = get_thread_id(config)
    pending_calls = [c for c in valid_calls if needs_asking(c, thread_id=thread_id)]
    if not pending_calls:
        return {"denied_call_ids": [], "pending_approvals": {}, "expected_file_states": {}}

    pending_map = state.get("pending_approvals") or {}
    interrupt_payload: list[dict[str, Any]] = []
    for c in pending_calls:
        cid = str(c["id"])
        entry = pending_map.get(cid)
        item: dict[str, Any] = {
            "tool": c["name"],
            "args": c["args"],
        }
        if isinstance(entry, Mapping) and entry.get("preview") is not None:
            item["id"] = cid
            item["preview"] = entry["preview"]
        interrupt_payload.append(item)

    resume_value = interrupt(interrupt_payload)
    decisions = parse_resume_decisions(resume_value, pending_calls)

    denied_ids: list[str] = []
    expected_states: dict[str, dict[str, Any]] = {}
    for call in pending_calls:
        cid = str(call["id"])
        decision = decisions[cid]
        if decision == "always" and thread_id is not None:
            PERMISSION_STORE.allow(thread_id, permission_key(call))
        if decision == "no":
            denied_ids.append(cid)
        elif call["name"] in FILESYSTEM_MUTATION_TOOLS:
            entry = pending_map.get(cid)
            snap = entry.get("snapshot") if isinstance(entry, Mapping) else None
            if isinstance(snap, Mapping):
                expected_states[cid] = dict(snap)
            else:
                # Fail closed if trusted pre-approval snapshot metadata is missing.
                expected_states[cid] = FileSnapshot(
                    rel_path=str((call.get("args") or {}).get("file_path", "")),
                    status="unreadable",
                    error="Error: missing pre-approval file snapshot metadata.",
                ).to_dict()

    if len(denied_ids) == len(calls):
        denied_messages = [
            ToolMessage(
                content=(
                    "The user said no, so this tool call "
                    "was not run. Ask what to do instead."
                ),
                name=str(c["name"]),
                tool_call_id=str(c["id"]).strip(),
            )
            for c in valid_calls
        ]
        return {
            "messages": denied_messages,
            "denied_call_ids": [],
            "pending_approvals": {},
            "expected_file_states": {},
        }

    return {
        "denied_call_ids": denied_ids,
        "pending_approvals": {},
        "expected_file_states": expected_states,
    }


def after_review(state: AgentState):
    """If all calls were denied, return denials to the LLM; otherwise run approved/safe tools."""
    if state["messages"][-1].type == "tool":
        return "llm"
    return "tools"


checkpointer = InMemorySaver()

builder = StateGraph(AgentState)
builder.add_node("llm", llm)
builder.add_node("tool_call_error", tool_call_error)
builder.add_node("prepare_review", prepare_review)
builder.add_node("human_review", human_review)
builder.add_node("tools", tools)
builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", route,
    ["prepare_review", "tools", "tool_call_error", END])
builder.add_edge("tool_call_error", END)
builder.add_edge("prepare_review", "human_review")
builder.add_conditional_edges("human_review", after_review,
    ["tools", "llm"])
builder.add_edge("tools", "llm")
claude_code = builder.compile(checkpointer=checkpointer)


console = Console()


def show_messages(messages, already_shown):
    for m in messages[already_shown:]:
        if isinstance(m, AIMessage):
            if m.text:
                console.print(f"\n:white_circle: {escape(_redact_secret_text(m.text))}")
            for call in m.tool_calls:
                if isinstance(call, Mapping):
                    cname = str(call.get("name", "<unknown>"))
                    safe_args = _redact_secret_text(str(call.get("args", {})))
                else:
                    cname = "<malformed>"
                    safe_args = _redact_secret_text(str(call))
                console.print(f"\n:green_circle: [bold]{escape(cname)}[/] {escape(safe_args)}")
        elif isinstance(m, ToolMessage):
            first_line = _redact_secret_text(str(m.content).split("\n")[0])
            console.print(f"   [grey50]{escape(first_line)}[/]")
    return len(messages)


def _format_call_details(call: dict[str, Any]) -> str:
    """Format a sensitive tool call clearly for user confirmation without secrets."""
    tool_name = str(call.get("tool", ""))
    preview = call.get("preview")
    lines = [f"[bold cyan]{escape(tool_name)}[/]"]
    if isinstance(preview, str) and preview.strip():
        lines.append(escape(_redact_secret_text(preview)))
        return "\n".join(lines)

    args = call.get("args") or {}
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
            try:
                choice = console.input("Choose 1, 2, or 3: ").strip()
            except (KeyboardInterrupt, EOFError):
                console.print("\n[yellow]Permission prompt interrupted; denying remaining action(s).[/]")
                decisions.extend(["no"] * (total - len(decisions)))
                return decisions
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


def record_voice() -> str | None:
    """Record microphone audio into a temporary WAV file until Enter is pressed."""
    return _record_voice_impl(console)


aai.settings.api_key = CONFIG.assemblyai_api_key


def speak(text: str, language_code: str = "en") -> None:
    """Read the agent's final response out loud in the active language."""
    _speak_impl(text, language_code, console=console, redact_fn=_redact_secret_text)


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
    try:
        choice = console.input("Choose 1, 2, or 3 (or en/te/hi): ")
    except (KeyboardInterrupt, EOFError):
        console.print("\n[yellow]Language selection cancelled.[/]")
        return None
    resolved = resolve_language(choice)
    if resolved is None:
        console.print("[red]Invalid choice.[/] Keeping current language.")
    return resolved


def build_run_config(
    thread_id: str = "1",
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> RunnableConfig:
    """Build a LangGraph RunnableConfig with thread_id and recursion_limit."""
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
    }


def format_runtime_error(exc: Exception) -> str:
    """Convert runtime exceptions into clear, secret-free user messages."""
    redacted = _redact_secret_text(str(exc)).strip()
    lowered = f"{type(exc).__name__} {redacted}".lower()

    if isinstance(exc, GraphRecursionError) or "recursion limit" in lowered:
        return (
            "Reached the maximum reasoning/tool-call recursion limit before finishing. "
            "Try breaking the request into smaller steps."
        )
    if "429" in lowered or "rate limit" in lowered or "quota" in lowered or "resourceexhausted" in lowered:
        return f"API rate limit or quota reached. Please wait and try again. ({redacted})"
    if isinstance(exc, TimeoutError) or "timeout" in lowered or "timed out" in lowered:
        return "Request timed out while waiting for the API. Please try again."
    if (
        isinstance(exc, ConnectionError)
        or "getaddrinfo" in lowered
        or "connecterror" in lowered
        or "connection" in lowered
        or "network" in lowered
    ):
        return "Network connection error while reaching the API. Check your internet connection and retry."
    if "interrupt" in lowered or "checkpoint" in lowered:
        return f"Workflow interrupt/resume error: {redacted or type(exc).__name__}"
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return f"Invalid response or input: {redacted or type(exc).__name__}"
    return f"Unexpected error ({type(exc).__name__}): {redacted or 'no details'}"


def show_help() -> None:
    """Display supported slash commands and usage notes."""
    console.print(
        Panel(
            "[bold]/help[/]            Show this command list\n"
            "[bold]/plan[/]            Show the active task plan for the current thread\n"
            "[bold]/status[/]          Show current model, workspace, thread, language, and modes\n"
            "[bold]/clear[/]           Clear the active conversation thread and task plan (keeps workspace & MEMORY.md)\n"
            "[bold]/voice[/]           Record from microphone and transcribe via AssemblyAI\n"
            "[bold]/lang \\[en|te|hi][/] Switch language (English, Telugu, Hindi)\n"
            "[bold]/tts[/]             Toggle spoken responses on/off\n"
            "[bold]/exit[/]            Quit the coding agent",
            title="Commands",
        )
    )


def get_thread_plan(config: RunnableConfig) -> dict[str, Any] | None:
    """Read the active thread's task_plan from graph state/checkpointer without invoking the LLM."""
    try:
        snapshot = claude_code.get_state(config)
        if isinstance(snapshot.values, Mapping):
            plan = snapshot.values.get("task_plan")
            return dict(plan) if isinstance(plan, Mapping) else None
    except Exception:
        pass
    try:
        tup = checkpointer.get_tuple(config)
        if tup and isinstance(tup.checkpoint, dict):
            plan = tup.checkpoint.get("channel_values", {}).get("task_plan")
            return dict(plan) if isinstance(plan, Mapping) else None
    except Exception:
        pass
    return None


def show_plan(config: RunnableConfig) -> None:
    """Display the active thread's task plan locally."""
    plan = get_thread_plan(config)
    console.print(Panel(escape(format_task_plan(plan)), title="Task Plan"))


def show_status(
    *,
    thread_id: str,
    tts_enabled: bool,
    recursion_limit: int,
) -> None:
    """Display current runtime status without exposing any API keys or secrets."""
    info = SUPPORTED_LANGUAGES[CURRENT_LANGUAGE]
    tts_state = "enabled" if tts_enabled else "muted"
    web_state = "enabled" if web_search is not None else "disabled (missing TAVILY_API_KEY)"
    voice_state = "configured" if bool(aai.settings.api_key) else "not configured (missing ASSEMBLYAI_API_KEY)"
    console.print(
        Panel(
            f"[bold]Model:[/] {escape(CONFIG.model_name)}\n"
            f"[bold]Workspace:[/] {escape(str(WORKDIR))}\n"
            f"[bold]Thread ID:[/] {escape(thread_id)}\n"
            f"[bold]Recursion limit:[/] {recursion_limit}\n"
            f"[bold]Language:[/] {escape(info['name'])} ({escape(info['native'])}) {escape(f'[{CURRENT_LANGUAGE}]')}\n"
            f"[bold]TTS:[/] {tts_state}\n"
            f"[bold]Web search:[/] {web_state}\n"
            f"[bold]Voice STT:[/] {voice_state}\n"
            "[bold]Terminal mode:[/] local subprocess (not a security sandbox)",
            title="Status",
        )
    )


def clear_conversation(thread_id: str) -> None:
    """Clear only the active thread's checkpoint state and session approvals."""
    delete_fn = getattr(checkpointer, "delete_thread", None)
    if callable(delete_fn):
        delete_fn(thread_id)
    PERMISSION_STORE.clear_thread(thread_id)
    console.print(
        f"[cyan]Cleared conversation for thread '{escape(thread_id)}'. "
        "Workspace files, CLAUDE.md, MEMORY.md, and other threads were preserved.[/]"
    )


def _checkpoint_message_count(config: RunnableConfig, fallback: int) -> int:
    """Return current checkpoint message count for thread recovery without dropping history."""
    try:
        tup = checkpointer.get_tuple(config)
        if tup and isinstance(tup.checkpoint, dict):
            msgs = tup.checkpoint.get("channel_values", {}).get("messages")
            if isinstance(msgs, list):
                return len(msgs)
    except Exception:
        pass
    return fallback


def _run_agent_turn(
    prompt_text: str,
    config: RunnableConfig,
    shown: int,
) -> tuple[dict[str, Any] | None, int]:
    """Invoke the agent graph with loading feedback, HITL interrupts, and safe error recovery."""
    try:
        with console.status("[cyan]Thinking...[/]", spinner="dots"):
            result = claude_code.invoke(
                {"messages": [HumanMessage(content=prompt_text)]},
                config,
            )
    except KeyboardInterrupt:
        console.print("\n[yellow]Turn interrupted by user.[/]")
        return None, _checkpoint_message_count(config, shown)
    except Exception as exc:
        console.print(f"[red]Agent error:[/] {escape(format_runtime_error(exc))}")
        return None, _checkpoint_message_count(config, shown)

    if not isinstance(result, dict) or not isinstance(result.get("messages"), list):
        console.print("[red]Agent error:[/] Received an invalid response from the agent workflow.")
        return None, _checkpoint_message_count(config, shown)

    shown = show_messages(result["messages"], shown)

    while "__interrupt__" in result:
        interrupts = result.get("__interrupt__") or []
        if not interrupts:
            console.print("[red]Agent error:[/] Empty permission interrupt payload.")
            return None, shown
        answer = ask_permission(interrupts[0].value)
        try:
            with console.status("[cyan]Executing approved actions...[/]", spinner="dots"):
                result = claude_code.invoke(Command(resume=answer), config)
        except KeyboardInterrupt:
            console.print("\n[yellow]Turn interrupted by user.[/]")
            return None, _checkpoint_message_count(config, shown)
        except Exception as exc:
            console.print(f"[red]Resume error:[/] {escape(format_runtime_error(exc))}")
            return None, _checkpoint_message_count(config, shown)

        if not isinstance(result, dict) or not isinstance(result.get("messages"), list):
            console.print("[red]Agent error:[/] Received an invalid response after resume.")
            return None, _checkpoint_message_count(config, shown)

        shown = show_messages(result["messages"], shown)

    return result, shown


def chat(
    *,
    thread_id: str = "1",
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> None:
    global CURRENT_LANGUAGE
    console.print(Panel.fit(
        "Welcome to our Claude Code!\n"
        f"Workspace: {WORKDIR} | Model: {CONFIG.model_name}\n"
        "Languages: English (en), Telugu (te), Hindi (hi)\n"
        "Type /help for commands, /voice to speak, /exit to quit."))
    config = build_run_config(thread_id=thread_id, recursion_limit=recursion_limit)
    shown = 0
    tts_enabled = True

    while True:
        lang_name = SUPPORTED_LANGUAGES[CURRENT_LANGUAGE]["name"]
        try:
            task = console.input(f"\n[bold][{lang_name}] >[/] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Goodbye![/]")
            break

        if not task:
            continue

        if task.startswith("/"):
            cmd = task.split()[0].lower()
            if cmd == "/exit":
                console.print("[yellow]Goodbye![/]")
                break
            if cmd == "/help":
                show_help()
                continue
            if cmd == "/plan":
                show_plan(config)
                continue
            if cmd == "/status":
                show_status(
                    thread_id=thread_id,
                    tts_enabled=tts_enabled,
                    recursion_limit=recursion_limit,
                )
                continue
            if cmd == "/clear":
                clear_conversation(thread_id)
                shown = 0
                continue
            if cmd == "/tts":
                tts_enabled = not tts_enabled
                state_label = "enabled" if tts_enabled else "muted"
                console.print(f"[cyan]Text-to-speech {state_label}.[/]")
                continue
            if cmd == "/lang":
                arg = task[len("/lang"):].strip()
                selected = select_language(arg)
                if selected:
                    CURRENT_LANGUAGE = selected
                    info = SUPPORTED_LANGUAGES[CURRENT_LANGUAGE]
                    console.print(f"[cyan]Language set to {info['name']} ({info['native']}).[/]")
                continue
            if cmd == "/voice":
                audio_path: str | None = None
                try:
                    audio_path = record_voice()
                    if not audio_path:
                        console.print("[yellow]Recording cancelled or no audio captured.[/]")
                        continue
                    with console.status("[cyan]Transcribing speech...[/]", spinner="dots"):
                        task = speech_to_text(audio_path, CURRENT_LANGUAGE)
                except KeyboardInterrupt:
                    console.print("\n[yellow]Voice input cancelled.[/]")
                    continue
                except Exception as exc:
                    console.print(f"[red]Voice input failed:[/] {escape(_redact_secret_text(str(exc)))}")
                    continue
                finally:
                    cleanup_temp_audio(audio_path)

                if not task:
                    console.print("[yellow]No speech detected.[/]")
                    continue
                console.print(f"[bold]You said:[/] {escape(task)}")
            else:
                console.print(
                    f"[yellow]Unknown command:[/] {escape(cmd)}. "
                    "Type [bold]/help[/] to list supported commands."
                )
                continue

        prompt_text = task if CURRENT_LANGUAGE == "en" else f"[Respond in {lang_name}] {task}"
        result, shown = _run_agent_turn(prompt_text, config, shown)
        if result is None:
            continue

        messages = result["messages"]
        if messages:
            final_msg = messages[-1]
            if tts_enabled and isinstance(final_msg, AIMessage) and final_msg.text and not final_msg.tool_calls:
                speak(final_msg.text, CURRENT_LANGUAGE)


if __name__ == "__main__":
    chat()