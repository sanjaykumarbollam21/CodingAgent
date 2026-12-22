import argparse
import asyncio
import atexit
import difflib
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, NotRequired, cast

import assemblyai as aai
from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_tavily import TavilySearch
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphBubbleUp, GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt

from agent.approval_preview import (
    FILESYSTEM_MUTATION_TOOLS,
    build_approval_preview,
    detect_same_file_conflicts,
    normalize_conflict_path,
)
from agent.changes import (
    UNTRACKED_SIDE_EFFECT_TOOLS,
    RollbackPlan,
    TurnChangeState,
    execute_rollback,
    format_turn_changes,
    prepare_rollback,
    record_file_change,
    record_untracked_execution,
    sync_turn_change_state,
)
from agent.diagnostics import (
    _PLANNING_TOOL_NAMES,
    _VERIFICATION_TOOL_NAMES,
    AgentDiagnosticsReport,
    LiveProgressStore,
    OperationProgress,
    OperationStage,
    OperationStatus,
    build_process_diagnostics,
    collect_agent_diagnostics,
    derive_operation_progress,
    format_agent_diagnostics,
    format_process_status,
)
from agent.errors import (
    ClassifiedToolError,
    ToolCallValidationResult,
    ToolErrorCategory,
    build_tool_error_handler,
    classify_tool_output,
    normalize_tavily_error_response,
    sanitize_tool_exception,
    validate_tool_call,
)
from agent.messages import build_model_messages, estimate_message_chars
from agent.permissions import (
    DEFAULT_WORKSPACE_SCOPE,
    NEEDS_PERMISSION,
    ThreadPermissionStore,
    always_scope_description,
    get_thread_id,
    get_workspace_id,
    parse_resume_decisions,
    permission_key,
)
from agent.permissions import needs_asking as check_needs_asking
from agent.persistence import (
    PersistenceError,
    WorkspaceIsolationError,
    WorkspaceScopedSqliteSaver,
    create_sqlite_checkpointer,
    default_checkpoint_db_path,
)
from agent.planning import (
    create_planning_tools,
    format_task_plan,
    parse_task_plan,
    project_execution_strategy,
)
from agent.prompts import build_system_prompt
from agent.providers import (
    PROVIDER_SPECS,
    create_chat_model,
    resolve_provider_and_model,
    validate_provider_api_key,
)
from agent.recovery import (
    MAX_INVALID_TOOL_CALL_REPAIRS,
    BatchStepOutcome,
    check_call_blocked,
    clear_pending_repair_feedback,
    compute_turn_anchor,
    evaluate_batch_dependency,
    extract_target_path,
    mark_blocked_notified,
    record_denial,
    record_execution_outcome,
    record_invalid_tool_calls,
    should_stop_on_blocked_repeat,
    sync_turn_failure_state,
)
from agent.reports import build_execution_report, format_execution_report
from agent.tracing import (
    MAX_TRACE_DISPLAY_EVENTS,
    MAX_TRACE_OUTPUT_CHARS,
    ThreadRuntimeTraceStore,
    TraceEvent,
    TraceValidationError,
    TurnTraceState,
    classify_runtime_exception_safe,
    format_execution_trace,
    safe_action_digest_prefix,
    sync_turn_trace_state,
)
from config import (
    AppConfig,
    compute_workspace_id,
    generate_default_thread_id,
    load_config,
    validate_thread_id,
    validate_workspace_path,
)
from memory.store import create_save_memory_tool
from setup_workspace import initialize_workspace
from tools.analysis import create_analysis_tools
from tools.filesystem import (
    FileSnapshot,
    StaleFileError,
    bind_expected_file_snapshot,
    capture_file_snapshot_and_text,
    create_filesystem_tools,
)
from tools.git import create_git_tools
from tools.repo_index import create_repo_intelligence_tools
from tools.terminal import create_terminal_tool
from tools.verification import (
    create_verification_tools,
    format_verification_plan,
    plan_verification_for_changes,
)
from voice.audio import (
    SUPPORTED_LANGUAGES,
    cleanup_temp_audio,
    resolve_language,
    speech_to_text,
)
from voice.audio import record_voice as _record_voice_impl
from voice.audio import speak as _speak_impl

__all__ = ["NEEDS_PERMISSION"]

BASE_DIR = Path(__file__).resolve().parent
CONFIG: AppConfig = cast(AppConfig, None)
WORKDIR: Path = cast(Path, None)
WORKSPACE_ID: str = ""
model: Any = None

read_file: Any = None
write_file: Any = None
glob_search: Any = None
grep_search: Any = None
edit_file: Any = None
project_overview: Any = None
python_outline: Any = None
repo_map: Any = None
import_graph: Any = None
symbol_search: Any = None
symbol_references: Any = None
impact_analysis: Any = None
git_status: Any = None
git_diff: Any = None
git_log: Any = None
verify_syntax: Any = None
run_pytest: Any = None
run_pyright: Any = None
run_ruff: Any = None
create_plan: Any = None
update_plan_step: Any = None
get_plan: Any = None
clear_plan: Any = None
shell: Any = None
web_search: Any = None
save_memory: Any = None

TOOLS: list[Any] = []
KNOWN_TOOL_NAMES: frozenset[str] = frozenset()
TOOL_NODE: ToolNode = cast(ToolNode, None)

PERMISSION_STORE = ThreadPermissionStore()
ALLOWED_THIS_SESSION = PERMISSION_STORE
RUNTIME_TRACE_STORE = ThreadRuntimeTraceStore()
LIVE_PROGRESS_STORE = LiveProgressStore()
CURRENT_RUNTIME_CONTEXT: "RuntimeContext | None" = None


def needs_asking(
    call: Mapping[str, Any],
    *,
    thread_id: str | None = None,
    workspace_id: str | None = None,
) -> bool:
    ws = workspace_id if workspace_id is not None else (WORKSPACE_ID or None)
    return check_needs_asking(
        call,
        thread_id=thread_id,
        store=PERMISSION_STORE,
        workspace_id=ws,
    )


def _assert_active_workspace_config(config: RunnableConfig | None) -> None:
    """Fail closed if a config carries a workspace_id different from active WORKSPACE_ID."""
    cfg_ws = get_workspace_id(config)
    if cfg_ws is not None and WORKSPACE_ID and cfg_ws != WORKSPACE_ID:
        raise WorkspaceIsolationError(
            f"Workspace isolation violation: config targets '{cfg_ws}', "
            f"but active workspace is '{WORKSPACE_ID}'."
        )


CLAUDE_MD: Path = cast(Path, None)
MEMORY_MD: Path = cast(Path, None)

CURRENT_LANGUAGE = "en"
DEFAULT_RECURSION_LIMIT = 25

_SENSITIVE_ARG_KEYS = ("api_key", "apikey", "secret", "token", "password")
_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"tvly-[0-9A-Za-z\-_]{12,}"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{16,}"),
    re.compile(r"\bgh[pousr]_[0-9A-Za-z]{20,}"),
    re.compile(r"\bgithub_pat_[0-9A-Za-z_]{20,}"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}"),
    re.compile(r"\bBearer\s+[0-9A-Za-z._\-]{16,}", re.IGNORECASE),
)

_MAX_SESSION_SEEN_SECRETS = 32
_SESSION_SECRETS_LOCK = threading.Lock()
_SESSION_SEEN_SECRETS: list[str] = []


def _remember_session_secret(secret: str | None) -> None:
    """Retain a temporary session credential in memory for redaction after provider switches."""
    cleaned = secret.strip() if isinstance(secret, str) else ""
    if not cleaned:
        return
    with _SESSION_SECRETS_LOCK:
        if cleaned in _SESSION_SEEN_SECRETS:
            _SESSION_SEEN_SECRETS.remove(cleaned)
        _SESSION_SEEN_SECRETS.append(cleaned)
        while len(_SESSION_SEEN_SECRETS) > _MAX_SESSION_SEEN_SECRETS:
            _SESSION_SEEN_SECRETS.pop(0)


def _clear_session_secrets() -> None:
    with _SESSION_SECRETS_LOCK:
        _SESSION_SEEN_SECRETS.clear()


def _active_configured_secrets() -> tuple[str, ...]:
    """Return currently active and session-retained secret values for redaction."""
    ctx = CURRENT_RUNTIME_CONTEXT
    cfg = ctx.config if ctx is not None else CONFIG
    secrets: list[str] = list(cfg.configured_secrets()) if cfg is not None else []
    with _SESSION_SECRETS_LOCK:
        for s in _SESSION_SEEN_SECRETS:
            if s and s not in secrets:
                secrets.append(s)
    return tuple(secrets)


def _redact_secret_text(text: str) -> str:
    """Mask configured credential values and common token formats in display text."""
    redacted = text
    for secret in _active_configured_secrets():
        if secret and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    for pattern in _SECRET_VALUE_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def system_prompt(
    task_plan: Mapping[str, Any] | None = None,
    *,
    repair_feedback: str | None = None,
    turn_failures: int = 0,
    turn_denials: int = 0,
    recovery_exhausted: bool = False,
    verification_guidance: str | None = None,
) -> SystemMessage:
    """Our rules, plus CLAUDE.md, MEMORY.md, and the active thread's task plan.
    Read again before every LLM call."""
    return build_system_prompt(
        WORKDIR,
        current_language=CURRENT_LANGUAGE,
        supported_languages=SUPPORTED_LANGUAGES,
        task_plan=task_plan,
        repair_feedback=repair_feedback,
        turn_failures=turn_failures,
        turn_denials=turn_denials,
        recovery_exhausted=recovery_exhausted,
        verification_guidance=verification_guidance,
    )

class AgentState(MessagesState):
    denied_call_ids: NotRequired[list[str]]
    stop_after_denial: NotRequired[bool]
    task_plan: NotRequired[dict[str, Any] | None]
    pending_approvals: NotRequired[dict[str, dict[str, Any]]]
    expected_file_states: NotRequired[dict[str, dict[str, Any]]]
    failure_state: NotRequired[dict[str, Any]]
    trace_state: NotRequired[dict[str, Any]]
    change_state: NotRequired[dict[str, Any]]


MAX_LLM_TRANSIENT_RETRIES = 2
LLM_RETRY_BACKOFF_SECONDS: tuple[float, ...] = (0.5, 1.5)


def _llm_sleep(seconds: float) -> None:
    """Sleep between transient LLM retry attempts (monkeypatchable in tests)."""
    time.sleep(seconds)


_PERMANENT_QUOTA_BILLING_MARKERS: tuple[str, ...] = (
    "insufficient_quota",
    "insufficient quota",
    "exceeded your current quota",
    "plan and billing",
    "billing_hard_limit",
    "billing hard limit",
    "credit balance",
    "payment required",
    "account_deactivated",
)

_STRUCTURED_PERMANENT_CODES: frozenset[str] = frozenset(
    {
        "invalid_api_key",
        "api_key_invalid",
        "authentication_error",
        "permission_error",
        "invalid_request_error",
        "bad_request",
        "model_not_found",
        "not_found_error",
        "insufficient_quota",
        "billing_hard_limit_reached",
        "credit_balance_too_low",
        "account_deactivated",
    }
)

_STRUCTURED_TRANSIENT_CODES: dict[str, ToolErrorCategory] = {
    "rate_limit_exceeded": "rate_limit",
    "too_many_requests": "rate_limit",
    "resource_exhausted": "rate_limit",
    "timeout": "timeout",
    "request_timeout": "timeout",
    "overloaded_error": "network_or_api",
    "server_error": "network_or_api",
    "internal_server_error": "network_or_api",
    "service_unavailable": "network_or_api",
    "bad_gateway": "network_or_api",
    "gateway_timeout": "network_or_api",
}

_EXPLICIT_HTTP_STATUS_RE = re.compile(
    r"(?:^|[\s(\[:])(?:http(?:/[0-9.]+)?\s+|status(?:\s+code)?[:=\s]+)"
    r"(400|401|403|404|408|422|429|500|502|503|504)(?=$|[\s)\]:.,;])"
)


def _extract_structured_http_error(exc: BaseException) -> tuple[int | None, str]:
    """Extract structured HTTP status code and provider error code when present."""
    status_code: int | None = None
    for candidate in (
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
        getattr(exc, "code", None),
    ):
        if isinstance(candidate, int) and not isinstance(candidate, bool) and 100 <= candidate <= 599:
            status_code = candidate
            break

    error_code = ""
    raw_code = getattr(exc, "code", None)
    raw_err_code = getattr(exc, "error_code", None)
    if isinstance(raw_code, str) and raw_code.strip():
        error_code = raw_code.strip().lower()
    elif isinstance(raw_err_code, str) and raw_err_code.strip():
        error_code = raw_err_code.strip().lower()
    else:
        body = getattr(exc, "body", None)
        if isinstance(body, Mapping):
            err_obj = body.get("error")
            if isinstance(err_obj, Mapping):
                nested = err_obj.get("code") or err_obj.get("type")
                if isinstance(nested, str) and nested.strip():
                    error_code = nested.strip().lower()
            elif isinstance(body.get("code"), str):
                error_code = str(body["code"]).strip().lower()

    return status_code, error_code


def _classify_transient_llm_error(
    exc: BaseException,
) -> tuple[bool, ToolErrorCategory]:
    """Return (is_transient, category) for LLM invocation exceptions."""
    if isinstance(
        exc,
        (
            asyncio.CancelledError,
            KeyboardInterrupt,
            SystemExit,
            GraphBubbleUp,
            WorkspaceIsolationError,
            PersistenceError,
            ValueError,
            TypeError,
            KeyError,
        ),
    ):
        return False, "internal_error"

    exc_type_lower = type(exc).__name__.lower()
    lowered = f"{exc_type_lower} {_redact_secret_text(str(exc))}".lower()
    has_perm_billing = any(marker in lowered for marker in _PERMANENT_QUOTA_BILLING_MARKERS)

    status_code, error_code = _extract_structured_http_error(exc)
    if error_code in _STRUCTURED_PERMANENT_CODES or has_perm_billing:
        return False, "internal_error"
    if error_code in _STRUCTURED_TRANSIENT_CODES:
        return True, _STRUCTURED_TRANSIENT_CODES[error_code]

    if status_code is not None:
        if status_code == 429:
            return True, "rate_limit"
        if status_code == 408:
            return True, "timeout"
        if status_code in {500, 502, 503, 504}:
            return True, "network_or_api"
        return False, "internal_error"

    # Never retry permanent authentication, permission, bad-request, or model-not-found errors.
    if (
        "unauthorized" in lowered
        or "authentication" in lowered
        or "invalid api key" in lowered
        or "invalid_api_key" in lowered
        or "api_key_invalid" in lowered
        or "permissiondenied" in lowered
        or "permission denied" in lowered
        or "invalid_request" in lowered
        or "badrequest" in lowered
        or "bad request" in lowered
        or "model_not_found" in lowered
        or ("notfound" in lowered and "model" in lowered)
        or (
            "model" in lowered
            and (
                "does not exist" in lowered
                or "not found" in lowered
                or "is not supported" in lowered
            )
        )
    ):
        return False, "internal_error"

    status_match = _EXPLICIT_HTTP_STATUS_RE.search(lowered)
    if status_match:
        matched_code = int(status_match.group(1))
        if matched_code == 429:
            return True, "rate_limit"
        if matched_code == 408:
            return True, "timeout"
        if matched_code in {500, 502, 503, 504}:
            return True, "network_or_api"
        return False, "internal_error"

    if (
        "rate limit" in lowered
        or "ratelimit" in lowered
        or "too many requests" in lowered
        or "resourceexhausted" in lowered
        or (lowered.startswith(f"{exc_type_lower} 429 ") and ("quota" in lowered or "limit" in lowered))
    ):
        return True, "rate_limit"

    if (
        isinstance(exc, TimeoutError)
        or "timeout" in exc_type_lower
        or "timed out" in lowered
        or "request timeout" in lowered
        or "read timeout" in lowered
        or "connect timeout" in lowered
        or "readtimeout" in lowered
        or "connecttimeout" in lowered
    ):
        return True, "timeout"

    if (
        isinstance(exc, ConnectionError)
        or "connecterror" in exc_type_lower
        or "connectionerror" in exc_type_lower
        or "remotedisconnected" in exc_type_lower
        or "internal server error" in lowered
        or "internalservererror" in lowered
        or "bad gateway" in lowered
        or "service unavailable" in lowered
        or "gateway timeout" in lowered
        or "overloaded" in lowered
        or "temporarily unavailable" in lowered
        or "getaddrinfo" in lowered
        or "connection reset" in lowered
        or "connection refused" in lowered
        or "connection aborted" in lowered
        or "network is unreachable" in lowered
    ):
        return True, "network_or_api"

    return False, "internal_error"


def _invoke_model_with_retry(
    invoker: Callable[[list[BaseMessage]], Any],
    projected_messages: list[BaseMessage],
    *,
    ts: Any,
    thread_id: str | None,
    msg_idx: int,
    sleep_fn: Callable[[float], None] | None = None,
) -> tuple[Any, Any, int]:
    """Invoke the bound chat model with bounded retry/backoff on transient failures."""
    sleeper = sleep_fn if sleep_fn is not None else _llm_sleep

    for attempt in range(MAX_LLM_TRANSIENT_RETRIES + 1):
        try:
            response = invoker(projected_messages)
            return response, ts, attempt + 1
        except Exception as exc:
            is_transient, category = _classify_transient_llm_error(exc)
            if not is_transient or attempt >= MAX_LLM_TRANSIENT_RETRIES:
                raise

            delay = (
                LLM_RETRY_BACKOFF_SECONDS[attempt]
                if attempt < len(LLM_RETRY_BACKOFF_SECONDS)
                else LLM_RETRY_BACKOFF_SECONDS[-1]
            )
            retry_num = attempt + 1
            retry_summary = (
                f"Transient LLM {category} error ({type(exc).__name__}); "
                f"retrying ({retry_num}/{MAX_LLM_TRANSIENT_RETRIES}) in {delay:.1f}s."
            )
            ts = ts.append_event(
                idempotency_key=f"{ts.turn_anchor}:llm_retry:{msg_idx}:{retry_num}",
                thread_id=thread_id,
                event_type="llm_error",
                outcome="pending",
                error_category=category,
                recoverability="recoverable",
                decision="retry",
                summary=retry_summary,
                metrics={"attempt_count": retry_num},
                redact_fn=_redact_secret_text,
            )
            sleeper(delay)

    raise AssertionError("Unreachable retry loop exit")


def llm(state: AgentState, config: RunnableConfig | None = None):
    """The LLM reads the system prompt and a deterministic bounded conversation
    projection (without mutating checkpointed state['messages'])."""
    _assert_active_workspace_config(config)
    model_with_tools = model.bind_tools(TOOLS)
    fs = sync_turn_failure_state(state.get("failure_state"), state["messages"])
    ts = sync_turn_trace_state(state.get("trace_state"), state["messages"])
    cs = sync_turn_change_state(state.get("change_state"), state["messages"])
    changed_files = [
        rec.rel_path for rec in cs.changes if rec.operation != "rolled_back"
    ]
    verification_guidance = (
        format_verification_plan(plan_verification_for_changes(WORKDIR, changed_files))
        if changed_files
        else None
    )
    sys_msg = system_prompt(
        task_plan=state.get("task_plan"),
        repair_feedback=fs.pending_repair_feedback,
        turn_failures=fs.total_turn_failures,
        turn_denials=len(fs.denied_signatures),
        recovery_exhausted=fs.recovery_exhausted,
        verification_guidance=verification_guidance,
    )
    projected_messages = build_model_messages(
        sys_msg,
        state["messages"],
        redact_fn=_redact_secret_text,
    )
    projected_chars = sum(estimate_message_chars(m) for m in projected_messages)
    msg_idx = len(state["messages"])
    thread_id = get_thread_id(config)
    _publish_live_progress(
        config,
        stage="model_execution",
        status="active",
        last_event_type="llm_call",
        increment_llm_calls=1,
        task_plan=state.get("task_plan"),
    )

    t0 = time.perf_counter()
    response, ts, attempts_used = _invoke_model_with_retry(
        model_with_tools.invoke,
        projected_messages,
        ts=ts,
        thread_id=thread_id,
        msg_idx=msg_idx,
    )
    duration_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)

    valid_tc = len(getattr(response, "tool_calls", None) or [])
    invalid_tc = len(getattr(response, "invalid_tool_calls", None) or [])
    resp_id = str(getattr(response, "id", "") or "").strip()
    ts = ts.append_event(
        idempotency_key=f"{ts.turn_anchor}:llm:{msg_idx}:{resp_id}",
        thread_id=thread_id,
        event_type="llm_call",
        outcome="ok",
        duration_ms=duration_ms,
        summary=(
            f"LLM call completed ({len(projected_messages)} msgs, ~{projected_chars} chars, "
            f"valid_calls={valid_tc}, invalid_calls={invalid_tc})."
        ),
        metrics={
            "projected_messages": len(projected_messages),
            "projected_chars": projected_chars,
            "valid_tool_calls": valid_tc,
            "invalid_tool_calls": invalid_tc,
            "attempt_count": attempts_used,
        },
        redact_fn=_redact_secret_text,
    )
    next_fs = clear_pending_repair_feedback(fs)
    return {
        "messages": [response],
        "failure_state": next_fs.to_dict(),
        "trace_state": ts.to_dict(),
    }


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


def _extract_raw_args_by_id(calls: Sequence[Any]) -> dict[str, Any]:
    """Map usable tool_call IDs to their raw unvalidated args in original order."""
    raw_args_by_id: dict[str, Any] = {}
    for raw_c in calls:
        if isinstance(raw_c, Mapping):
            raw_cid = str(raw_c.get("id") or "").strip()
            if raw_cid and raw_cid not in raw_args_by_id:
                raw_args_by_id[raw_cid] = raw_c.get("args")
    return raw_args_by_id


def _build_guard_calls(
    last_msg: AIMessage,
    validations: Sequence[ToolCallValidationResult],
    valid_calls: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build normalized call dicts (including usable-ID schema-invalid calls) for loop guards."""
    valid_by_id = {str(c["id"]): dict(c) for c in valid_calls}
    raw_args_by_id = _extract_raw_args_by_id(last_msg.tool_calls or [])
    guard_calls: list[dict[str, Any]] = []
    for v in validations:
        if v.call_id is None:
            continue
        if v.is_valid and v.call_id in valid_by_id:
            guard_calls.append(valid_by_id[v.call_id])
        else:
            guard_calls.append(
                {
                    "id": v.call_id,
                    "name": v.tool_name or "<invalid_tool_name>",
                    "args": raw_args_by_id.get(v.call_id),
                }
            )
    return guard_calls


def _normalize_executed_tool_message(
    msg: ToolMessage,
    *,
    tool_name: str,
) -> tuple[ToolMessage, ClassifiedToolError | None]:
    """Normalize ToolMessage error status, redact leaked secrets, and return structured classification."""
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
                tavily_err,
            )

    classified = classify_tool_output(
        raw_content,
        tool_name=tool_name,
        status=raw_status,
        redact_fn=_redact_secret_text,
    )
    if classified is None:
        return msg, None

    updates: dict[str, Any] = {}
    if raw_status != "error":
        updates["status"] = "error"
    if isinstance(raw_content, str):
        safe_text = _redact_secret_text(raw_content)
        if safe_text != raw_content:
            updates["content"] = safe_text
    updated_msg = msg.model_copy(update=updates) if updates else msg
    return updated_msg, classified


def tools(state: AgentState, config: RunnableConfig):
    """Run approved and safe tool calls sequentially where needed, preserving order and state."""
    _assert_active_workspace_config(config)
    last_msg = state["messages"][-1]
    fs = sync_turn_failure_state(state.get("failure_state"), state["messages"])
    ts = sync_turn_trace_state(state.get("trace_state"), state["messages"])
    cs = sync_turn_change_state(state.get("change_state"), state["messages"])
    thread_id = get_thread_id(config)
    if not isinstance(last_msg, AIMessage):
        return {
            "messages": [],
            "denied_call_ids": [],
            "pending_approvals": {},
            "expected_file_states": {},
            "failure_state": fs.to_dict(),
            "trace_state": ts.to_dict(),
            "change_state": cs.to_dict(),
        }

    all_usable, validations, valid_calls = _validate_batch_calls(last_msg.tool_calls)
    invalid_provider_calls = list(getattr(last_msg, "invalid_tool_calls", None) or [])
    if not all_usable:
        return {
            "messages": [],
            "denied_call_ids": [],
            "pending_approvals": {},
            "expected_file_states": {},
            "failure_state": fs.to_dict(),
            "trace_state": ts.to_dict(),
            "change_state": cs.to_dict(),
        }

    ai_idx = len(state["messages"]) - 1
    denied_ids = set(state.get("denied_call_ids") or [])
    expected_map = dict(state.get("expected_file_states") or {})
    non_denied_calls = [c for c in valid_calls if str(c["id"]) not in denied_ids]
    if non_denied_calls:
        tool_names = [str(c.get("name", "")) for c in non_denied_calls]
        if any(name in _VERIFICATION_TOOL_NAMES for name in tool_names):
            batch_stage: OperationStage = "verification"
        elif any(name in _PLANNING_TOOL_NAMES for name in tool_names):
            batch_stage = "planning"
        else:
            batch_stage = "tool_execution"
        ver_inc = sum(1 for name in tool_names if name in _VERIFICATION_TOOL_NAMES)
        _publish_live_progress(
            config,
            stage=batch_stage,
            status="active",
            last_event_type="tool_executed",
            last_tool_name=tool_names[-1],
            increment_tool_calls=len(non_denied_calls),
            increment_verification_checks=ver_inc,
            task_plan=state.get("task_plan"),
        )

    executed_by_id: dict[str, ToolMessage] = {}
    newly_notified_sigs: list[str] = []
    valid_by_id = {str(c["id"]): c for c in valid_calls}
    raw_args_by_id = _extract_raw_args_by_id(last_msg.tool_calls)

    state_updates: dict[str, Any] = {}
    working_state: dict[str, Any] = dict(state)
    aborted_by_uncertain_failure: str | None = None

    pre_unblocked_fs_calls = [
        c
        for c in valid_calls
        if str(c["id"]) not in denied_ids
        and c["name"] in FILESYSTEM_MUTATION_TOOLS
        and not check_call_blocked(
            fs,
            str(c["name"]),
            c.get("args"),
            task_plan=working_state.get("task_plan"),
        )[0]
    ]
    conflict_keys = detect_same_file_conflicts(WORKDIR, pre_unblocked_fs_calls)
    conflicted_ids: set[str] = {
        str(fcall["id"])
        for fcall in pre_unblocked_fs_calls
        if normalize_conflict_path(WORKDIR, str((fcall.get("args") or {}).get("file_path", "")))
        in conflict_keys
    }

    prior_outcomes: list[BatchStepOutcome] = []
    for v in validations:
        cid = v.call_id
        if cid is None:
            continue
        if cid in denied_ids:
            dcall = valid_by_id.get(cid)
            dname = str(dcall["name"]) if dcall is not None else (v.tool_name or "")
            dargs = dcall.get("args") if dcall is not None else raw_args_by_id.get(cid)
            ts = ts.append_event(
                idempotency_key=f"{ts.turn_anchor}:tool:{ai_idx}:{cid}:denied",
                thread_id=thread_id,
                event_type="tool_blocked",
                outcome="denied",
                tool_name=dname or None,
                tool_call_id=cid,
                error_category="permission_denied",
                recoverability="non_recoverable",
                decision="no",
                action_digest=safe_action_digest_prefix(dname or "<unknown>", dargs),
                summary=f"Skipped '{dname or 'tool'}' because user denied approval.",
                redact_fn=_redact_secret_text,
            )
            prior_outcomes.append(
                BatchStepOutcome(
                    tool_name=dname,
                    target_path=extract_target_path(WORKDIR, dname, dargs),
                    succeeded=False,
                    denied=True,
                )
            )
            continue

        if not v.is_valid:
            sig_name = v.tool_name or "<invalid_tool_name>"
            raw_args = raw_args_by_id.get(cid)
            raw_digest = safe_action_digest_prefix(sig_name, raw_args)
            is_blocked, bcat, bmsg, notice_sig = check_call_blocked(
                fs,
                sig_name,
                raw_args,
                task_plan=working_state.get("task_plan"),
            )
            if is_blocked:
                executed_by_id[cid] = ToolMessage(
                    content=bmsg,
                    name=v.tool_name or None,
                    tool_call_id=cid,
                    status="error",
                )
                if notice_sig:
                    newly_notified_sigs.append(notice_sig)
                ts = ts.append_event(
                    idempotency_key=f"{ts.turn_anchor}:tool:{ai_idx}:{cid}:blocked",
                    thread_id=thread_id,
                    event_type="tool_blocked",
                    outcome="blocked",
                    tool_name=sig_name,
                    tool_call_id=cid,
                    error_category=bcat,
                    recoverability="non_recoverable",
                    action_digest=raw_digest,
                    summary=f"Blocked repeated schema-invalid '{sig_name}' call ({bcat or 'blocked'}).",
                    redact_fn=_redact_secret_text,
                )
                prior_outcomes.append(
                    BatchStepOutcome(
                        tool_name=sig_name,
                        target_path="",
                        succeeded=False,
                        category=bcat,
                    )
                )
                continue

            err_msg = (
                v.error.message
                if v.error is not None
                else "Error [invalid_arguments]: Invalid tool call."
            )
            executed_by_id[cid] = ToolMessage(
                content=err_msg,
                name=v.tool_name or None,
                tool_call_id=cid,
                status="error",
            )
            err_obj = v.error or classify_tool_output(
                err_msg,
                tool_name=sig_name,
                status="error",
                redact_fn=_redact_secret_text,
            )
            fs = record_execution_outcome(fs, sig_name, raw_args, err_obj)
            err_cat = err_obj.category if err_obj is not None else "invalid_arguments"
            err_rec = err_obj.recoverability if err_obj is not None else "recoverable"
            ts = ts.append_event(
                idempotency_key=f"{ts.turn_anchor}:tool:{ai_idx}:{cid}:invalid",
                thread_id=thread_id,
                event_type="tool_validated_invalid",
                outcome="error",
                tool_name=sig_name,
                tool_call_id=cid,
                error_category=err_cat,
                recoverability=err_rec,
                action_digest=raw_digest,
                summary=f"Rejected schema-invalid call for '{sig_name}' ({err_cat}).",
                redact_fn=_redact_secret_text,
            )
            prior_outcomes.append(
                BatchStepOutcome(
                    tool_name=sig_name,
                    target_path="",
                    succeeded=False,
                    category=err_cat,
                )
            )
            continue

        call = valid_by_id.get(cid)
        if call is None:
            continue
        name = str(call["name"])
        call_args = call.get("args")
        target_path = extract_target_path(WORKDIR, name, call_args)
        action_digest = safe_action_digest_prefix(name, call_args)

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
            ts = ts.append_event(
                idempotency_key=f"{ts.turn_anchor}:tool:{ai_idx}:{cid}:batch_aborted",
                thread_id=thread_id,
                event_type="batch_aborted",
                outcome="skipped",
                tool_name=name,
                tool_call_id=cid,
                decision="abort",
                action_digest=action_digest,
                summary=f"Aborted '{name}' after uncertain failure in '{aborted_by_uncertain_failure}'.",
                redact_fn=_redact_secret_text,
            )
            prior_outcomes.append(
                BatchStepOutcome(
                    tool_name=name,
                    target_path=target_path,
                    succeeded=False,
                    category=None,
                )
            )
            continue

        is_blocked, bcat, bmsg, notice_sig = check_call_blocked(
            fs,
            name,
            call_args,
            task_plan=working_state.get("task_plan"),
        )
        if is_blocked:
            executed_by_id[cid] = ToolMessage(
                content=bmsg,
                name=name,
                tool_call_id=cid,
                status="error",
            )
            if notice_sig:
                newly_notified_sigs.append(notice_sig)
            ts = ts.append_event(
                idempotency_key=f"{ts.turn_anchor}:tool:{ai_idx}:{cid}:blocked",
                thread_id=thread_id,
                event_type="tool_blocked",
                outcome=("denied" if bcat == "permission_denied" else "blocked"),
                tool_name=name,
                tool_call_id=cid,
                error_category=bcat,
                recoverability="non_recoverable",
                action_digest=action_digest,
                summary=f"Blocked repeated '{name}' call ({bcat or 'blocked'}).",
                redact_fn=_redact_secret_text,
            )
            prior_outcomes.append(
                BatchStepOutcome(
                    tool_name=name,
                    target_path=target_path,
                    succeeded=False,
                    category=bcat,
                )
            )
            continue

        if cid in conflicted_ids:
            raw_fp = str((call_args or {}).get("file_path", "")) if isinstance(call_args, Mapping) else ""
            conflict_msg = (
                f"Error: conflicting mutations target '{raw_fp}' in the same batch; "
                "no conflicting change was executed. Re-inspect the file and submit one operation per turn."
            )
            executed_by_id[cid] = ToolMessage(
                content=conflict_msg,
                name=name,
                tool_call_id=cid,
                status="error",
            )
            conflict_err = classify_tool_output(
                conflict_msg,
                tool_name=name,
                status="error",
                redact_fn=_redact_secret_text,
            )
            fs = record_execution_outcome(fs, name, call_args, conflict_err)
            c_cat = conflict_err.category if conflict_err is not None else "batch_conflict"
            ts = ts.append_event(
                idempotency_key=f"{ts.turn_anchor}:tool:{ai_idx}:{cid}:conflict",
                thread_id=thread_id,
                event_type="tool_conflict",
                outcome="error",
                tool_name=name,
                tool_call_id=cid,
                error_category=c_cat,
                recoverability="non_recoverable",
                action_digest=action_digest,
                summary=f"Rejected conflicting '{name}' mutation in same batch.",
                redact_fn=_redact_secret_text,
            )
            prior_outcomes.append(
                BatchStepOutcome(
                    tool_name=name,
                    target_path=target_path,
                    succeeded=False,
                    category=c_cat,
                )
            )
            continue

        dep_skip, dep_msg = evaluate_batch_dependency(prior_outcomes, call, workdir=WORKDIR)
        if dep_skip:
            executed_by_id[cid] = ToolMessage(
                content=dep_msg,
                name=name,
                tool_call_id=cid,
                status="error",
            )
            ts = ts.append_event(
                idempotency_key=f"{ts.turn_anchor}:tool:{ai_idx}:{cid}:dep_skip",
                thread_id=thread_id,
                event_type="dependency_skipped",
                outcome="skipped",
                tool_name=name,
                tool_call_id=cid,
                error_category="dependency_failed",
                recoverability="non_recoverable",
                decision="skip",
                action_digest=action_digest,
                summary=f"Skipped '{name}' due to earlier batch prerequisite failure.",
                redact_fn=_redact_secret_text,
            )
            prior_outcomes.append(
                BatchStepOutcome(
                    tool_name=name,
                    target_path=target_path,
                    succeeded=False,
                    category="dependency_failed",
                )
            )
            continue

        single_ai = AIMessage(content=last_msg.content, tool_calls=[call])
        step_messages: dict[str, ToolMessage] = {}
        step_updates: dict[str, Any] = {}
        pre_snapshot: FileSnapshot | None = None
        pre_content: str | None = None
        raw_fp = ""
        t_tool_start = time.perf_counter()
        try:
            if name in FILESYSTEM_MUTATION_TOOLS:
                raw_fp = str((call_args or {}).get("file_path", "")) if isinstance(call_args, Mapping) else ""
                if cid in expected_map:
                    try:
                        snapshot = FileSnapshot.from_dict(expected_map[cid])
                    except (StaleFileError, TypeError, ValueError) as snap_exc:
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
                        fs = record_execution_outcome(fs, name, call_args, classified_snap)
                        ts = ts.append_event(
                            idempotency_key=f"{ts.turn_anchor}:tool:{ai_idx}:{cid}:exec",
                            thread_id=thread_id,
                            event_type="tool_executed",
                            outcome="error",
                            tool_name=name,
                            tool_call_id=cid,
                            duration_ms=0.0,
                            error_category=classified_snap.category,
                            recoverability=classified_snap.recoverability,
                            action_digest=action_digest,
                            summary=f"Tool '{name}' snapshot check failed ({classified_snap.category}).",
                            redact_fn=_redact_secret_text,
                        )
                        prior_outcomes.append(
                            BatchStepOutcome(
                                tool_name=name,
                                target_path=target_path,
                                succeeded=False,
                                category=classified_snap.category,
                            )
                        )
                        continue
                    if snapshot.status == "existing":
                        cur_snap, cur_text = capture_file_snapshot_and_text(
                            WORKDIR, raw_fp, read_text=True, normalize_newlines=False
                        )
                        if cur_snap.status == "existing" and cur_snap.sha256 == snapshot.sha256:
                            pre_content = cur_text
                else:
                    snapshot, pre_content = capture_file_snapshot_and_text(
                        WORKDIR, raw_fp, read_text=True, normalize_newlines=False
                    )
                pre_snapshot = snapshot
                with bind_expected_file_snapshot(snapshot):
                    exec_result = TOOL_NODE.invoke({**working_state, "messages": [single_ai]}, config)
            else:
                exec_result = TOOL_NODE.invoke({**working_state, "messages": [single_ai]}, config)
            _collect_tool_node_outputs(exec_result, step_messages, step_updates)
        except GraphBubbleUp:
            raise
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001 - tool boundary: classify and return error instead of crashing turn.
            duration_ms = max(0.0, (time.perf_counter() - t_tool_start) * 1000.0)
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
            fs = record_execution_outcome(fs, name, call_args, classified_exc)
            ts = ts.append_event(
                idempotency_key=f"{ts.turn_anchor}:tool:{ai_idx}:{cid}:exec",
                thread_id=thread_id,
                event_type="tool_executed",
                outcome="error",
                tool_name=name,
                tool_call_id=cid,
                duration_ms=duration_ms,
                error_category=classified_exc.category,
                recoverability=classified_exc.recoverability,
                action_digest=action_digest,
                summary=f"Tool '{name}' raised {classified_exc.category} ({type(exc).__name__}).",
                metrics={"uncertain_mutation": classified_exc.uncertain_mutation},
                redact_fn=_redact_secret_text,
            )
            prior_outcomes.append(
                BatchStepOutcome(
                    tool_name=name,
                    target_path=target_path,
                    succeeded=False,
                    category=classified_exc.category,
                )
            )
            if classified_exc.uncertain_mutation:
                aborted_by_uncertain_failure = name
            continue

        duration_ms = max(0.0, (time.perf_counter() - t_tool_start) * 1000.0)
        raw_msg = step_messages.get(cid)
        if raw_msg is None:
            no_msg_text = f"Error [internal_error]: Tool '{name}' produced no result message."
            executed_by_id[cid] = ToolMessage(
                content=no_msg_text,
                name=name,
                tool_call_id=cid,
                status="error",
            )
            no_msg_err = classify_tool_output(
                no_msg_text,
                tool_name=name,
                status="error",
                redact_fn=_redact_secret_text,
            )
            fs = record_execution_outcome(fs, name, call_args, no_msg_err)
            n_cat = no_msg_err.category if no_msg_err is not None else "internal_error"
            n_rec = no_msg_err.recoverability if no_msg_err is not None else "non_recoverable"
            ts = ts.append_event(
                idempotency_key=f"{ts.turn_anchor}:tool:{ai_idx}:{cid}:exec",
                thread_id=thread_id,
                event_type="tool_executed",
                outcome="error",
                tool_name=name,
                tool_call_id=cid,
                duration_ms=duration_ms,
                error_category=n_cat,
                recoverability=n_rec,
                action_digest=action_digest,
                summary=f"Tool '{name}' produced no result message ({n_cat}).",
                redact_fn=_redact_secret_text,
            )
            prior_outcomes.append(
                BatchStepOutcome(
                    tool_name=name,
                    target_path=target_path,
                    succeeded=False,
                    category=n_cat,
                )
            )
        else:
            norm_msg, classified_err = _normalize_executed_tool_message(raw_msg, tool_name=name)
            executed_by_id[cid] = norm_msg
            fs = record_execution_outcome(fs, name, call_args, classified_err)
            if classified_err is None:
                if name in FILESYSTEM_MUTATION_TOOLS and pre_snapshot is not None:
                    after_snapshot, _ = capture_file_snapshot_and_text(WORKDIR, raw_fp, read_text=False)
                    cs = record_file_change(
                        cs,
                        rel_path=after_snapshot.rel_path or pre_snapshot.rel_path or raw_fp,
                        tool_name=name,
                        before_snapshot=pre_snapshot,
                        after_snapshot=after_snapshot,
                        before_content=pre_content,
                        redact_fn=_redact_secret_text,
                    )
                elif name in UNTRACKED_SIDE_EFFECT_TOOLS:
                    cs = record_untracked_execution(cs, name)
                ts = ts.append_event(
                    idempotency_key=f"{ts.turn_anchor}:tool:{ai_idx}:{cid}:exec",
                    thread_id=thread_id,
                    event_type="tool_executed",
                    outcome="ok",
                    tool_name=name,
                    tool_call_id=cid,
                    duration_ms=duration_ms,
                    action_digest=action_digest,
                    summary=f"Executed '{name}' successfully.",
                    redact_fn=_redact_secret_text,
                )
            else:
                ts = ts.append_event(
                    idempotency_key=f"{ts.turn_anchor}:tool:{ai_idx}:{cid}:exec",
                    thread_id=thread_id,
                    event_type="tool_executed",
                    outcome="error",
                    tool_name=name,
                    tool_call_id=cid,
                    duration_ms=duration_ms,
                    error_category=classified_err.category,
                    recoverability=classified_err.recoverability,
                    action_digest=action_digest,
                    summary=f"Tool '{name}' failed ({classified_err.category}).",
                    metrics={"uncertain_mutation": classified_err.uncertain_mutation},
                    redact_fn=_redact_secret_text,
                )
            prior_outcomes.append(
                BatchStepOutcome(
                    tool_name=name,
                    target_path=target_path,
                    succeeded=(classified_err is None),
                    category=classified_err.category if classified_err is not None else None,
                )
            )
            if classified_err is not None and classified_err.uncertain_mutation:
                aborted_by_uncertain_failure = name

        for extra_id, extra_msg in step_messages.items():
            if extra_id != cid:
                executed_by_id[extra_id] = extra_msg

        if step_updates:
            state_updates.update(step_updates)
            working_state.update(step_updates)

    if newly_notified_sigs:
        fs = mark_blocked_notified(fs, newly_notified_sigs)

    if invalid_provider_calls:
        fs = record_invalid_tool_calls(
            fs,
            invalid_provider_calls,
            redact_fn=_redact_secret_text,
            has_valid_calls=True,
        )
        ts = ts.append_event(
            idempotency_key=f"{ts.turn_anchor}:repair:{ai_idx}:mixed",
            thread_id=thread_id,
            event_type="invalid_calls_repaired",
            outcome="pending",
            decision="repair",
            summary=f"Queued repair feedback for {len(invalid_provider_calls)} invalid call(s) alongside valid calls.",
            metrics={
                "repair_attempts": fs.invalid_tool_call_attempts,
                "invalid_tool_calls": len(invalid_provider_calls),
            },
            redact_fn=_redact_secret_text,
        )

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
        "failure_state": fs.to_dict(),
        "trace_state": ts.to_dict(),
        "change_state": cs.to_dict(),
        **state_updates,
    }


def route(state: AgentState, config: RunnableConfig):
    """Route model output safely with bounded self-correction and loop guards."""
    _assert_active_workspace_config(config)
    last_msg = state["messages"][-1]
    if not isinstance(last_msg, AIMessage):
        return END
    calls = last_msg.tool_calls or []
    invalid_calls = list(getattr(last_msg, "invalid_tool_calls", None) or [])
    fs = sync_turn_failure_state(state.get("failure_state"), state["messages"])

    if not calls:
        if invalid_calls:
            if fs.invalid_tool_call_attempts >= MAX_INVALID_TOOL_CALL_REPAIRS:
                return "tool_call_error"
            return "repair_invalid_calls"
        return END

    all_usable, validations, valid_calls = _validate_batch_calls(calls)
    if not all_usable:
        return "tool_call_error"

    active_plan = state.get("task_plan")
    guard_calls = _build_guard_calls(last_msg, validations, valid_calls)
    should_stop, _stop_msg = should_stop_on_blocked_repeat(
        fs,
        guard_calls,
        task_plan=active_plan,
    )
    if should_stop:
        return "tool_call_error"

    thread_id = get_thread_id(config)
    if any(
        not check_call_blocked(
            fs,
            str(c["name"]),
            c.get("args"),
            task_plan=active_plan,
        )[0]
        and needs_asking(c, thread_id=thread_id)
        for c in valid_calls
    ):
        return "prepare_review"
    return "tools"


def repair_invalid_calls(state: AgentState, config: RunnableConfig | None = None):
    """Record sanitized repair feedback for invalid_tool_calls without emitting fake messages."""
    _assert_active_workspace_config(config)
    last_msg = state["messages"][-1]
    fs = sync_turn_failure_state(state.get("failure_state"), state["messages"])
    ts = sync_turn_trace_state(state.get("trace_state"), state["messages"])
    invalid_calls = (
        list(getattr(last_msg, "invalid_tool_calls", None) or [])
        if isinstance(last_msg, AIMessage)
        else []
    )
    updated_fs = record_invalid_tool_calls(
        fs,
        invalid_calls,
        redact_fn=_redact_secret_text,
        has_valid_calls=False,
    )
    ai_idx = len(state["messages"]) - 1
    ts = ts.append_event(
        idempotency_key=f"{ts.turn_anchor}:repair:{ai_idx}:{updated_fs.invalid_tool_call_attempts}",
        thread_id=get_thread_id(config),
        event_type="invalid_calls_repaired",
        outcome="pending",
        error_category="invalid_arguments",
        recoverability="recoverable",
        decision="repair",
        summary=(
            f"Scheduled repair attempt {updated_fs.invalid_tool_call_attempts}/"
            f"{MAX_INVALID_TOOL_CALL_REPAIRS} for {len(invalid_calls)} invalid call(s)."
        ),
        metrics={
            "repair_attempts": updated_fs.invalid_tool_call_attempts,
            "invalid_tool_calls": len(invalid_calls),
        },
        redact_fn=_redact_secret_text,
    )
    return {
        "failure_state": updated_fs.to_dict(),
        "trace_state": ts.to_dict(),
        "denied_call_ids": [],
        "pending_approvals": {},
        "expected_file_states": {},
    }


def tool_call_error(state: AgentState, config: RunnableConfig | None = None):
    """Fail safely at graph level when calls lack valid IDs or exhaust bounded self-correction."""
    _assert_active_workspace_config(config)
    last_msg = state["messages"][-1]
    fs = sync_turn_failure_state(state.get("failure_state"), state["messages"])
    ts = sync_turn_trace_state(state.get("trace_state"), state["messages"])
    err_content = (
        "Error [invalid_arguments]: The model produced a malformed tool call "
        "without a valid unique call ID, so no tools were executed."
    )
    stop_category = "invalid_arguments"
    if isinstance(last_msg, AIMessage):
        calls = last_msg.tool_calls or []
        invalid_calls = list(getattr(last_msg, "invalid_tool_calls", None) or [])
        if not calls and invalid_calls and fs.invalid_tool_call_attempts >= MAX_INVALID_TOOL_CALL_REPAIRS:
            err_content = (
                "Error [retry_exhausted]: The model produced repeated malformed tool calls "
                "beyond the repair limit, so execution stopped cleanly. Please rephrase or simplify your request."
            )
            stop_category = "retry_exhausted"
        elif calls:
            all_usable, validations, valid_calls = _validate_batch_calls(calls)
            if all_usable:
                guard_calls = _build_guard_calls(last_msg, validations, valid_calls)
                stop, stop_msg = should_stop_on_blocked_repeat(
                    fs,
                    guard_calls,
                    task_plan=state.get("task_plan"),
                )
                if stop and stop_msg:
                    err_content = stop_msg
                    stop_category = "retry_exhausted"

    ai_idx = len(state["messages"]) - 1
    ts = ts.append_event(
        idempotency_key=f"{ts.turn_anchor}:stop:{ai_idx}",
        thread_id=get_thread_id(config),
        event_type="recovery_stopped",
        outcome="stopped",
        error_category=stop_category,  # type: ignore[arg-type]
        recoverability="non_recoverable",
        decision="halt",
        summary=f"Stopped graph execution cleanly ({stop_category}).",
        redact_fn=_redact_secret_text,
    )
    return {
        "messages": [AIMessage(content=err_content)],
        "denied_call_ids": [],
        "pending_approvals": {},
        "expected_file_states": {},
        "failure_state": fs.to_dict(),
        "trace_state": ts.to_dict(),
    }


def prepare_review(state: AgentState, config: RunnableConfig):
    """Capture pre-approval snapshots and diff previews once before entering human_review."""
    _assert_active_workspace_config(config)
    last_msg = state["messages"][-1]
    calls = last_msg.tool_calls if isinstance(last_msg, AIMessage) else []
    fs = sync_turn_failure_state(state.get("failure_state"), state["messages"])
    ts = sync_turn_trace_state(state.get("trace_state"), state["messages"])
    all_usable, _validations, valid_calls = _validate_batch_calls(calls)
    if not all_usable or not valid_calls:
        return {
            "pending_approvals": {},
            "denied_call_ids": [],
            "expected_file_states": {},
            "trace_state": ts.to_dict(),
        }
    active_plan = state.get("task_plan")
    thread_id = get_thread_id(config)
    pending_calls = [
        c
        for c in valid_calls
        if not check_call_blocked(
            fs,
            str(c["name"]),
            c.get("args"),
            task_plan=active_plan,
        )[0]
        and needs_asking(c, thread_id=thread_id)
    ]
    if not pending_calls:
        return {
            "pending_approvals": {},
            "denied_call_ids": [],
            "expected_file_states": {},
            "trace_state": ts.to_dict(),
        }

    unblocked_valid_calls = [
        c
        for c in valid_calls
        if not check_call_blocked(
            fs,
            str(c["name"]),
            c.get("args"),
            task_plan=active_plan,
        )[0]
    ]
    conflict_keys = detect_same_file_conflicts(WORKDIR, unblocked_valid_calls)
    pending_approvals: dict[str, dict[str, Any]] = {}
    ai_idx = len(state["messages"]) - 1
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
        ts = ts.append_event(
            idempotency_key=f"{ts.turn_anchor}:approval_req:{ai_idx}:{cid}",
            thread_id=thread_id,
            event_type="approval_requested",
            outcome="pending",
            tool_name=name,
            tool_call_id=cid,
            action_digest=safe_action_digest_prefix(name, call.get("args")),
            summary=f"Approval requested for tool '{name}'.",
            redact_fn=_redact_secret_text,
        )

    return {
        "pending_approvals": pending_approvals,
        "denied_call_ids": [],
        "expected_file_states": {},
        "trace_state": ts.to_dict(),
    }


def human_review(state: AgentState, config: RunnableConfig):
    """Pause using checkpointed prepare_review metadata and collect independent decisions."""
    _assert_active_workspace_config(config)
    last_msg = state["messages"][-1]
    calls = last_msg.tool_calls if isinstance(last_msg, AIMessage) else []
    fs = sync_turn_failure_state(state.get("failure_state"), state["messages"])
    ts = sync_turn_trace_state(state.get("trace_state"), state["messages"])
    all_usable, _validations, valid_calls = _validate_batch_calls(calls)
    if not all_usable:
        return {"denied_call_ids": [], "pending_approvals": {}, "expected_file_states": {}}
    thread_id = get_thread_id(config)
    pending_calls = [
        c
        for c in valid_calls
        if not check_call_blocked(
            fs,
            str(c["name"]),
            c.get("args"),
            task_plan=state.get("task_plan"),
        )[0]
        and needs_asking(c, thread_id=thread_id)
    ]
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

    _publish_live_progress(
        config,
        stage="awaiting_approval",
        status="waiting",
        last_event_type="approval_requested",
        pending_approval_count=len(interrupt_payload),
        task_plan=state.get("task_plan"),
    )
    resume_value = interrupt(interrupt_payload)
    decisions = parse_resume_decisions(resume_value, pending_calls)

    denied_ids: list[str] = []
    expected_states: dict[str, dict[str, Any]] = {}
    updated_fs = fs
    ai_idx = len(state["messages"]) - 1
    for call in pending_calls:
        cid = str(call["id"])
        cname = str(call["name"])
        decision = decisions[cid]
        if decision == "always" and thread_id is not None:
            PERMISSION_STORE.allow(
                thread_id,
                permission_key(call),
                workspace_id=WORKSPACE_ID or None,
            )
        if decision == "no":
            denied_ids.append(cid)
            updated_fs = record_denial(updated_fs, cname, call.get("args"))
        elif cname in FILESYSTEM_MUTATION_TOOLS:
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
        ts = ts.append_event(
            idempotency_key=f"{ts.turn_anchor}:approval_dec:{ai_idx}:{cid}:{decision}",
            thread_id=thread_id,
            event_type="approval_decision",
            outcome=("denied" if decision == "no" else "ok"),
            tool_name=cname,
            tool_call_id=cid,
            decision=decision,
            action_digest=safe_action_digest_prefix(cname, call.get("args")),
            summary=f"Approval decision '{decision}' recorded for '{cname}'.",
            redact_fn=_redact_secret_text,
        )

    invalid_provider_calls = (
        list(getattr(last_msg, "invalid_tool_calls", None) or [])
        if isinstance(last_msg, AIMessage)
        else []
    )

    if len(denied_ids) == len(calls):
        if invalid_provider_calls:
            updated_fs = record_invalid_tool_calls(
                updated_fs,
                invalid_provider_calls,
                redact_fn=_redact_secret_text,
                has_valid_calls=True,
            )
            ts = ts.append_event(
                idempotency_key=f"{ts.turn_anchor}:repair:{ai_idx}:mixed_denied",
                thread_id=thread_id,
                event_type="invalid_calls_repaired",
                outcome="pending",
                decision="repair",
                summary=f"Queued repair feedback for {len(invalid_provider_calls)} invalid call(s) on denied turn.",
                metrics={
                    "repair_attempts": updated_fs.invalid_tool_call_attempts,
                    "invalid_tool_calls": len(invalid_provider_calls),
                },
                redact_fn=_redact_secret_text,
            )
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
            "stop_after_denial": True,
            "pending_approvals": {},
            "expected_file_states": {},
            "failure_state": updated_fs.to_dict(),
            "trace_state": ts.to_dict(),
        }

    return {
        "denied_call_ids": denied_ids,
        "stop_after_denial": bool(denied_ids),
        "pending_approvals": {},
        "expected_file_states": expected_states,
        "failure_state": updated_fs.to_dict(),
        "trace_state": ts.to_dict(),
    }


def after_review(state: AgentState):
    """Stop the current turn after any explicit approval denial."""
    if state["messages"][-1].type == "tool":
        if state.get("stop_after_denial"):
            return "approval_denied"
        return "llm"
    return "tools"


def after_tools(state: AgentState):
    """Stop before another LLM call after an approval denial."""
    if state.get("stop_after_denial"):
        return "approval_denied"
    return "llm"


def approval_denied(state: AgentState):
    """End the current autonomous sequence after an approval denial."""
    return {
        "messages": [
            AIMessage(
                content=(
                    "I did not proceed with the action you declined. "
                    "What would you like me to do next?"
                )
            )
        ],
        "stop_after_denial": False,
    }


checkpointer = InMemorySaver()

builder = StateGraph(AgentState)
builder.add_node("llm", llm)
builder.add_node("repair_invalid_calls", repair_invalid_calls)
builder.add_node("tool_call_error", tool_call_error)
builder.add_node("prepare_review", prepare_review)
builder.add_node("human_review", human_review)
builder.add_node("tools", tools)
builder.add_node("approval_denied", approval_denied)
builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", route,
    ["prepare_review", "tools", "repair_invalid_calls", "tool_call_error", END])
builder.add_edge("repair_invalid_calls", "llm")
builder.add_edge("tool_call_error", END)
builder.add_edge("prepare_review", "human_review")
builder.add_conditional_edges(
    "human_review",
    after_review,
    ["tools", "llm", "approval_denied"],
)
builder.add_conditional_edges(
    "tools",
    after_tools,
    ["llm", "approval_denied"],
)
builder.add_edge("approval_denied", END)
claude_code: Any = None


class WorkspaceScopedSaver(InMemorySaver):
    """InMemorySaver wrapper that partitions checkpoints and deletes by workspace_id."""

    def __init__(self, workspace_id: str) -> None:
        super().__init__()
        self.workspace_id = workspace_id

    @property
    def _prefix(self) -> str:
        return f"{self.workspace_id}:"

    def _scope_tid(self, thread_id: str) -> str:
        return thread_id if thread_id.startswith(self._prefix) else f"{self._prefix}{thread_id}"

    def _unscope_tid(self, thread_id: str) -> str:
        return thread_id.removeprefix(self._prefix)

    def _validate_workspace_config(self, config: RunnableConfig | None) -> None:
        if WORKSPACE_ID and self.workspace_id != WORKSPACE_ID:
            raise WorkspaceIsolationError(
                f"Stale checkpointer bound to workspace '{self.workspace_id}' "
                f"cannot be used while active workspace is '{WORKSPACE_ID}'."
            )
        cfg_ws = get_workspace_id(config)
        if cfg_ws is not None and cfg_ws != self.workspace_id:
            raise WorkspaceIsolationError(
                f"Checkpoint config targets workspace '{cfg_ws}', "
                f"not bound workspace '{self.workspace_id}'."
            )

    def _scope_config(self, config: RunnableConfig) -> RunnableConfig:
        cfg_map = dict(config.get("configurable") or {})
        raw_tid = cfg_map.get("thread_id")
        if raw_tid is not None:
            cfg_map["thread_id"] = self._scope_tid(str(raw_tid))
        cfg_map["workspace_id"] = self.workspace_id
        return cast(RunnableConfig, {**config, "configurable": cfg_map})

    def _unscope_config(self, config: RunnableConfig | None) -> RunnableConfig | None:
        if config is None:
            return None
        cfg_map = dict(config.get("configurable") or {})
        raw_tid = cfg_map.get("thread_id")
        if isinstance(raw_tid, str):
            cfg_map["thread_id"] = self._unscope_tid(raw_tid)
        cfg_map["workspace_id"] = self.workspace_id
        return cast(RunnableConfig, {**config, "configurable": cfg_map})

    def _unscope_tuple(self, tup: CheckpointTuple) -> CheckpointTuple:
        return CheckpointTuple(
            config=self._unscope_config(tup.config) or tup.config,
            checkpoint=tup.checkpoint,
            metadata=tup.metadata,
            parent_config=self._unscope_config(tup.parent_config),
            pending_writes=tup.pending_writes,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        self._validate_workspace_config(config)
        tup = super().get_tuple(self._scope_config(config))
        return self._unscope_tuple(tup) if tup is not None else None

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        self._validate_workspace_config(config)
        res = super().put(self._scope_config(config), checkpoint, metadata, new_versions)
        return self._unscope_config(res) or res

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self._validate_workspace_config(config)
        super().put_writes(self._scope_config(config), writes, task_id, task_path)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        self._validate_workspace_config(config)
        self._validate_workspace_config(before)
        scoped_cfg = self._scope_config(config) if config is not None else None
        scoped_before = self._scope_config(before) if before is not None else None
        for tup in super().list(scoped_cfg, filter=filter, before=scoped_before, limit=limit):
            raw_tid = (tup.config.get("configurable") or {}).get("thread_id")
            if config is None and isinstance(raw_tid, str) and not raw_tid.startswith(self._prefix):
                continue
            yield self._unscope_tuple(tup)

    def delete_thread(self, thread_id: str) -> None:
        if WORKSPACE_ID and self.workspace_id != WORKSPACE_ID:
            raise WorkspaceIsolationError(
                f"Cannot delete thread on stale checkpointer '{self.workspace_id}' "
                f"while active workspace is '{WORKSPACE_ID}'."
            )
        super().delete_thread(self._scope_tid(thread_id))


@dataclass(frozen=True)
class RuntimeContext:
    """Immutable snapshot of the currently active workspace runtime components."""

    config: AppConfig
    workdir: Path
    workspace_id: str
    model: Any
    tools: tuple[Any, ...]
    known_tool_names: frozenset[str]
    tool_node: ToolNode
    claude_md: Path
    memory_md: Path
    permission_store: ThreadPermissionStore
    runtime_trace_store: ThreadRuntimeTraceStore
    checkpointer: WorkspaceScopedSqliteSaver
    graph: "WorkspaceBoundGraph"


def _resolve_runtime_context(
    runtime_context: "RuntimeContext | None" = None,
) -> "RuntimeContext":
    """Resolve and validate the active RuntimeContext, failing closed on stale or uninitialized state."""
    active = CURRENT_RUNTIME_CONTEXT
    if runtime_context is None:
        if active is None:
            raise RuntimeError(
                "Runtime context is not initialized. Call configure_workspace() first."
            )
        if (
            not WORKSPACE_ID
            or WORKDIR is None
            or active.workspace_id != WORKSPACE_ID
            or active.workdir != WORKDIR
        ):
            raise WorkspaceIsolationError(
                f"Active runtime context for workspace '{active.workspace_id}' "
                f"does not match active workspace '{WORKSPACE_ID}'."
            )
        return active

    if not isinstance(runtime_context, RuntimeContext):
        raise TypeError("runtime_context must be a RuntimeContext instance or None.")
    if active is None or not WORKSPACE_ID or WORKDIR is None:
        raise WorkspaceIsolationError(
            f"Stale runtime context for workspace '{runtime_context.workspace_id}' "
            "cannot be used when no active runtime is initialized."
        )
    if (
        runtime_context is not active
        or runtime_context.workspace_id != WORKSPACE_ID
        or runtime_context.workdir != WORKDIR
    ):
        raise WorkspaceIsolationError(
            f"Stale runtime context bound to workspace '{runtime_context.workspace_id}' "
            f"cannot be used while active workspace is '{WORKSPACE_ID}'."
        )
    return runtime_context


class WorkspaceBoundGraph:
    """Compiled graph wrapper that fails closed if invoked after workspace reconfiguration."""

    def __init__(self, *, workspace_id: str, workdir: Path, graph: Any) -> None:
        self.workspace_id = workspace_id
        self.workdir = workdir
        self._graph = graph

    def _ensure_active(self, config: RunnableConfig | None = None) -> None:
        if not WORKSPACE_ID or self.workspace_id != WORKSPACE_ID or self.workdir != WORKDIR:
            raise WorkspaceIsolationError(
                f"Stale graph bound to workspace '{self.workspace_id}' cannot execute "
                f"after workspace changed to '{WORKSPACE_ID}'."
            )
        cfg_ws = get_workspace_id(config)
        if cfg_ws is not None and cfg_ws != self.workspace_id:
            raise WorkspaceIsolationError(
                f"Graph config targets workspace '{cfg_ws}', "
                f"not active workspace '{self.workspace_id}'."
            )

    def invoke(self, input_data: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        self._ensure_active(config)
        return self._graph.invoke(input_data, config, **kwargs)

    async def ainvoke(self, input_data: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        self._ensure_active(config)
        return await self._graph.ainvoke(input_data, config, **kwargs)

    def stream(self, input_data: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        self._ensure_active(config)
        return self._graph.stream(input_data, config, **kwargs)

    async def astream(self, input_data: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        self._ensure_active(config)
        return self._graph.astream(input_data, config, **kwargs)

    def get_state(self, config: RunnableConfig, **kwargs: Any) -> Any:
        self._ensure_active(config)
        return self._graph.get_state(config, **kwargs)

    async def aget_state(self, config: RunnableConfig, **kwargs: Any) -> Any:
        self._ensure_active(config)
        return await self._graph.aget_state(config, **kwargs)

    def update_state(self, config: RunnableConfig, values: Any, **kwargs: Any) -> Any:
        self._ensure_active(config)
        return self._graph.update_state(config, values, **kwargs)

    async def aupdate_state(self, config: RunnableConfig, values: Any, **kwargs: Any) -> Any:
        self._ensure_active(config)
        return await self._graph.aupdate_state(config, values, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._graph, name)


class _RuntimeLifecycleGate:
    """In-process reader/writer gate preventing runtime replacement during active operations."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._active_ops = 0
        self._waiting_writers = 0
        self._writer_thread_id: int | None = None
        self._writer_depth = 0
        self._shared_depths: dict[int, int] = {}

    @contextmanager
    def shared(self) -> Iterator[None]:
        tid = threading.get_ident()
        entered = False
        with self._cond:
            depth = self._shared_depths.get(tid, 0)
            if depth > 0:
                self._shared_depths[tid] = depth + 1
                entered = True
            else:
                while self._writer_thread_id is not None or self._waiting_writers > 0:
                    self._cond.wait()
                self._shared_depths[tid] = 1
                self._active_ops += 1
                entered = True
        try:
            yield
        finally:
            if entered:
                with self._cond:
                    cur = self._shared_depths.get(tid, 1) - 1
                    if cur <= 0:
                        self._shared_depths.pop(tid, None)
                        self._active_ops -= 1
                        if self._active_ops == 0:
                            self._cond.notify_all()
                    else:
                        self._shared_depths[tid] = cur

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        tid = threading.get_ident()
        entered = False
        with self._cond:
            if self._writer_thread_id == tid:
                self._writer_depth += 1
                entered = True
            elif self._shared_depths.get(tid, 0) > 0:
                raise RuntimeError(
                    "Cannot reconfigure runtime while holding shared lifecycle access on the same thread."
                )
            else:
                self._waiting_writers += 1
                try:
                    while self._active_ops > 0 or self._writer_thread_id is not None:
                        self._cond.wait()
                finally:
                    self._waiting_writers -= 1
                    if self._waiting_writers == 0 and self._writer_thread_id is None:
                        self._cond.notify_all()
                self._writer_thread_id = tid
                self._writer_depth = 1
                entered = True
        try:
            yield
        finally:
            if entered:
                with self._cond:
                    self._writer_depth -= 1
                    if self._writer_depth == 0:
                        self._writer_thread_id = None
                        self._cond.notify_all()


@dataclass
class _ThreadLockEntry:
    lock: threading.Lock
    ref_count: int = 0


class _ThreadExecutionLockRegistry:
    """Reference-counted per-(workspace_id, thread_id) execution locks."""

    def __init__(self) -> None:
        self._registry_lock = threading.Lock()
        self._entries: dict[tuple[str, str | None], _ThreadLockEntry] = {}

    @contextmanager
    def acquire(
        self,
        workspace_id: str | None,
        thread_id: str | None,
    ) -> Iterator[None]:
        ws = workspace_id or DEFAULT_WORKSPACE_SCOPE
        key: tuple[str, str | None] = (ws, thread_id)
        with self._registry_lock:
            entry = self._entries.get(key)
            if entry is None:
                entry = _ThreadLockEntry(lock=threading.Lock(), ref_count=0)
                self._entries[key] = entry
            entry.ref_count += 1

        acquired = False
        try:
            acquired = entry.lock.acquire()
            yield
        finally:
            if acquired:
                entry.lock.release()
            with self._registry_lock:
                entry.ref_count -= 1
                if entry.ref_count == 0 and self._entries.get(key) is entry:
                    self._entries.pop(key, None)


_RUNTIME_LIFECYCLE_GATE = _RuntimeLifecycleGate()
_THREAD_LOCK_REGISTRY = _ThreadExecutionLockRegistry()


def configure_runtime(
    cfg: AppConfig,
    *,
    initialize_default_workspace: bool = False,
    reinit_model: bool = True,
) -> Path:
    """Bind configuration, workspace tools, stores, and compiled graph cleanly."""
    with _RUNTIME_LIFECYCLE_GATE.exclusive():
        return _configure_runtime_locked(
            cfg,
            initialize_default_workspace=initialize_default_workspace,
            reinit_model=reinit_model,
        )


def _configure_runtime_locked(
    cfg: AppConfig,
    *,
    initialize_default_workspace: bool = False,
    reinit_model: bool = True,
) -> Path:
    global CONFIG, WORKDIR, WORKSPACE_ID, model
    global read_file, write_file, glob_search, grep_search, edit_file
    global project_overview, python_outline
    global repo_map, import_graph, symbol_search, symbol_references, impact_analysis
    global git_status, git_diff, git_log
    global verify_syntax, run_pytest, run_pyright, run_ruff
    global create_plan, update_plan_step, get_plan, clear_plan
    global shell, web_search, save_memory
    global TOOLS, KNOWN_TOOL_NAMES, TOOL_NODE
    global CLAUDE_MD, MEMORY_MD, checkpointer, claude_code, CURRENT_RUNTIME_CONTEXT

    CONFIG = cfg
    WORKDIR = cfg.workdir.resolve()
    WORKSPACE_ID = compute_workspace_id(WORKDIR)
    if initialize_default_workspace:
        initialize_workspace(WORKDIR)

    if reinit_model or model is None:
        model = create_chat_model(
            CONFIG.provider,
            CONFIG.model_name,
            CONFIG.api_key_for_provider(),
            init_fn=init_chat_model,
        )

    read_file, write_file, glob_search, grep_search, edit_file = create_filesystem_tools(
        WORKDIR
    )
    project_overview, python_outline = create_analysis_tools(WORKDIR)
    repo_map, import_graph, symbol_search, symbol_references, impact_analysis = create_repo_intelligence_tools(
        WORKDIR,
        redact_fn=_redact_secret_text,
    )
    git_status, git_diff, git_log = create_git_tools(
        WORKDIR,
        redact_fn=_redact_secret_text,
    )
    verify_syntax, run_pytest, run_pyright, run_ruff = create_verification_tools(
        WORKDIR,
        redact_fn=_redact_secret_text,
    )
    create_plan, update_plan_step, get_plan, clear_plan = create_planning_tools()
    shell = create_terminal_tool(WORKDIR, redact_fn=_redact_secret_text)

    tavily_api_key = CONFIG.tavily_api_key
    web_search = (
        TavilySearch(max_results=5, tavily_api_key=tavily_api_key)
        if tavily_api_key
        else None
    )
    save_memory = create_save_memory_tool(
        WORKDIR,
        known_secrets_fn=_active_configured_secrets,
    )

    tools_list: list[Any] = [
        read_file,
        write_file,
        glob_search,
        grep_search,
        edit_file,
        project_overview,
        python_outline,
        repo_map,
        import_graph,
        symbol_search,
        symbol_references,
        impact_analysis,
        git_status,
        git_diff,
        git_log,
        verify_syntax,
        run_pytest,
        run_pyright,
        run_ruff,
        create_plan,
        update_plan_step,
        get_plan,
        clear_plan,
        shell,
    ]
    if web_search is not None:
        tools_list.append(web_search)
    tools_list.append(save_memory)

    TOOLS = tools_list
    KNOWN_TOOL_NAMES = frozenset(t.name for t in TOOLS)
    TOOL_NODE = ToolNode(
        TOOLS,
        handle_tool_errors=build_tool_error_handler(redact_fn=_redact_secret_text),
    )
    CLAUDE_MD = WORKDIR / "CLAUDE.md"
    MEMORY_MD = WORKDIR / "MEMORY.md"
    aai.settings.api_key = CONFIG.assemblyai_api_key

    # Isolate permissions, runtime traces, checkpointer, and compiled graph by workspace identity.
    PERMISSION_STORE.set_active_workspace(WORKSPACE_ID)
    PERMISSION_STORE.clear_workspace(WORKSPACE_ID)
    RUNTIME_TRACE_STORE.set_active_workspace(WORKSPACE_ID)
    RUNTIME_TRACE_STORE.clear_workspace(WORKSPACE_ID)
    close_fn = getattr(checkpointer, "close", None)
    if callable(close_fn):
        close_fn()
    db_path = default_checkpoint_db_path(CONFIG.base_dir)
    checkpointer = create_sqlite_checkpointer(
        db_path=db_path,
        workspace_id=WORKSPACE_ID,
        active_workspace_fn=lambda: WORKSPACE_ID,
    )
    compiled = builder.compile(checkpointer=checkpointer)
    claude_code = WorkspaceBoundGraph(
        workspace_id=WORKSPACE_ID,
        workdir=WORKDIR,
        graph=compiled,
    )
    CURRENT_RUNTIME_CONTEXT = RuntimeContext(
        config=CONFIG,
        workdir=WORKDIR,
        workspace_id=WORKSPACE_ID,
        model=model,
        tools=tuple(TOOLS),
        known_tool_names=KNOWN_TOOL_NAMES,
        tool_node=TOOL_NODE,
        claude_md=CLAUDE_MD,
        memory_md=MEMORY_MD,
        permission_store=PERMISSION_STORE,
        runtime_trace_store=RUNTIME_TRACE_STORE,
        checkpointer=checkpointer,
        graph=claude_code,
    )
    return WORKDIR


def _close_active_checkpointer() -> None:
    with _RUNTIME_LIFECYCLE_GATE.exclusive():
        close_fn = getattr(checkpointer, "close", None)
        if callable(close_fn):
            close_fn()
        _clear_session_secrets()


atexit.register(_close_active_checkpointer)


def configure_workspace(
    workdir: str | Path | None = None,
    *,
    load_env_file: bool = True,
    provider: str | None = None,
    model_name: str | None = None,
) -> Path:
    """Configure or switch the active workspace safely without creating starter files in existing repos."""
    if workdir is None:
        with _RUNTIME_LIFECYCLE_GATE.exclusive():
            if CONFIG is not None:
                default_dir = (CONFIG.base_dir / "my_project").resolve()
                if provider is not None or model_name is not None:
                    eff_provider = provider if provider is not None else (
                        None if (model_name and ":" in model_name) else CONFIG.provider
                    )
                    new_provider, new_model = resolve_provider_and_model(eff_provider, model_name)
                    validate_provider_api_key(new_provider, CONFIG.api_key_for_provider(new_provider))
                    cfg = replace(CONFIG, workdir=default_dir, provider=new_provider, model_name=new_model)
                    should_reinit = model is None or new_provider != CONFIG.provider or new_model != CONFIG.model_name
                else:
                    cfg = replace(CONFIG, workdir=default_dir)
                    should_reinit = model is None
            else:
                cfg = load_config(
                    BASE_DIR,
                    load_env_file=load_env_file,
                    provider=provider,
                    model_name=model_name,
                )
                should_reinit = model is None
            return configure_runtime(
                cfg,
                initialize_default_workspace=True,
                reinit_model=should_reinit,
            )

    validated_workdir = validate_workspace_path(workdir)
    with _RUNTIME_LIFECYCLE_GATE.exclusive():
        if CONFIG is not None:
            if provider is not None or model_name is not None:
                eff_provider = provider if provider is not None else (
                    None if (model_name and ":" in model_name) else CONFIG.provider
                )
                new_provider, new_model = resolve_provider_and_model(eff_provider, model_name)
                validate_provider_api_key(new_provider, CONFIG.api_key_for_provider(new_provider))
                cfg = replace(CONFIG, workdir=validated_workdir, provider=new_provider, model_name=new_model)
                should_reinit = model is None or new_provider != CONFIG.provider or new_model != CONFIG.model_name
            else:
                cfg = replace(CONFIG, workdir=validated_workdir)
                should_reinit = model is None
        else:
            cfg = load_config(
                BASE_DIR,
                load_env_file=load_env_file,
                workdir=validated_workdir,
                validate_explicit_workdir=True,
                provider=provider,
                model_name=model_name,
            )
            should_reinit = model is None
        return configure_runtime(
            cfg,
            initialize_default_workspace=False,
            reinit_model=should_reinit,
        )


@dataclass(frozen=True)
class ModelSwitchResult:
    """Structured outcome of a concurrency-safe runtime provider/model switch."""

    ok: bool
    provider: str
    model_name: str
    previous_provider: str
    previous_model_name: str


def switch_model_service(
    provider: str | None,
    model_name: str | None = None,
    *,
    api_key: str | None = None,
    active_thread_id: str | None = None,
    runtime_context: RuntimeContext | None = None,
) -> ModelSwitchResult:
    """Safely switch the active provider/model under the exclusive lifecycle gate."""
    with _RUNTIME_LIFECYCLE_GATE.exclusive():
        ctx = _resolve_runtime_context(runtime_context)
        canonical_provider, resolved_model = resolve_provider_and_model(provider, model_name)

        if api_key is not None and not isinstance(api_key, str):
            raise TypeError("API key must be a string.")
        explicit_key = api_key.strip() if isinstance(api_key, str) else None
        if explicit_key is not None and not explicit_key:
            raise ValueError("API key must not be empty.")

        candidate_key = (
            explicit_key
            if explicit_key is not None
            else ctx.config.api_key_for_provider(canonical_provider)
        )
        validated_key = validate_provider_api_key(canonical_provider, candidate_key)

        thread_ids: list[str] = []
        seen_tids: set[str] = set()
        if active_thread_id is not None:
            clean_active = validate_thread_id(active_thread_id)
            seen_tids.add(clean_active)
            thread_ids.append(clean_active)

        try:
            for tup in ctx.checkpointer.list(None):
                raw_tid = (tup.config.get("configurable") or {}).get("thread_id")
                if not isinstance(raw_tid, str) or not raw_tid.strip():
                    raise PersistenceError(
                        "Encountered malformed checkpoint thread_id during switch safety check."
                    )
                tid = raw_tid.strip()
                if tid not in seen_tids:
                    seen_tids.add(tid)
                    thread_ids.append(tid)
        except (WorkspaceIsolationError, PersistenceError):
            raise
        except Exception as exc:
            raise PersistenceError(
                f"Failed to inspect workspace threads before switching provider ({type(exc).__name__})."
            ) from exc

        for tid in thread_ids:
            thread_cfg = build_run_config(thread_id=tid, runtime_context=ctx)
            try:
                snapshot = ctx.graph.get_state(thread_cfg)
            except (WorkspaceIsolationError, PersistenceError):
                raise
            except Exception as exc:
                raise PersistenceError(
                    f"Failed to inspect thread '{tid}' state before switching provider ({type(exc).__name__})."
                ) from exc

            pending_interrupts = [
                intr
                for t in (getattr(snapshot, "tasks", ()) or ())
                for intr in (getattr(t, "interrupts", ()) or ())
            ]
            next_nodes = tuple(getattr(snapshot, "next", ()) or ())
            if pending_interrupts or next_nodes:
                raise RuntimeError(
                    f"Cannot switch provider/model while thread '{tid}' has a pending approval "
                    "or interrupted operation. Resume (/resume) or clear (/clear) it first."
                )

        new_model = create_chat_model(
            canonical_provider,
            resolved_model,
            validated_key,
            init_fn=init_chat_model,
        )

        prev_provider = ctx.config.provider
        prev_model_name = ctx.config.model_name
        key_updates: dict[str, Any] = {
            "provider": canonical_provider,
            "model_name": resolved_model,
        }
        if explicit_key is not None:
            for existing_secret in ctx.config.configured_secrets():
                _remember_session_secret(existing_secret)
            _remember_session_secret(validated_key)
            key_field_map = {
                "gemini": "google_api_key",
                "openai": "openai_api_key",
                "openrouter": "openrouter_api_key",
                "anthropic": "anthropic_api_key",
            }
            key_updates[key_field_map[canonical_provider]] = validated_key
        new_cfg = replace(ctx.config, **key_updates)

        global CONFIG, model, CURRENT_RUNTIME_CONTEXT
        CONFIG = new_cfg
        model = new_model
        CURRENT_RUNTIME_CONTEXT = replace(ctx, config=new_cfg, model=new_model)

        return ModelSwitchResult(
            ok=True,
            provider=canonical_provider,
            model_name=resolved_model,
            previous_provider=prev_provider,
            previous_model_name=prev_model_name,
        )


if __name__ != "__main__":
    configure_runtime(load_config(BASE_DIR), initialize_default_workspace=True)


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


def _confirm_yes_no(prompt: str) -> bool:
    """Prompt for a visible [y/N] confirmation, defaulting safely to False."""
    rendered = f"{escape(prompt)} \\[y/N]: "
    while True:
        try:
            choice = console.input(rendered).strip().lower()
        except (KeyboardInterrupt, EOFError):
            console.print()
            return False
        if choice in {"y", "yes"}:
            return True
        if choice in {"", "n", "no"}:
            return False
        console.print("[yellow]Invalid choice. Please enter y or n (default: N).[/]")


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
        warning_line = (
            "\n\n[yellow]Warning: Approved pytest execution runs repository code "
            "with the permissions of the current Windows user.[/]"
            if call.get("tool") == "run_pytest"
            else ""
        )
        console.print(
            Panel(
                f"{details}{warning_line}\n\n"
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


def speak(text: str, language_code: str = "en") -> None:
    """Read the agent's final response out loud in the active language."""
    _speak_impl(text, language_code, console=console, redact_fn=_redact_secret_text)


def _switch_provider_interactive(
    target_provider: str,
    target_model: str | None,
    *,
    active_thread_id: str | None = None,
    runtime_context: RuntimeContext | None = None,
) -> bool:
    """Validate target provider/model, prompt for missing key if needed, and switch."""
    explicit_key: str | None = None
    try:
        with _RUNTIME_LIFECYCLE_GATE.shared():
            ctx = _resolve_runtime_context(runtime_context)
        canonical_provider, resolved_model = resolve_provider_and_model(
            target_provider,
            target_model,
        )
    except (ValueError, TypeError, WorkspaceIsolationError, RuntimeError) as exc:
        console.print(f"[red]{escape(_redact_secret_text(str(exc)))}[/]")
        return False

    existing_key = (ctx.config.api_key_for_provider(canonical_provider) or "").strip()
    if not existing_key:
        spec = PROVIDER_SPECS[canonical_provider]
        try:
            entered = Prompt.ask(
                f"Enter {spec.env_var} for {spec.display_name}",
                password=True,
                console=console,
            )
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Provider switch cancelled.[/]")
            return False
        cleaned_key = (entered or "").strip()
        if not cleaned_key:
            console.print("[yellow]Empty API key; provider switch cancelled.[/]")
            return False
        explicit_key = cleaned_key

    try:
        res = switch_model_service(
            canonical_provider,
            resolved_model,
            api_key=explicit_key,
            active_thread_id=active_thread_id,
            runtime_context=ctx,
        )
    except (PersistenceError, WorkspaceIsolationError, ValueError, TypeError, RuntimeError) as exc:
        msg = _redact_secret_text(str(exc))
        if explicit_key:
            msg = msg.replace(explicit_key, "[REDACTED]")
        console.print(f"[red]{escape(msg)}[/]")
        return False
    except Exception as exc:  # noqa: BLE001 - CLI provider boundary: SDK auth/init errors must not crash chat loop.
        msg = format_runtime_error(exc)
        if explicit_key:
            msg = msg.replace(explicit_key, "[REDACTED]")
        console.print(f"[red]{escape(msg)}[/]")
        return False

    console.print(
        f"[cyan]Switched to {escape(res.provider)} ({escape(res.model_name)}).[/]"
    )
    return True


def handle_provider_command(
    arg: str = "",
    *,
    active_thread_id: str | None = None,
) -> None:
    """Display active provider/model or switch provider (and optional model)."""
    try:
        with _RUNTIME_LIFECYCLE_GATE.shared():
            ctx = _resolve_runtime_context()
    except (WorkspaceIsolationError, RuntimeError) as exc:
        console.print(f"[red]{escape(_redact_secret_text(str(exc)))}[/]")
        return

    cleaned = arg.strip()
    if not cleaned:
        spec = PROVIDER_SPECS.get(ctx.config.provider)
        display_name = spec.display_name if spec is not None else ctx.config.provider
        supported = ", ".join(PROVIDER_SPECS)
        console.print(
            Panel(
                f"Active provider: [bold]{escape(ctx.config.provider)}[/] ({escape(display_name)})\n"
                f"Active model:    [bold]{escape(ctx.config.model_name)}[/]\n"
                f"Supported:       {escape(supported)}\n"
                "Usage:           /provider <provider> [model] | /model <model>",
                title="Provider",
            )
        )
        return

    parts = cleaned.split(None, 1)
    raw_provider = parts[0]
    raw_model = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
    _switch_provider_interactive(
        raw_provider,
        raw_model,
        active_thread_id=active_thread_id,
        runtime_context=ctx,
    )


def handle_model_command(
    arg: str = "",
    *,
    active_thread_id: str | None = None,
) -> None:
    """Switch the model within the currently active provider."""
    cleaned = arg.strip()
    if not cleaned:
        console.print("[yellow]Usage: /model <model>[/]")
        return
    try:
        with _RUNTIME_LIFECYCLE_GATE.shared():
            ctx = _resolve_runtime_context()
    except (WorkspaceIsolationError, RuntimeError) as exc:
        console.print(f"[red]{escape(_redact_secret_text(str(exc)))}[/]")
        return
    _switch_provider_interactive(
        ctx.config.provider,
        cleaned,
        active_thread_id=active_thread_id,
        runtime_context=ctx,
    )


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
    *,
    runtime_context: RuntimeContext | None = None,
) -> RunnableConfig:
    """Build a validated LangGraph RunnableConfig bound to thread_id and active WORKSPACE_ID."""
    validated_tid = validate_thread_id(thread_id)
    if runtime_context is not None or CURRENT_RUNTIME_CONTEXT is not None:
        ws_id = _resolve_runtime_context(runtime_context).workspace_id
    else:
        ws_id = WORKSPACE_ID
    configurable: dict[str, Any] = {"thread_id": validated_tid}
    if ws_id:
        configurable["workspace_id"] = ws_id
    return {
        "configurable": configurable,
        "recursion_limit": recursion_limit,
    }


def format_runtime_error(exc: Exception) -> str:
    """Convert runtime exceptions into clear, secret-free user messages."""
    redacted = _redact_secret_text(str(exc)).strip()
    lowered = f"{type(exc).__name__} {redacted}".lower()

    if isinstance(exc, PersistenceError):
        return f"Persistence error: {redacted or 'checkpoint database operation failed.'}"
    if isinstance(exc, GraphRecursionError) or "recursion limit" in lowered:
        return (
            "Reached the maximum reasoning/tool-call recursion limit before finishing. "
            "Try breaking the request into smaller steps."
        )
    if (
        "401" in lowered
        or "403" in lowered
        or "unauthorized" in lowered
        or "authentication" in lowered
        or "invalid api key" in lowered
        or "invalid_api_key" in lowered
        or "api_key_invalid" in lowered
        or "permissiondenied" in lowered
        or "permission denied" in lowered
    ):
        return (
            "Authentication or permission failed for the configured AI provider. "
            "Check your API key (or switch with /provider or /model) and retry."
        )
    if (
        "model_not_found" in lowered
        or ("notfound" in lowered and "model" in lowered)
        or ("404" in lowered and "model" in lowered)
        or (
            "model" in lowered
            and (
                "does not exist" in lowered
                or "not found" in lowered
                or "is not supported" in lowered
            )
        )
    ):
        return (
            f"Requested model is unavailable or not found: {redacted or type(exc).__name__}. "
            "Use /model <name> or /provider to switch."
        )
    if "429" in lowered or "rate limit" in lowered or "quota" in lowered or "resourceexhausted" in lowered:
        return (
            "API rate limit or quota reached. Please wait and retry, "
            f"or switch with /provider / /model. ({redacted})"
        )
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


_COMMAND_HELP: dict[str, tuple[str, str, str]] = {
    "/help": ("Session & Inspection", "/help [command]", "Show grouped commands or usage details for one command"),
    "/status": ("Session & Inspection", "/status", "Show active provider, model, workspace, thread, language, and modes"),
    "/diagnostics": ("Session & Inspection", "/diagnostics", "Show process, thread, and current-turn diagnostics"),
    "/plan": ("Session & Inspection", "/plan", "Show the active task plan for the current thread"),
    "/changes": ("Session & Inspection", "/changes", "Show files changed by the agent in the current turn"),
    "/report": ("Session & Inspection", "/report", "Show current-turn execution report"),
    "/trace": ("Session & Inspection", "/trace [all]", "Show current-turn trace (or retained thread history with 'all')"),
    "/clear": ("Session & Inspection", "/clear", "Clear the active conversation thread and task plan (keeps workspace & MEMORY.md)"),
    "/exit": ("Session & Inspection", "/exit", "Quit the coding agent"),
    "/rollback": ("Changes & Rollback", "/rollback [path]", "List changed files or safely preview and roll back a file"),
    "/provider": ("Providers & Models", "/provider [name] [model]", "Show or switch the active AI provider and optional model"),
    "/model": ("Providers & Models", "/model <model>", "Switch model within the active provider"),
    "/voice": ("Voice & Language", "/voice", "Record from microphone and transcribe via AssemblyAI"),
    "/lang": ("Voice & Language", "/lang [en|te|hi]", "Switch language (English, Telugu, Hindi)"),
    "/tts": ("Voice & Language", "/tts", "Toggle spoken responses on/off"),
}


def show_help(topic: str | None = None) -> None:
    """Display grouped slash commands or focused usage details for one command."""
    cleaned = (topic or "").strip().lower()
    if cleaned:
        normalized = cleaned if cleaned.startswith("/") else f"/{cleaned}"
        entry = _COMMAND_HELP.get(normalized)
        if entry is None:
            close = difflib.get_close_matches(normalized, list(_COMMAND_HELP.keys()), n=1, cutoff=0.55)
            hint = f" Did you mean [bold]{escape(close[0])}[/]?" if close else ""
            console.print(
                f"[yellow]No help entry for {escape(cleaned)}.{hint} "
                "Type [bold]/help[/] to list all commands.[/]"
            )
            return
        group, usage, desc = entry
        console.print(
            Panel(
                f"[bold]Usage:[/] {escape(usage)}\n"
                f"[bold]Group:[/] {escape(group)}\n"
                f"[bold]Description:[/] {escape(desc)}",
                title=f"Help: {escape(normalized)}",
                border_style="cyan",
            )
        )
        return

    sections: dict[str, list[tuple[str, str]]] = {}
    for group, usage, desc in _COMMAND_HELP.values():
        sections.setdefault(group, []).append((usage, desc))

    lines: list[str] = []
    for idx, (group, items) in enumerate(sections.items()):
        if idx > 0:
            lines.append("")
        lines.append(f"[bold cyan]{escape(group)}[/]")
        for usage, desc in items:
            lines.append(f"  [bold]{escape(usage):<25}[/] {escape(desc)}")

    lines.append("")
    lines.append("[dim]Tips: /help <command> for details | Ctrl+C interrupts a running turn[/]")
    console.print(Panel("\n".join(lines), title="Commands", border_style="cyan"))


def get_thread_plan(
    config: RunnableConfig,
    *,
    runtime_context: RuntimeContext | None = None,
) -> dict[str, Any] | None:
    """Read the active thread's task_plan from graph state/checkpointer without invoking the LLM."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    try:
        snapshot = ctx.graph.get_state(config)
        if isinstance(snapshot.values, Mapping):
            plan = snapshot.values.get("task_plan")
            return dict(plan) if isinstance(plan, Mapping) else None
    except (WorkspaceIsolationError, PersistenceError):
        raise
    except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
        pass
    try:
        tup = ctx.checkpointer.get_tuple(config)
        if tup and isinstance(tup.checkpoint, dict):
            plan = tup.checkpoint.get("channel_values", {}).get("task_plan")
            return dict(plan) if isinstance(plan, Mapping) else None
    except (WorkspaceIsolationError, PersistenceError):
        raise
    except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
        pass
    return None


def show_plan(config: RunnableConfig) -> None:
    """Display the active thread's task plan locally."""
    try:
        plan = get_thread_plan(config)
    except (PersistenceError, WorkspaceIsolationError) as exc:
        console.print(f"[red]{escape(format_runtime_error(exc))}[/]")
        return
    console.print(Panel(escape(format_task_plan(plan)), title="Task Plan", border_style="blue"))
    if plan is None:
        console.print("[dim]Tip: Ask Skyre to plan a multi-step task to populate the thread plan.[/]")


def _load_turn_change_state(
    config: RunnableConfig,
    *,
    runtime_context: RuntimeContext | None = None,
) -> TurnChangeState:
    """Load and turn-synchronize TurnChangeState from checkpoint without calling the LLM."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    raw_changes: Any = None
    checkpoint_messages: list[BaseMessage] | None = None
    try:
        snapshot = ctx.graph.get_state(config)
        if isinstance(snapshot.values, Mapping):
            raw_changes = snapshot.values.get("change_state")
            msgs = snapshot.values.get("messages")
            if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes)):
                checkpoint_messages = [m for m in msgs if isinstance(m, BaseMessage)]
    except (WorkspaceIsolationError, PersistenceError):
        raise
    except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
        pass
    if raw_changes is None or checkpoint_messages is None:
        try:
            tup = ctx.checkpointer.get_tuple(config)
            if tup and isinstance(tup.checkpoint, dict):
                ch = tup.checkpoint.get("channel_values", {})
                if raw_changes is None:
                    raw_changes = ch.get("change_state")
                if checkpoint_messages is None:
                    msgs = ch.get("messages")
                    if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes)):
                        checkpoint_messages = [m for m in msgs if isinstance(m, BaseMessage)]
        except (WorkspaceIsolationError, PersistenceError):
            raise
        except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
            pass
    if checkpoint_messages is not None:
        return sync_turn_change_state(raw_changes, checkpoint_messages)
    return sync_turn_change_state(raw_changes, [])


def get_thread_changes(
    config: RunnableConfig,
    *,
    runtime_context: RuntimeContext | None = None,
) -> str:
    """Read and format the active turn's tracked file changes without invoking the LLM."""
    ctx = _resolve_runtime_context(runtime_context)
    cs = _load_turn_change_state(config, runtime_context=ctx)
    return format_turn_changes(cs, redact_fn=_redact_secret_text)


def show_changes(config: RunnableConfig) -> None:
    """Display tracked current-turn agent file changes locally without invoking the LLM."""
    try:
        text = get_thread_changes(config)
    except (PersistenceError, WorkspaceIsolationError) as exc:
        console.print(f"[red]{escape(format_runtime_error(exc))}[/]")
        return
    console.print(Panel(escape(text), title="Turn File Changes", border_style="yellow"))
    if "No file changes" not in text:
        console.print("[dim]Tip: Use /rollback <path> to revert a file or /report for a full turn summary.[/]")


def get_thread_report(
    config: RunnableConfig,
    *,
    runtime_context: RuntimeContext | None = None,
) -> str:
    """Build and format the current-turn execution report without invoking the LLM."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    cs = _load_turn_change_state(config, runtime_context=ctx)
    trace_events = get_thread_trace(config, current_turn_only=True, runtime_context=ctx)
    checkpoint_messages: list[BaseMessage] = []
    try:
        snapshot = ctx.graph.get_state(config)
        if isinstance(snapshot.values, Mapping):
            msgs = snapshot.values.get("messages")
            if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes)):
                checkpoint_messages = [m for m in msgs if isinstance(m, BaseMessage)]
    except (WorkspaceIsolationError, PersistenceError):
        raise
    except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
        pass
    if not checkpoint_messages:
        try:
            tup = ctx.checkpointer.get_tuple(config)
            if tup and isinstance(tup.checkpoint, dict):
                msgs = tup.checkpoint.get("channel_values", {}).get("messages")
                if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes)):
                    checkpoint_messages = [m for m in msgs if isinstance(m, BaseMessage)]
        except (WorkspaceIsolationError, PersistenceError):
            raise
        except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
            pass
    report = build_execution_report(
        thread_id=get_thread_id(config),
        change_state=cs,
        trace_events=trace_events,
        messages=checkpoint_messages,
        redact_fn=_redact_secret_text,
    )
    return format_execution_report(report, redact_fn=_redact_secret_text)


def show_report(config: RunnableConfig) -> None:
    """Display the current-turn execution report locally without invoking the LLM."""
    try:
        text = get_thread_report(config)
    except (PersistenceError, WorkspaceIsolationError) as exc:
        console.print(f"[red]{escape(format_runtime_error(exc))}[/]")
        return
    console.print(Panel(escape(text), title="Execution Report", border_style="green"))


@dataclass(frozen=True)
class RollbackExecutionResult:
    """Structured outcome of a non-interactive file rollback operation."""

    ok: bool
    message: str
    checkpoint_updated: bool = False
    warning: str | None = None


def preview_rollback_service(
    config: RunnableConfig,
    raw_path: str,
    *,
    runtime_context: RuntimeContext | None = None,
) -> RollbackPlan:
    """Validate and build a non-interactive rollback preview without mutating files."""
    with _RUNTIME_LIFECYCLE_GATE.shared():
        ctx = _resolve_runtime_context(runtime_context)
        _assert_active_workspace_config(config)
        cs = _load_turn_change_state(config, runtime_context=ctx)
        return prepare_rollback(ctx.workdir, cs, raw_path.strip(), redact_fn=_redact_secret_text)


def execute_rollback_service(
    config: RunnableConfig,
    raw_path: str,
    *,
    runtime_context: RuntimeContext | None = None,
) -> RollbackExecutionResult:
    """Execute a non-interactive file rollback and update checkpointed change_state."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    tid = get_thread_id(config) or ""
    with (
        _RUNTIME_LIFECYCLE_GATE.shared(),
        _THREAD_LOCK_REGISTRY.acquire(ctx.workspace_id, tid),
    ):
            ctx = _resolve_runtime_context(runtime_context)
            _assert_active_workspace_config(config)
            cs = _load_turn_change_state(config, runtime_context=ctx)
            ok, msg, updated_cs = execute_rollback(
                ctx.workdir,
                cs,
                raw_path.strip(),
                redact_fn=_redact_secret_text,
            )
            if not ok:
                return RollbackExecutionResult(ok=False, message=msg, checkpoint_updated=False)
            try:
                ctx.graph.update_state(config, {"change_state": updated_cs.to_dict()})
            except PersistenceError as exc:
                return RollbackExecutionResult(
                    ok=True,
                    message=msg,
                    checkpoint_updated=False,
                    warning=format_runtime_error(exc),
                )
            return RollbackExecutionResult(ok=True, message=msg, checkpoint_updated=True)


def rollback_file(
    config: RunnableConfig,
    raw_path: str = "",
    *,
    runtime_context: RuntimeContext | None = None,
) -> None:
    """List current-turn changes or preview, confirm, and safely roll back one file locally."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    cleaned = raw_path.strip()
    if not cleaned:
        try:
            cs = _load_turn_change_state(config, runtime_context=ctx)
        except PersistenceError as exc:
            console.print(f"[red]{escape(format_runtime_error(exc))}[/]")
            return
        console.print(
            Panel(escape(format_turn_changes(cs, redact_fn=_redact_secret_text)), title="Turn File Changes")
        )
        if cs.changes:
            console.print(
                "[cyan]Use /rollback <file_path> to preview and confirm rolling back a specific file.[/]"
            )
        return

    try:
        plan = preview_rollback_service(config, cleaned, runtime_context=ctx)
    except PersistenceError as exc:
        console.print(f"[red]{escape(format_runtime_error(exc))}[/]")
        return
    if not plan.allowed:
        console.print(Panel(escape(plan.reason), title="Rollback Refused"))
        return

    console.print(Panel(escape(plan.preview), title="Confirm Rollback"))
    if not _confirm_yes_no("Proceed with rollback?"):
        console.print("[yellow]Rollback cancelled.[/]")
        return

    try:
        rb_res = execute_rollback_service(config, cleaned, runtime_context=ctx)
    except PersistenceError as exc:
        console.print(f"[red]{escape(format_runtime_error(exc))}[/]")
        return
    if rb_res.ok:
        console.print(f"[green]{escape(rb_res.message)}[/]")
        if not rb_res.checkpoint_updated and rb_res.warning:
            console.print(
                f"[yellow]Warning:[/] File rollback succeeded on disk, but checkpoint state could not be updated "
                f"({escape(rb_res.warning)})."
            )
    else:
        console.print(f"[red]{escape(rb_res.message)}[/]")


def show_status(
    *,
    thread_id: str,
    tts_enabled: bool,
    recursion_limit: int,
    runtime_context: RuntimeContext | None = None,
) -> None:
    """Display current runtime status without exposing any API keys or secrets."""
    ctx = _resolve_runtime_context(runtime_context)
    proc = build_process_diagnostics(
        model_name=ctx.config.model_name,
        workdir=ctx.workdir,
        current_language=CURRENT_LANGUAGE,
        supported_languages=SUPPORTED_LANGUAGES,
        tts_enabled=tts_enabled,
        recursion_limit=recursion_limit,
        web_search_enabled=(web_search is not None),
        voice_configured=bool(aai.settings.api_key),
        provider=ctx.config.provider,
        redact_fn=_redact_secret_text,
    )
    console.print(
        Panel(
            format_process_status(proc, workspace_path=ctx.workdir, thread_id=thread_id),
            title="Status",
            border_style="cyan",
        )
    )


def get_thread_diagnostics(
    config: RunnableConfig,
    *,
    tts_enabled: bool = False,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
    runtime_context: RuntimeContext | None = None,
) -> AgentDiagnosticsReport:
    """Read-only aggregation of process, thread, and current-turn diagnostics without calling the LLM."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    proc = build_process_diagnostics(
        model_name=ctx.config.model_name,
        workdir=ctx.workdir,
        current_language=CURRENT_LANGUAGE,
        supported_languages=SUPPORTED_LANGUAGES,
        tts_enabled=tts_enabled,
        recursion_limit=recursion_limit,
        web_search_enabled=(web_search is not None),
        voice_configured=bool(aai.settings.api_key),
        provider=ctx.config.provider,
        redact_fn=_redact_secret_text,
    )
    tid = get_thread_id(config)
    if tid is None:
        return collect_agent_diagnostics(
            process=proc,
            has_checkpoint=False,
            redact_fn=_redact_secret_text,
        )

    has_checkpoint = False
    raw_messages: Any = None
    raw_plan: Any = None
    raw_failure: Any = None
    raw_trace: Any = None

    try:
        snapshot = ctx.graph.get_state(config)
        if isinstance(snapshot.values, Mapping) and snapshot.values:
            has_checkpoint = True
            raw_messages = snapshot.values.get("messages")
            raw_plan = snapshot.values.get("task_plan")
            raw_failure = snapshot.values.get("failure_state")
            raw_trace = snapshot.values.get("trace_state")
    except (WorkspaceIsolationError, PersistenceError):
        raise
    except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
        pass

    if not has_checkpoint:
        try:
            tup = ctx.checkpointer.get_tuple(config)
            if tup and isinstance(tup.checkpoint, dict):
                ch = tup.checkpoint.get("channel_values")
                if isinstance(ch, Mapping):
                    has_checkpoint = True
                    raw_messages = ch.get("messages")
                    raw_plan = ch.get("task_plan")
                    raw_failure = ch.get("failure_state")
                    raw_trace = ch.get("trace_state")
        except (WorkspaceIsolationError, PersistenceError):
            raise
        except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
            pass

    always_count = len(ctx.permission_store.allowed_for(tid, workspace_id=ctx.workspace_id or None))
    rt_events = ctx.runtime_trace_store.get_events(tid, workspace_id=ctx.workspace_id or None)
    return collect_agent_diagnostics(
        process=proc,
        has_checkpoint=has_checkpoint,
        messages=raw_messages,
        raw_task_plan=raw_plan,
        raw_failure_state=raw_failure,
        raw_trace_state=raw_trace,
        runtime_events=rt_events,
        always_approval_count=always_count,
        redact_fn=_redact_secret_text,
    )


def _publish_live_progress(
    config: RunnableConfig | None,
    *,
    stage: OperationStage,
    status: OperationStatus,
    workspace_id: str | None = None,
    last_event_type: str | None = None,
    last_tool_name: str | None = None,
    pending_approval_count: int = 0,
    increment_llm_calls: int = 0,
    increment_tool_calls: int = 0,
    increment_verification_checks: int = 0,
    error_summary: str | None = None,
    task_plan: Any = None,
) -> OperationProgress:
    """Publish a bounded, secret-safe live progress update for a thread."""
    tid = get_thread_id(config) or ""
    ws_id = workspace_id
    if ws_id is None and isinstance(config, Mapping):
        conf = config.get("configurable")
        if isinstance(conf, Mapping) and conf.get("workspace_id") is not None:
            ws_id = str(conf.get("workspace_id"))
    if ws_id is None:
        ws_id = WORKSPACE_ID or None
    plan_done: int | None = None
    plan_total: int | None = None
    parsed_plan = parse_task_plan(task_plan if isinstance(task_plan, Mapping) else None)
    if parsed_plan is not None:
        plan_total = len(parsed_plan.steps)
        plan_done = sum(1 for s in parsed_plan.steps if s.status == "completed")
    return LIVE_PROGRESS_STORE.record_stage(
        tid,
        stage=stage,
        status=status,
        workspace_id=ws_id,
        last_event_type=last_event_type,
        last_tool_name=last_tool_name,
        pending_approval_count=pending_approval_count,
        plan_completed_steps=plan_done,
        plan_total_steps=plan_total,
        increment_llm_calls=increment_llm_calls,
        increment_tool_calls=increment_tool_calls,
        increment_verification_checks=increment_verification_checks,
        error_summary=error_summary,
        redact_fn=_redact_secret_text,
    )


def _publish_terminal_turn_progress(
    config: RunnableConfig,
    turn_res: "TurnResult",
    *,
    workspace_id: str | None = None,
) -> None:
    if turn_res.status == "interrupted":
        _publish_live_progress(
            config,
            stage="awaiting_approval",
            status="waiting",
            workspace_id=workspace_id,
            last_event_type="approval_requested",
            pending_approval_count=len(turn_res.pending_approvals),
        )
    elif turn_res.status == "completed":
        _publish_live_progress(
            config,
            stage="completed",
            status="completed",
            workspace_id=workspace_id,
            pending_approval_count=0,
        )
    elif turn_res.error_category == "user_interrupt":
        _publish_live_progress(
            config,
            stage="interrupted",
            status="interrupted",
            workspace_id=workspace_id,
            error_summary=turn_res.error or "Turn interrupted by user.",
        )
    else:
        _publish_live_progress(
            config,
            stage="failed",
            status="failed",
            workspace_id=workspace_id,
            error_summary=turn_res.error or "Turn failed.",
        )


def get_thread_progress(
    config: RunnableConfig,
    *,
    runtime_context: RuntimeContext | None = None,
) -> OperationProgress:
    """Derive bounded, secret-free operation progress for a thread without invoking the LLM."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    tid = get_thread_id(config) or ""
    live = LIVE_PROGRESS_STORE.get(
        tid,
        workspace_id=ctx.workspace_id or None,
    )
    if live is not None:
        return live
    with _THREAD_LOCK_REGISTRY.acquire(ctx.workspace_id, tid):
        live = LIVE_PROGRESS_STORE.get(tid, workspace_id=ctx.workspace_id or None)
        if live is not None:
            return live
        diag = get_thread_diagnostics(config, runtime_context=ctx)
        pending_count = 0
        next_nodes: tuple[str, ...] = ()
        last_is_final_ai = False
        try:
            snapshot = ctx.graph.get_state(config)
            next_nodes = tuple(str(n) for n in (getattr(snapshot, "next", ()) or ()))
            for task in (getattr(snapshot, "tasks", ()) or ()):
                for intr in (getattr(task, "interrupts", ()) or ()):
                    val = getattr(intr, "value", None)
                    pending_count += len(val) if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) else 1
            values = getattr(snapshot, "values", None)
            if isinstance(values, Mapping):
                msgs = values.get("messages")
                if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes)) and msgs:
                    last_msg = msgs[-1]
                    last_is_final_ai = isinstance(last_msg, AIMessage) and not bool(last_msg.tool_calls)
        except (WorkspaceIsolationError, PersistenceError):
            raise
        except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
            pass
        return derive_operation_progress(
            diag,
            pending_approval_count=pending_count,
            next_nodes=next_nodes,
            last_message_is_final_ai=last_is_final_ai,
            redact_fn=_redact_secret_text,
        )


def show_diagnostics(
    config: RunnableConfig,
    *,
    tts_enabled: bool = False,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> None:
    """Display structured, secret-free diagnostics locally without calling the LLM."""
    try:
        report = get_thread_diagnostics(
            config,
            tts_enabled=tts_enabled,
            recursion_limit=recursion_limit,
        )
    except (PersistenceError, WorkspaceIsolationError) as exc:
        console.print(f"[red]{escape(format_runtime_error(exc))}[/]")
        return
    console.print(Panel(escape(format_agent_diagnostics(report)), title="Diagnostics", border_style="cyan"))


def _coerce_trace_events(
    raw_events: Sequence[TraceEvent | Mapping[str, Any]],
) -> list[TraceEvent]:
    """Revalidate and re-sanitize trace events at read/display boundaries."""
    validated: list[TraceEvent] = []
    for entry in raw_events:
        try:
            payload = entry.to_dict() if isinstance(entry, TraceEvent) else entry
            if not isinstance(payload, Mapping):
                continue
            validated.append(TraceEvent.from_dict(payload, redact_fn=_redact_secret_text))
        except TraceValidationError:
            continue
    return validated


def get_thread_trace(
    config: RunnableConfig,
    *,
    current_turn_only: bool = False,
    runtime_context: RuntimeContext | None = None,
) -> list[dict[str, Any]]:
    """Return combined committed graph trace events and thread-scoped runtime diagnostic events."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    thread_id = get_thread_id(config)
    if thread_id is None:
        return []

    raw_trace: Any = None
    checkpoint_messages: list[BaseMessage] | None = None
    try:
        snapshot = ctx.graph.get_state(config)
        if isinstance(snapshot.values, Mapping):
            raw_trace = snapshot.values.get("trace_state")
            msgs = snapshot.values.get("messages")
            if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes)):
                checkpoint_messages = [m for m in msgs if isinstance(m, BaseMessage)]
    except (WorkspaceIsolationError, PersistenceError):
        raise
    except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
        pass
    if raw_trace is None or checkpoint_messages is None:
        try:
            tup = ctx.checkpointer.get_tuple(config)
            if tup and isinstance(tup.checkpoint, dict):
                ch = tup.checkpoint.get("channel_values", {})
                if raw_trace is None:
                    raw_trace = ch.get("trace_state")
                if checkpoint_messages is None:
                    msgs = ch.get("messages")
                    if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes)):
                        checkpoint_messages = [m for m in msgs if isinstance(m, BaseMessage)]
        except (WorkspaceIsolationError, PersistenceError):
            raise
        except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
            pass

    if checkpoint_messages:
        latest_anchor = compute_turn_anchor(checkpoint_messages)
    elif isinstance(raw_trace, Mapping):
        latest_anchor = str(raw_trace.get("turn_anchor") or "no-human")
    else:
        latest_anchor = "no-human"

    events: list[TraceEvent] = []
    if isinstance(raw_trace, Mapping):
        parsed = TurnTraceState.from_dict(raw_trace, expected_anchor=latest_anchor)
        events.extend(
            _coerce_trace_events(
                parsed.current_turn_events if current_turn_only else parsed.events
            )
        )

    rt_events = ctx.runtime_trace_store.get_events(
        thread_id,
        turn_anchor=(latest_anchor if current_turn_only else None),
        workspace_id=ctx.workspace_id or None,
    )
    events.extend(_coerce_trace_events(rt_events))

    deduped: list[TraceEvent] = []
    seen_keys: set[tuple[str, str]] = set()
    for ev in events:
        if ev.idempotency_key:
            key = (ev.turn_anchor, ev.idempotency_key)
            if key in seen_keys:
                continue
            seen_keys.add(key)
        deduped.append(ev)
    return [e.to_dict() for e in deduped]


def show_trace(
    config: RunnableConfig,
    *,
    current_turn_only: bool = True,
) -> None:
    """Display bounded, secret-free execution trace events locally without calling the LLM."""
    try:
        raw_events = get_thread_trace(config, current_turn_only=current_turn_only)
    except (PersistenceError, WorkspaceIsolationError) as exc:
        console.print(f"[red]{escape(format_runtime_error(exc))}[/]")
        return
    empty_message = (
        "No execution trace events recorded for the current turn."
        if current_turn_only
        else "No execution trace events recorded for this thread."
    )
    formatted = format_execution_trace(
        raw_events,
        max_events=MAX_TRACE_DISPLAY_EVENTS,
        max_chars=MAX_TRACE_OUTPUT_CHARS,
        empty_message=empty_message,
        redact_fn=_redact_secret_text,
    )
    title = "Execution Trace (Current Turn)" if current_turn_only else "Execution Trace (Thread History)"
    console.print(Panel(escape(formatted), title=title, border_style="cyan"))


@dataclass(frozen=True)
class ClearThreadResult:
    """Structured outcome of a non-interactive thread-clear operation."""

    ok: bool
    thread_id: str
    message: str


def clear_thread_service(
    config: RunnableConfig,
    *,
    runtime_context: RuntimeContext | None = None,
) -> ClearThreadResult:
    """Clear only the target thread's checkpoint state, permissions, and runtime diagnostics."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    raw_tid = get_thread_id(config)
    tid = validate_thread_id(raw_tid if raw_tid is not None else "")
    with (
        _RUNTIME_LIFECYCLE_GATE.shared(),
        _THREAD_LOCK_REGISTRY.acquire(ctx.workspace_id, tid),
    ):
        ctx = _resolve_runtime_context(runtime_context)
        _assert_active_workspace_config(config)
        ws = ctx.workspace_id or None
        delete_fn = getattr(ctx.checkpointer, "delete_thread", None)
        if callable(delete_fn):
            delete_fn(tid)
        ctx.permission_store.clear_thread(tid, workspace_id=ws)
        ctx.runtime_trace_store.clear_thread(tid, workspace_id=ws)
        LIVE_PROGRESS_STORE.clear(tid, workspace_id=ws)
    return ClearThreadResult(
        ok=True,
        thread_id=tid,
        message=(
            f"Cleared conversation for thread '{tid}'. "
            "Workspace files, CLAUDE.md, MEMORY.md, and other threads were preserved."
        ),
    )


def clear_conversation(
    thread_id: str,
    *,
    runtime_context: RuntimeContext | None = None,
) -> None:
    """Clear only the active thread's checkpoint state, permissions, and runtime diagnostics."""
    ctx = _resolve_runtime_context(runtime_context)
    config = build_run_config(thread_id=thread_id, runtime_context=ctx)
    try:
        clear_thread_service(config, runtime_context=ctx)
    except PersistenceError as exc:
        console.print(f"[red]{escape(format_runtime_error(exc))}[/]")
        return
    console.print(
        f"[cyan]Cleared conversation for thread '{escape(thread_id)}'. "
        "Workspace files, CLAUDE.md, MEMORY.md, and other threads were preserved.[/]"
    )


def _checkpoint_message_count(
    config: RunnableConfig,
    fallback: int,
    *,
    runtime_context: RuntimeContext | None = None,
) -> int:
    """Return current checkpoint message count for thread recovery without dropping history."""
    ctx = _resolve_runtime_context(runtime_context)
    try:
        tup = ctx.checkpointer.get_tuple(config)
        if tup and isinstance(tup.checkpoint, dict):
            msgs = tup.checkpoint.get("channel_values", {}).get("messages")
            if isinstance(msgs, list):
                return len(msgs)
    except WorkspaceIsolationError:
        raise
    except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
        pass
    return fallback


def _checkpoint_turn_anchor(
    config: RunnableConfig,
    *,
    runtime_context: RuntimeContext | None = None,
) -> str:
    """Best-effort current turn anchor from checkpointed messages without mutating state."""
    ctx = _resolve_runtime_context(runtime_context)
    try:
        tup = ctx.checkpointer.get_tuple(config)
        if tup and isinstance(tup.checkpoint, dict):
            msgs = tup.checkpoint.get("channel_values", {}).get("messages")
            if isinstance(msgs, list):
                return compute_turn_anchor(msgs)
    except WorkspaceIsolationError:
        raise
    except (KeyError, ValueError, TypeError, AttributeError, RuntimeError):
        pass
    return "no-human"


def _record_runtime_trace_exception(
    exc: BaseException,
    config: RunnableConfig,
    *,
    stage: str,
    started_at: float,
    runtime_context: RuntimeContext | None = None,
) -> None:
    """Record sanitized metadata for uncaught runtime/LLM errors into RUNTIME_TRACE_STORE."""
    ctx = _resolve_runtime_context(runtime_context)
    ev_type, ev_outcome, ev_cat, ev_summary = classify_runtime_exception_safe(exc, stage=stage)
    anchor = _checkpoint_turn_anchor(config, runtime_context=ctx)
    duration_ms = max(0.0, (time.perf_counter() - started_at) * 1000.0)
    ctx.runtime_trace_store.record(
        get_thread_id(config),
        turn_anchor=anchor,
        event_type=ev_type,
        outcome=ev_outcome,
        duration_ms=duration_ms,
        error_category=ev_cat,
        recoverability="non_recoverable",
        summary=ev_summary,
        workspace_id=ctx.workspace_id or None,
    )


@dataclass(frozen=True)
class TurnResult:
    """Structured non-interactive outcome of a turn invocation or resume."""

    status: Literal["completed", "interrupted", "error"]
    messages: tuple[BaseMessage, ...]
    pending_approvals: tuple[dict[str, Any], ...]
    message_count: int = 0
    error: str | None = None
    error_category: str | None = None


def _extract_interrupt_approvals(raw_interrupts: Any) -> tuple[dict[str, Any], ...]:
    """Normalize LangGraph interrupt payloads into plain approval dictionaries."""
    if not isinstance(raw_interrupts, Sequence) or isinstance(raw_interrupts, (str, bytes)):
        return ()
    if not raw_interrupts:
        return ()
    first = raw_interrupts[0]
    raw_val = getattr(first, "value", first)
    if not isinstance(raw_val, Sequence) or isinstance(raw_val, (str, bytes)):
        return ()
    return tuple(dict(item) for item in raw_val if isinstance(item, Mapping))


def _turn_result_from_graph_output(
    result: Any,
    config: RunnableConfig,
    *,
    stage: str,
    started_at: float,
    fallback_count: int,
    ctx: RuntimeContext,
) -> TurnResult:
    """Convert raw graph invoke output into a structured TurnResult."""
    if isinstance(result, Mapping) and "__interrupt__" in result:
        approvals = _extract_interrupt_approvals(result.get("__interrupt__"))
        if not approvals:
            return TurnResult(
                status="error",
                messages=(),
                pending_approvals=(),
                message_count=fallback_count,
                error="Empty permission interrupt payload.",
                error_category="empty_interrupt",
            )
        raw_msgs = result.get("messages")
        msgs = (
            tuple(m for m in raw_msgs if isinstance(m, BaseMessage))
            if isinstance(raw_msgs, Sequence) and not isinstance(raw_msgs, (str, bytes))
            else ()
        )
        return TurnResult(
            status="interrupted",
            messages=msgs,
            pending_approvals=approvals,
            message_count=len(msgs) if msgs else fallback_count,
        )

    if not isinstance(result, dict) or not isinstance(result.get("messages"), list):
        anchor = _checkpoint_turn_anchor(config, runtime_context=ctx)
        summary = (
            "Agent workflow returned an unexpected non-dict or missing messages response."
            if stage == "invoke"
            else "Agent workflow returned an invalid response after HITL resume."
        )
        ctx.runtime_trace_store.record(
            get_thread_id(config),
            turn_anchor=anchor,
            event_type="turn_runtime_error",
            outcome="error",
            idempotency_key=f"{anchor}:rt:{stage}:invalid_response",
            duration_ms=max(0.0, (time.perf_counter() - started_at) * 1000.0),
            error_category="internal_error",
            recoverability="non_recoverable",
            summary=summary,
            workspace_id=ctx.workspace_id or None,
        )
        err_msg = (
            "Received an invalid response from the agent workflow."
            if stage == "invoke"
            else "Received an invalid response after resume."
        )
        return TurnResult(
            status="error",
            messages=(),
            pending_approvals=(),
            message_count=_checkpoint_message_count(config, fallback_count, runtime_context=ctx),
            error=err_msg,
            error_category="invalid_response",
        )

    msgs = tuple(m for m in result["messages"] if isinstance(m, BaseMessage))
    return TurnResult(
        status="completed",
        messages=msgs,
        pending_approvals=(),
        message_count=len(msgs),
    )


def get_pending_approvals_service(
    config: RunnableConfig,
    *,
    runtime_context: RuntimeContext | None = None,
) -> tuple[dict[str, Any], ...]:
    """Inspect persisted checkpoint state for pending HITL approvals without invoking the LLM."""
    with _RUNTIME_LIFECYCLE_GATE.shared():
        ctx = _resolve_runtime_context(runtime_context)
        _assert_active_workspace_config(config)
        snapshot = ctx.graph.get_state(config)
        pending_interrupts = [
            intr
            for t in (getattr(snapshot, "tasks", ()) or ())
            for intr in (getattr(t, "interrupts", ()) or ())
        ]
        return _extract_interrupt_approvals(pending_interrupts)


def run_turn_service(
    prompt_text: str,
    config: RunnableConfig,
    *,
    runtime_context: RuntimeContext | None = None,
    fallback_count: int = 0,
) -> TurnResult:
    """Invoke a single non-interactive agent turn and return a structured TurnResult."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    tid = get_thread_id(config) or ""
    with (
        _RUNTIME_LIFECYCLE_GATE.shared(),
        _THREAD_LOCK_REGISTRY.acquire(ctx.workspace_id, tid),
    ):
            ctx = _resolve_runtime_context(runtime_context)
            _assert_active_workspace_config(config)
            tid_key = tid or ""
            LIVE_PROGRESS_STORE.clear(tid_key, workspace_id=ctx.workspace_id or None)
            _publish_live_progress(
                config,
                stage="model_execution",
                status="active",
                workspace_id=ctx.workspace_id or None,
            )
            t_invoke = time.perf_counter()
            try:
                result = ctx.graph.invoke(
                    {"messages": [HumanMessage(content=prompt_text)]},
                    config,
                )
            except WorkspaceIsolationError:
                raise
            except KeyboardInterrupt as exc:
                _record_runtime_trace_exception(
                    exc,
                    config,
                    stage="invoke",
                    started_at=t_invoke,
                    runtime_context=ctx,
                )
                err_res = TurnResult(
                    status="error",
                    messages=(),
                    pending_approvals=(),
                    message_count=_checkpoint_message_count(config, fallback_count, runtime_context=ctx),
                    error="Turn interrupted by user.",
                    error_category="user_interrupt",
                )
                _publish_terminal_turn_progress(config, err_res, workspace_id=ctx.workspace_id or None)
                return err_res
            except Exception as exc:  # noqa: BLE001 - service turn boundary: record sanitized error and return structured failure.
                _record_runtime_trace_exception(
                    exc,
                    config,
                    stage="invoke",
                    started_at=t_invoke,
                    runtime_context=ctx,
                )
                err_res = TurnResult(
                    status="error",
                    messages=(),
                    pending_approvals=(),
                    message_count=_checkpoint_message_count(config, fallback_count, runtime_context=ctx),
                    error=format_runtime_error(exc),
                    error_category=(
                        "persistence_error" if isinstance(exc, PersistenceError) else "runtime_error"
                    ),
                )
                _publish_terminal_turn_progress(config, err_res, workspace_id=ctx.workspace_id or None)
                return err_res

            turn_res = _turn_result_from_graph_output(
                result,
                config,
                stage="invoke",
                started_at=t_invoke,
                fallback_count=fallback_count,
                ctx=ctx,
            )
            _publish_terminal_turn_progress(config, turn_res, workspace_id=ctx.workspace_id or None)
            return turn_res


def resume_turn_service(
    config: RunnableConfig,
    *,
    decisions: Any = None,
    resume_interrupted_tools: bool = False,
    runtime_context: RuntimeContext | None = None,
    fallback_count: int = 0,
    record_exception_trace: bool = True,
) -> TurnResult:
    """Resume an interrupted turn explicitly via approval decisions or interrupted-tool continuation."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    if resume_interrupted_tools:
        if decisions is not None:
            raise ValueError(
                "Cannot supply approval decisions when resuming interrupted tool execution."
            )
        graph_input: Any = None
    else:
        if decisions is None:
            raise ValueError(
                "Approval decisions are required unless resume_interrupted_tools=True."
            )
        graph_input = Command(resume=decisions)

    tid = get_thread_id(config) or ""
    with (
        _RUNTIME_LIFECYCLE_GATE.shared(),
        _THREAD_LOCK_REGISTRY.acquire(ctx.workspace_id, tid),
    ):
            ctx = _resolve_runtime_context(runtime_context)
            _assert_active_workspace_config(config)
            t_resume = time.perf_counter()
            try:
                snapshot = ctx.graph.get_state(config)
            except WorkspaceIsolationError:
                raise
            except Exception as exc:  # noqa: BLE001 - service resume boundary: record sanitized error and return structured failure.
                if record_exception_trace:
                    _record_runtime_trace_exception(
                        exc,
                        config,
                        stage="resume",
                        started_at=t_resume,
                        runtime_context=ctx,
                    )
                return TurnResult(
                    status="error",
                    messages=(),
                    pending_approvals=(),
                    message_count=_checkpoint_message_count(config, fallback_count, runtime_context=ctx),
                    error=format_runtime_error(exc),
                    error_category=(
                        "persistence_error" if isinstance(exc, PersistenceError) else "runtime_error"
                    ),
                )

            pending_interrupts = [
                intr
                for t in (getattr(snapshot, "tasks", ()) or ())
                for intr in (getattr(t, "interrupts", ()) or ())
            ]
            next_nodes = tuple(getattr(snapshot, "next", ()) or ())
            if resume_interrupted_tools:
                if pending_interrupts or "tools" not in next_nodes:
                    return TurnResult(
                        status="error",
                        messages=(),
                        pending_approvals=(),
                        message_count=_checkpoint_message_count(
                            config, fallback_count, runtime_context=ctx
                        ),
                        error="No interrupted tool execution to resume for this thread.",
                        error_category="no_interrupted_tools",
                    )
            else:
                if not pending_interrupts:
                    return TurnResult(
                        status="error",
                        messages=(),
                        pending_approvals=(),
                        message_count=_checkpoint_message_count(
                            config, fallback_count, runtime_context=ctx
                        ),
                        error="No pending approval interrupt to resume for this thread.",
                        error_category="no_pending_interrupt",
                    )

            _publish_live_progress(
                config,
                stage="tool_execution",
                status="active",
                workspace_id=ctx.workspace_id or None,
                pending_approval_count=0,
            )
            try:
                result = ctx.graph.invoke(graph_input, config)
            except WorkspaceIsolationError:
                raise
            except KeyboardInterrupt as exc:
                if record_exception_trace:
                    _record_runtime_trace_exception(
                        exc,
                        config,
                        stage="resume",
                        started_at=t_resume,
                        runtime_context=ctx,
                    )
                err_res = TurnResult(
                    status="error",
                    messages=(),
                    pending_approvals=(),
                    message_count=_checkpoint_message_count(config, fallback_count, runtime_context=ctx),
                    error="Turn interrupted by user.",
                    error_category="user_interrupt",
                )
                _publish_terminal_turn_progress(config, err_res, workspace_id=ctx.workspace_id or None)
                return err_res
            except Exception as exc:  # noqa: BLE001 - service resume boundary: record sanitized error and return structured failure.
                if record_exception_trace:
                    _record_runtime_trace_exception(
                        exc,
                        config,
                        stage="resume",
                        started_at=t_resume,
                        runtime_context=ctx,
                    )
                err_res = TurnResult(
                    status="error",
                    messages=(),
                    pending_approvals=(),
                    message_count=_checkpoint_message_count(config, fallback_count, runtime_context=ctx),
                    error=format_runtime_error(exc),
                    error_category=(
                        "persistence_error" if isinstance(exc, PersistenceError) else "runtime_error"
                    ),
                )
                _publish_terminal_turn_progress(config, err_res, workspace_id=ctx.workspace_id or None)
                return err_res

            turn_res = _turn_result_from_graph_output(
                result,
                config,
                stage="resume",
                started_at=t_resume,
                fallback_count=fallback_count,
                ctx=ctx,
            )
            _publish_terminal_turn_progress(config, turn_res, workspace_id=ctx.workspace_id or None)
            return turn_res


def _continue_cli_interrupts(
    turn_res: TurnResult,
    config: RunnableConfig,
    shown: int,
    *,
    ctx: RuntimeContext,
) -> tuple[dict[str, Any] | None, int]:
    """Drive interactive CLI approval prompts until TurnResult completes or errors."""
    while turn_res.status == "interrupted":
        console.print(
            f"[yellow]Awaiting approval for {len(turn_res.pending_approvals)} action(s)...[/]"
        )
        answer = ask_permission([dict(item) for item in turn_res.pending_approvals])
        with console.status("[cyan]Executing approved actions...[/]", spinner="dots"):
            turn_res = resume_turn_service(
                config,
                decisions=answer,
                runtime_context=ctx,
                fallback_count=shown,
            )
        if turn_res.status == "error":
            if turn_res.error_category == "user_interrupt":
                console.print("\n[yellow]Turn interrupted by user.[/]")
            elif turn_res.error_category == "invalid_response":
                console.print(f"[red]Agent error:[/] {escape(turn_res.error or '')}")
            else:
                console.print(f"[red]Resume error:[/] {escape(turn_res.error or '')}")
            return None, turn_res.message_count
        shown = show_messages(list(turn_res.messages), shown)

    if turn_res.status == "error":
        console.print(f"[red]Agent error:[/] {escape(turn_res.error or '')}")
        return None, turn_res.message_count
    return {"messages": list(turn_res.messages)}, shown


def _resume_interrupts(
    result: dict[str, Any],
    config: RunnableConfig,
    shown: int,
    *,
    runtime_context: RuntimeContext | None = None,
) -> tuple[dict[str, Any] | None, int]:
    """Handle HITL permission interrupts cleanly until completion or cancellation."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    if "__interrupt__" not in result:
        raw_msgs = result.get("messages")
        msgs = list(raw_msgs) if isinstance(raw_msgs, list) else []
        return {"messages": msgs}, shown
    approvals = _extract_interrupt_approvals(result.get("__interrupt__"))
    if not approvals:
        console.print("[red]Agent error:[/] Empty permission interrupt payload.")
        return None, shown
    raw_msgs = result.get("messages")
    msgs = (
        tuple(m for m in raw_msgs if isinstance(m, BaseMessage))
        if isinstance(raw_msgs, Sequence) and not isinstance(raw_msgs, (str, bytes))
        else ()
    )
    initial_turn = TurnResult(
        status="interrupted",
        messages=msgs,
        pending_approvals=approvals,
        message_count=len(msgs) if msgs else shown,
    )
    return _continue_cli_interrupts(initial_turn, config, shown, ctx=ctx)


def _inspect_and_recover_session(
    config: RunnableConfig,
    thread_id: str,
    *,
    runtime_context: RuntimeContext | None = None,
) -> int:
    """Inspect persisted checkpoint state on startup and safely handle interrupted turns."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    try:
        snapshot = ctx.graph.get_state(config)
    except WorkspaceIsolationError:
        raise
    except PersistenceError as exc:
        console.print(
            f"[red]{escape(format_runtime_error(exc))}[/]\n"
            "[yellow]Persisted state could not be loaded. Use /clear or restart with a new --thread ID.[/]"
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI startup boundary: keep session usable on unexpected load failure.
        console.print(
            f"[red]Failed to inspect saved session:[/] {escape(_redact_secret_text(str(exc)))}"
        )
        return 0

    values = snapshot.values if isinstance(getattr(snapshot, "values", None), Mapping) else {}
    msgs = values.get("messages")
    if not isinstance(msgs, Sequence) or isinstance(msgs, (str, bytes)) or not msgs:
        return 0

    shown = len(msgs)
    plan = parse_task_plan(values.get("task_plan"))
    plan_note = ""
    if plan is not None and plan.steps:
        proj = project_execution_strategy(plan)
        detail_parts: list[str] = [f"{len(proj.completed_ids)}/{proj.total_steps} step(s) completed"]
        if proj.in_progress_ids:
            detail_parts.append(f"{len(proj.in_progress_ids)} in_progress ({', '.join(proj.in_progress_ids)})")
        if proj.ready_ids:
            detail_parts.append(f"{len(proj.ready_ids)} ready ({', '.join(proj.ready_ids)})")
        if proj.waiting_pending_ids:
            detail_parts.append(f"{len(proj.waiting_pending_ids)} waiting ({', '.join(proj.waiting_pending_ids)})")
        if proj.blocked_ids:
            detail_parts.append(f"{len(proj.blocked_ids)} blocked ({', '.join(proj.blocked_ids)})")
        plan_note = " | Plan: " + ", ".join(detail_parts)
    console.print(
        f"[cyan]Resumed saved thread '{escape(thread_id)}' ({shown} message(s){plan_note}).[/]"
    )

    pending_interrupts = [
        intr
        for t in (getattr(snapshot, "tasks", ()) or ())
        for intr in (getattr(t, "interrupts", ()) or ())
    ]
    if pending_interrupts:
        console.print(
            "[yellow]Found pending tool approval(s) from an interrupted session. "
            "Explicit confirmation is required before executing:[/]"
        )
        try:
            answer = ask_permission(pending_interrupts[0].value)
        except KeyboardInterrupt:
            console.print("\n[yellow]Session recovery interrupted by user.[/]")
            return _checkpoint_message_count(config, shown, runtime_context=ctx)
        with console.status("[cyan]Resuming approved actions...[/]", spinner="dots"):
            turn_res = resume_turn_service(
                config,
                decisions=answer,
                runtime_context=ctx,
                fallback_count=shown,
                record_exception_trace=False,
            )
        if turn_res.status == "error":
            if turn_res.error_category == "user_interrupt":
                console.print("\n[yellow]Session recovery interrupted by user.[/]")
            else:
                console.print(f"[red]Resume error:[/] {escape(turn_res.error or '')}")
            return turn_res.message_count
        shown = show_messages(list(turn_res.messages), shown)
        if turn_res.status == "interrupted":
            _, shown = _continue_cli_interrupts(turn_res, config, shown, ctx=ctx)
        return shown

    next_nodes = tuple(getattr(snapshot, "next", ()) or ())
    if "tools" in next_nodes:
        last_msg = msgs[-1]
        tool_names = [
            str(c.get("name", "tool"))
            for c in (getattr(last_msg, "tool_calls", None) or [])
            if isinstance(c, Mapping)
        ]
        label = ", ".join(tool_names) if tool_names else "pending tool(s)"
        console.print(
            Panel(
                f"Previous session was interrupted before tool execution completed ({escape(label)}).\n"
                "Note: terminal or pytest commands may have already started before interruption.",
                title="Interrupted Tool Execution",
            )
        )
        if _confirm_yes_no("Resume pending tool execution?"):
            with console.status("[cyan]Resuming pending tool execution...[/]", spinner="dots"):
                turn_res = resume_turn_service(
                    config,
                    resume_interrupted_tools=True,
                    runtime_context=ctx,
                    fallback_count=shown,
                    record_exception_trace=False,
                )
            if turn_res.status == "error":
                if turn_res.error_category == "user_interrupt":
                    console.print("\n[yellow]Session recovery interrupted by user.[/]")
                else:
                    console.print(f"[red]Resume error:[/] {escape(turn_res.error or '')}")
                return turn_res.message_count
            shown = show_messages(list(turn_res.messages), shown)
            if turn_res.status == "interrupted":
                _, shown = _continue_cli_interrupts(turn_res, config, shown, ctx=ctx)
        else:
            console.print(
                "[yellow]Pending tool execution was NOT resumed. "
                "Use /clear or start a new --thread ID to discard the interrupted step.[/]"
            )

    return shown


def _run_agent_turn(
    prompt_text: str,
    config: RunnableConfig,
    shown: int,
    *,
    runtime_context: RuntimeContext | None = None,
) -> tuple[dict[str, Any] | None, int]:
    """Invoke the agent graph with loading feedback, HITL interrupts, and safe error recovery."""
    ctx = _resolve_runtime_context(runtime_context)
    _assert_active_workspace_config(config)
    with console.status("[cyan]Thinking...[/]", spinner="dots"):
        turn_res = run_turn_service(
            prompt_text,
            config,
            runtime_context=ctx,
            fallback_count=shown,
        )
    if turn_res.status == "error":
        if turn_res.error_category == "user_interrupt":
            console.print("\n[yellow]Turn interrupted by user.[/]")
        else:
            console.print(f"[red]Agent error:[/] {escape(turn_res.error or '')}")
        return None, turn_res.message_count

    shown = show_messages(list(turn_res.messages), shown)
    if turn_res.status == "interrupted":
        return _continue_cli_interrupts(turn_res, config, shown, ctx=ctx)
    return {"messages": list(turn_res.messages)}, shown


@dataclass(frozen=True)
class CliStartupOptions:
    """Validated startup CLI options."""

    workdir: Path | None
    thread_id: str
    provider: str | None = None
    model: str | None = None


def build_cli_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for workspace, thread, and provider/model selection."""
    parser = argparse.ArgumentParser(
        prog="skyre",
        description="Local AI coding agent scoped strictly to a target workspace directory.",
    )
    parser.add_argument(
        "--workdir",
        dest="workdir",
        metavar="PATH",
        default=None,
        help=(
            "Path to an existing workspace directory to inspect and edit "
            "(defaults to ./my_project with starter files initialized)."
        ),
    )
    parser.add_argument(
        "--thread",
        dest="thread",
        metavar="ID",
        default=None,
        help=(
            "Conversation thread ID for this session "
            "(defaults to a freshly generated safe session ID)."
        ),
    )
    parser.add_argument(
        "--provider",
        dest="provider",
        metavar="NAME",
        default=None,
        help="AI provider to use (gemini, openai, openrouter, anthropic; defaults to gemini).",
    )
    parser.add_argument(
        "--model",
        dest="model",
        metavar="MODEL",
        default=None,
        help="Model name for the selected provider (defaults to the provider's default model).",
    )
    return parser


def parse_cli_options(argv: Sequence[str] | None = None) -> CliStartupOptions:
    """Parse and validate all startup CLI options before agent initialization."""
    parser = build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    validated_workdir: Path | None = None
    if args.workdir is not None:
        try:
            validated_workdir = validate_workspace_path(args.workdir)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))

    if args.thread is not None:
        try:
            validated_thread = validate_thread_id(args.thread)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))
    else:
        validated_thread = generate_default_thread_id()

    if args.provider is not None or args.model is not None:
        try:
            resolve_provider_and_model(args.provider, args.model)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))

    return CliStartupOptions(
        workdir=validated_workdir,
        thread_id=validated_thread,
        provider=args.provider,
        model=args.model,
    )


def parse_cli_args(
    argv: Sequence[str] | None = None,
) -> tuple[Path | None, str]:
    """Parse and validate CLI arguments before agent startup."""
    opts = parse_cli_options(argv)
    return opts.workdir, opts.thread_id


def chat(
    *,
    thread_id: str | None = None,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> None:
    global CURRENT_LANGUAGE
    if CONFIG is None or WORKDIR is None or claude_code is None:
        configure_workspace(None)

    active_thread_id = (
        validate_thread_id(thread_id)
        if thread_id is not None
        else generate_default_thread_id()
    )

    console.print(Panel.fit(
        "Welcome to Skyre!\n"
        f"Provider: {escape(CONFIG.provider)} | Model: {escape(CONFIG.model_name)}\n"
        f"Workspace: {escape(str(WORKDIR))} | Thread: {escape(active_thread_id)}\n"
        "Languages: English (en), Telugu (te), Hindi (hi)\n"
        "Type /help for commands, /voice to speak, /exit to quit (Ctrl+C to interrupt).",
        border_style="cyan",
    ))
    config = build_run_config(thread_id=active_thread_id, recursion_limit=recursion_limit)
    shown = _inspect_and_recover_session(config, active_thread_id)
    tts_enabled = False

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
                help_arg = task[len("/help"):].strip()
                show_help(help_arg or None)
                continue
            if cmd == "/plan":
                show_plan(config)
                continue
            if cmd == "/changes":
                show_changes(config)
                continue
            if cmd == "/rollback":
                rollback_arg = task[len("/rollback"):].strip()
                rollback_file(config, rollback_arg)
                continue
            if cmd == "/report":
                show_report(config)
                continue
            if cmd == "/status":
                show_status(
                    thread_id=active_thread_id,
                    tts_enabled=tts_enabled,
                    recursion_limit=recursion_limit,
                )
                continue
            if cmd == "/diagnostics":
                show_diagnostics(
                    config,
                    tts_enabled=tts_enabled,
                    recursion_limit=recursion_limit,
                )
                continue
            if cmd == "/trace":
                trace_arg = task[len("/trace"):].strip().lower()
                if not trace_arg:
                    show_trace(config, current_turn_only=True)
                elif trace_arg == "all":
                    show_trace(config, current_turn_only=False)
                else:
                    console.print("[yellow]Usage: /trace or /trace all[/]")
                continue
            if cmd == "/clear":
                clear_conversation(active_thread_id)
                shown = 0
                continue
            if cmd == "/provider":
                provider_arg = task[len("/provider"):].strip()
                handle_provider_command(provider_arg, active_thread_id=active_thread_id)
                continue
            if cmd == "/model":
                model_arg = task[len("/model"):].strip()
                handle_model_command(model_arg, active_thread_id=active_thread_id)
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
                except Exception as exc:  # noqa: BLE001 - CLI voice boundary: audio/transcription errors must not crash chat loop.
                    console.print(f"[red]Voice input failed:[/] {escape(_redact_secret_text(str(exc)))}")
                    continue
                finally:
                    cleanup_temp_audio(audio_path)

                if not task:
                    console.print("[yellow]No speech detected.[/]")
                    continue
                console.print(f"[bold]You said:[/] {escape(task)}")
            else:
                close = difflib.get_close_matches(cmd, list(_COMMAND_HELP.keys()), n=1, cutoff=0.55)
                suggestion = f" Did you mean [bold]{escape(close[0])}[/]?" if close else ""
                console.print(
                    f"[yellow]Unknown command:[/] {escape(cmd)}.{suggestion} "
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
                try:
                    speak(final_msg.text, CURRENT_LANGUAGE)
                except KeyboardInterrupt:
                    console.print("\n[yellow]Speech playback interrupted.[/]")
                except Exception as exc:  # noqa: BLE001 - CLI TTS boundary: optional audio playback failure must not crash chat loop.
                    console.print(
                        f"[yellow]TTS unavailable:[/] {escape(_redact_secret_text(str(exc)))}"
                    )


def main(argv: Sequence[str] | None = None) -> int:
    """Validate CLI flags, configure the target workspace, and launch interactive chat."""
    opts = parse_cli_options(argv)
    try:
        configure_workspace(
            opts.workdir,
            provider=opts.provider,
            model_name=opts.model,
        )
    except (ValueError, PersistenceError) as exc:
        print(f"Configuration error: {_redact_secret_text(str(exc))}", file=sys.stderr)
        return 1
    chat(thread_id=opts.thread_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())