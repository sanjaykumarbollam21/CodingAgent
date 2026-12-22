from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import BaseMessage
from rich.markup import escape

from agent.errors import VALID_ERROR_CATEGORIES, redact_and_bound_error_text
from agent.planning import parse_task_plan
from agent.recovery import (
    MAX_INVALID_TOOL_CALL_REPAIRS,
    MAX_TOTAL_TURN_FAILURES,
    compute_turn_anchor,
    sync_turn_failure_state,
)
from agent.tracing import (
    _DOTENV_TOKEN_RE,
    TraceEvent,
    TraceValidationError,
    TurnTraceState,
)
from voice.audio import SUPPORTED_LANGUAGES

MAX_DIAGNOSTIC_RECENT_EVENTS = 12
MAX_DIAGNOSTIC_OUTPUT_CHARS = 4000
MAX_DIAGNOSTIC_ERROR_CATEGORIES = 16
MAX_DIAGNOSTIC_FIELD_CHARS = 240
MAX_PROGRESS_STAGES = 10
MAX_LIVE_PROGRESS_THREADS = 128
DEFAULT_TERMINAL_MODE = "local subprocess (not a security sandbox)"

OperationStage = Literal[
    "idle",
    "planning",
    "model_execution",
    "awaiting_approval",
    "tool_execution",
    "verification",
    "completed",
    "interrupted",
    "failed",
]
OperationStatus = Literal[
    "idle",
    "active",
    "waiting",
    "completed",
    "interrupted",
    "failed",
]

_VERIFICATION_TOOL_NAMES: frozenset[str] = frozenset(
    {"verify_syntax", "run_pytest", "run_pyright", "run_ruff"}
)
_PLANNING_TOOL_NAMES: frozenset[str] = frozenset(
    {"create_plan", "update_plan_step", "get_plan", "clear_plan"}
)


def _sanitize_diag_text(
    raw: Any,
    *,
    max_chars: int = MAX_DIAGNOSTIC_FIELD_CHARS,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Bound, redact, and strip dotenv tokens from untrusted diagnostic text."""
    text = str(raw or "").strip()
    if not text:
        return ""
    text = _DOTENV_TOKEN_RE.sub("[protected-env]", text)
    text = redact_and_bound_error_text(text, redact_fn=redact_fn, max_chars=max_chars)
    collapsed = " ".join(text.split())
    if len(collapsed) > max_chars:
        if max_chars <= 3:
            return collapsed[:max_chars]
        return collapsed[: max_chars - 3].rstrip() + "..."
    return collapsed


def _safe_nonneg_int(raw: Any, *, default: int = 0) -> int:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    return default


def _safe_nonneg_float(raw: Any, *, default: float = 0.0) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        return default
    return round(val, 3)


@dataclass(frozen=True)
class ProcessDiagnostics:
    """Safe, read-only operational process summary without credentials."""

    model_name: str
    workspace_display_name: str
    language_code: str
    language_name: str
    language_native: str
    tts_enabled: bool
    recursion_limit: int
    web_search_enabled: bool
    voice_configured: bool
    terminal_mode: str = DEFAULT_TERMINAL_MODE
    provider: str = "gemini"


@dataclass(frozen=True)
class ThreadDiagnostics:
    """Thread-scoped summary without raw thread IDs or message contents."""

    has_checkpoint: bool
    message_count: int
    always_approval_count: int
    has_task_plan: bool
    plan_total_steps: int
    plan_completed_steps: int
    plan_in_progress_steps: int
    plan_pending_steps: int
    plan_blocked_steps: int
    retained_trace_events: int
    runtime_error_events: int


@dataclass(frozen=True)
class TurnDiagnostics:
    """Current-turn recovery, timing, and bounded event summary."""

    has_turn_anchor: bool
    total_failures: int
    max_failures: int
    recovery_exhausted: bool
    identical_failure_count: int
    denied_signature_count: int
    invalid_tool_call_attempts: int
    max_invalid_repairs: int
    has_pending_repair: bool
    turn_event_count: int
    llm_call_count: int
    llm_duration_ms: float
    last_projected_messages: int | None
    last_projected_chars: int | None
    tool_call_count: int
    tool_failure_count: int
    tool_blocked_count: int
    tool_denied_count: int
    dependency_skip_count: int
    batch_abort_count: int
    tool_duration_ms: float
    error_categories: tuple[tuple[str, int], ...]
    last_error_summary: str
    recent_events: tuple[TraceEvent, ...]


@dataclass(frozen=True)
class AgentDiagnosticsReport:
    """Complete read-only diagnostics report across process, thread, and active turn."""

    process: ProcessDiagnostics
    thread: ThreadDiagnostics
    turn: TurnDiagnostics


@dataclass(frozen=True)
class OperationProgress:
    """Bounded operation-stage summary derived from existing diagnostics and checkpoint state."""

    stage: OperationStage
    status: OperationStatus
    last_event_type: str | None = None
    last_tool_name: str | None = None
    pending_approval_count: int = 0
    plan_completed_steps: int = 0
    plan_total_steps: int = 0
    llm_call_count: int = 0
    tool_call_count: int = 0
    verification_checks_run: int = 0
    error_summary: str = ""
    recent_stages: tuple[OperationStage, ...] = ()


def _event_to_stage(ev: TraceEvent) -> OperationStage | None:
    if ev.event_type == "approval_requested":
        return "awaiting_approval"
    if ev.event_type in {"llm_error", "turn_runtime_error", "recovery_stopped"} or ev.outcome in {
        "error",
        "stopped",
    }:
        return "failed"
    if ev.event_type == "llm_call":
        return "model_execution"
    if ev.event_type in {"tool_executed", "approval_decision", "tool_blocked"}:
        if ev.tool_name in _VERIFICATION_TOOL_NAMES:
            return "verification"
        if ev.tool_name in _PLANNING_TOOL_NAMES:
            return "planning"
        return "tool_execution"
    return None


def derive_operation_progress(
    diagnostics: AgentDiagnosticsReport,
    *,
    pending_approval_count: int = 0,
    next_nodes: Sequence[str] = (),
    last_message_is_final_ai: bool = False,
    redact_fn: Callable[[str], str] | None = None,
) -> OperationProgress:
    """Derive factual operation stage and bounded progress history without fabricating metrics."""
    th = diagnostics.thread
    tu = diagnostics.turn
    events = tu.recent_events
    last_ev = events[-1] if events else None
    pending_count = _safe_nonneg_int(pending_approval_count)
    next_set = {str(n) for n in next_nodes if str(n).strip()}
    ver_checks = sum(
        1
        for ev in events
        if ev.event_type == "tool_executed" and ev.tool_name in _VERIFICATION_TOOL_NAMES
    )

    if pending_count > 0 or ("human_review" in next_set or "prepare_review" in next_set):
        stage: OperationStage = "awaiting_approval"
        status: OperationStatus = "waiting"
    elif next_set:
        stage = "interrupted"
        status = "interrupted"
    elif not th.has_checkpoint and tu.turn_event_count == 0 and th.runtime_error_events == 0:
        stage = "idle"
        status = "idle"
    elif (
        tu.recovery_exhausted
        or (
            last_ev is not None
            and (
                last_ev.outcome in {"error", "stopped"}
                or last_ev.event_type in {"turn_runtime_error", "recovery_stopped"}
            )
            and not last_message_is_final_ai
        )
        or (th.runtime_error_events > 0 and not last_message_is_final_ai and last_ev is None)
    ):
        stage = "failed"
        status = "failed"
    elif last_message_is_final_ai:
        stage = "completed"
        status = "completed"
    elif last_ev is not None:
        mapped = _event_to_stage(last_ev)
        if mapped == "awaiting_approval":
            stage, status = "awaiting_approval", "waiting"
        elif mapped == "failed":
            stage, status = "failed", "failed"
        elif mapped is not None:
            stage, status = mapped, "active"
        else:
            stage, status = ("completed", "completed") if th.has_checkpoint else ("idle", "idle")
    elif th.has_checkpoint:
        stage, status = (
            ("planning", "active")
            if (th.has_task_plan and th.plan_completed_steps < th.plan_total_steps and th.message_count == 0)
            else ("completed", "completed")
        )
    else:
        stage, status = "idle", "idle"

    stages: list[OperationStage] = []
    for ev in events:
        ev_stage = _event_to_stage(ev)
        if ev_stage is not None and (not stages or stages[-1] != ev_stage):
            stages.append(ev_stage)
    if stage != "idle" and (not stages or stages[-1] != stage):
        stages.append(stage)
    bounded_stages = tuple(stages[-MAX_PROGRESS_STAGES:])

    err_summary = (
        _sanitize_diag_text(tu.last_error_summary, redact_fn=redact_fn)
        if tu.last_error_summary
        else ""
    )
    return OperationProgress(
        stage=stage,
        status=status,
        last_event_type=last_ev.event_type if last_ev is not None else None,
        last_tool_name=last_ev.tool_name if last_ev is not None else None,
        pending_approval_count=pending_count,
        plan_completed_steps=th.plan_completed_steps,
        plan_total_steps=th.plan_total_steps,
        llm_call_count=tu.llm_call_count,
        tool_call_count=tu.tool_call_count,
        verification_checks_run=ver_checks,
        error_summary=err_summary,
        recent_stages=bounded_stages,
    )


def format_operation_progress(progress: OperationProgress) -> str:
    """Format OperationProgress into a concise, secret-free summary line."""
    parts = [f"stage={progress.stage}", f"status={progress.status}"]
    if progress.pending_approval_count > 0:
        parts.append(f"pending_approvals={progress.pending_approval_count}")
    if progress.plan_total_steps > 0:
        parts.append(f"plan={progress.plan_completed_steps}/{progress.plan_total_steps}")
    if progress.last_tool_name:
        parts.append(f"last_tool={progress.last_tool_name}")
    return ", ".join(parts)


class LiveProgressStore:
    """Thread-safe, workspace-isolated, bounded store for live OperationProgress snapshots."""

    def __init__(self, max_threads: int = MAX_LIVE_PROGRESS_THREADS) -> None:
        self._lock = threading.Lock()
        self._max_threads = max(1, max_threads)
        self._entries: OrderedDict[tuple[str, str], OperationProgress] = OrderedDict()

    @staticmethod
    def _key(thread_id: str, workspace_id: str | None) -> tuple[str, str]:
        return (workspace_id or "", thread_id)

    def get(
        self,
        thread_id: str,
        *,
        workspace_id: str | None = None,
    ) -> OperationProgress | None:
        with self._lock:
            return self._entries.get(self._key(thread_id, workspace_id))

    def set(
        self,
        thread_id: str,
        progress: OperationProgress,
        *,
        workspace_id: str | None = None,
    ) -> None:
        key = self._key(thread_id, workspace_id)
        with self._lock:
            self._entries[key] = progress
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_threads:
                self._entries.popitem(last=False)

    def record_stage(
        self,
        thread_id: str,
        *,
        stage: OperationStage,
        status: OperationStatus,
        workspace_id: str | None = None,
        last_event_type: str | None = None,
        last_tool_name: str | None = None,
        pending_approval_count: int = 0,
        plan_completed_steps: int | None = None,
        plan_total_steps: int | None = None,
        increment_llm_calls: int = 0,
        increment_tool_calls: int = 0,
        increment_verification_checks: int = 0,
        error_summary: str | None = None,
        redact_fn: Callable[[str], str] | None = None,
    ) -> OperationProgress:
        key = self._key(thread_id, workspace_id)
        with self._lock:
            prev = self._entries.get(key)
            stages = list(prev.recent_stages) if prev is not None else []
            if stage != "idle" and (not stages or stages[-1] != stage):
                stages.append(stage)
            bounded_stages = tuple(stages[-MAX_PROGRESS_STAGES:])

            prev_llm = prev.llm_call_count if prev is not None else 0
            prev_tool = prev.tool_call_count if prev is not None else 0
            prev_ver = prev.verification_checks_run if prev is not None else 0
            prev_plan_done = prev.plan_completed_steps if prev is not None else 0
            prev_plan_total = prev.plan_total_steps if prev is not None else 0
            prev_ev = prev.last_event_type if prev is not None else None
            prev_tool_name = prev.last_tool_name if prev is not None else None
            prev_err = prev.error_summary if prev is not None else ""

            if error_summary is not None:
                cleaned_err = _sanitize_diag_text(error_summary, redact_fn=redact_fn) if error_summary else ""
            else:
                cleaned_err = prev_err

            updated = OperationProgress(
                stage=stage,
                status=status,
                last_event_type=last_event_type if last_event_type is not None else prev_ev,
                last_tool_name=last_tool_name if last_tool_name is not None else prev_tool_name,
                pending_approval_count=max(0, pending_approval_count),
                plan_completed_steps=(
                    max(0, plan_completed_steps) if plan_completed_steps is not None else prev_plan_done
                ),
                plan_total_steps=(
                    max(0, plan_total_steps) if plan_total_steps is not None else prev_plan_total
                ),
                llm_call_count=max(0, prev_llm + increment_llm_calls),
                tool_call_count=max(0, prev_tool + increment_tool_calls),
                verification_checks_run=max(0, prev_ver + increment_verification_checks),
                error_summary=cleaned_err,
                recent_stages=bounded_stages,
            )
            self._entries[key] = updated
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_threads:
                self._entries.popitem(last=False)
            return updated

    def clear(self, thread_id: str, *, workspace_id: str | None = None) -> None:
        with self._lock:
            self._entries.pop(self._key(thread_id, workspace_id), None)

    def clear_all(self) -> None:
        with self._lock:
            self._entries.clear()


def build_process_diagnostics(
    *,
    model_name: str,
    workdir: Path | str,
    current_language: str = "en",
    supported_languages: Mapping[str, Mapping[str, str]] = SUPPORTED_LANGUAGES,
    tts_enabled: bool = True,
    recursion_limit: int = 25,
    web_search_enabled: bool = False,
    voice_configured: bool = False,
    terminal_mode: str = DEFAULT_TERMINAL_MODE,
    provider: str = "gemini",
    redact_fn: Callable[[str], str] | None = None,
) -> ProcessDiagnostics:
    """Build sanitized ProcessDiagnostics shared by /status and /diagnostics."""
    lang_code = current_language if current_language in supported_languages else "en"
    lang_info = supported_languages.get(lang_code, {"name": "English", "native": "English"})

    ws_path = Path(workdir) if isinstance(workdir, (str, Path)) else Path(".")
    raw_ws_name = ws_path.name or str(ws_path) or "workspace"
    ws_display = _sanitize_diag_text(raw_ws_name, max_chars=80, redact_fn=redact_fn) or "workspace"

    rec_limit = _safe_nonneg_int(recursion_limit, default=25)
    rec_limit = max(rec_limit, 1)

    return ProcessDiagnostics(
        model_name=_sanitize_diag_text(model_name, max_chars=120, redact_fn=redact_fn) or "<unknown>",
        workspace_display_name=ws_display,
        language_code=lang_code,
        language_name=_sanitize_diag_text(lang_info.get("name", "English"), max_chars=40) or "English",
        language_native=_sanitize_diag_text(lang_info.get("native", "English"), max_chars=40) or "English",
        tts_enabled=bool(tts_enabled),
        recursion_limit=rec_limit,
        web_search_enabled=bool(web_search_enabled),
        voice_configured=bool(voice_configured),
        terminal_mode=_sanitize_diag_text(terminal_mode, max_chars=120) or DEFAULT_TERMINAL_MODE,
        provider=_sanitize_diag_text(provider, max_chars=40, redact_fn=redact_fn) or "gemini",
    )


def format_process_status(
    process: ProcessDiagnostics,
    *,
    workspace_path: Path | str,
    thread_id: str,
) -> str:
    """Render the exact Rich-escaped body for /status using ProcessDiagnostics."""
    tts_state = "enabled" if process.tts_enabled else "muted"
    web_state = "enabled" if process.web_search_enabled else "disabled (missing TAVILY_API_KEY)"
    voice_state = "configured" if process.voice_configured else "not configured (missing ASSEMBLYAI_API_KEY)"
    return (
        f"[bold]Provider:[/] {escape(process.provider)}\n"
        f"[bold]Model:[/] {escape(process.model_name)}\n"
        f"[bold]Workspace:[/] {escape(str(workspace_path))}\n"
        f"[bold]Thread ID:[/] {escape(str(thread_id))}\n"
        f"[bold]Recursion limit:[/] {process.recursion_limit}\n"
        f"[bold]Language:[/] {escape(process.language_name)} ({escape(process.language_native)}) "
        f"{escape(f'[{process.language_code}]')}\n"
        f"[bold]TTS:[/] {tts_state}\n"
        f"[bold]Web search:[/] {web_state}\n"
        f"[bold]Voice STT:[/] {voice_state}\n"
        f"[bold]Terminal mode:[/] {escape(process.terminal_mode)}"
    )


def _revalidate_trace_events(
    raw_events: Sequence[Any] | None,
    *,
    redact_fn: Callable[[str], str] | None = None,
) -> list[TraceEvent]:
    """Validate and re-sanitize serialized or in-memory trace events as untrusted input."""
    if not isinstance(raw_events, Sequence) or isinstance(raw_events, (str, bytes)):
        return []
    validated: list[TraceEvent] = []
    for item in raw_events:
        try:
            raw_dict = item.to_dict() if isinstance(item, TraceEvent) else item
            ev = TraceEvent.from_dict(raw_dict, redact_fn=redact_fn)
        except TraceValidationError:
            continue
        validated.append(ev)
    return validated


def collect_agent_diagnostics(
    *,
    process: ProcessDiagnostics,
    has_checkpoint: bool = False,
    messages: Sequence[Any] | None = None,
    raw_task_plan: Any = None,
    raw_failure_state: Any = None,
    raw_trace_state: Any = None,
    runtime_events: Sequence[Any] | None = None,
    always_approval_count: int = 0,
    redact_fn: Callable[[str], str] | None = None,
) -> AgentDiagnosticsReport:
    """Safely aggregate read-only diagnostics from checkpointed and runtime sources."""
    safe_messages: list[BaseMessage] = []
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
        safe_messages = [m for m in messages if isinstance(m, BaseMessage)]

    plan = parse_task_plan(raw_task_plan if isinstance(raw_task_plan, Mapping) else None)
    plan_total = len(plan.steps) if plan is not None else 0
    plan_completed = sum(1 for s in plan.steps if s.status == "completed") if plan is not None else 0
    plan_in_progress = sum(1 for s in plan.steps if s.status == "in_progress") if plan is not None else 0
    plan_pending = sum(1 for s in plan.steps if s.status == "pending") if plan is not None else 0
    plan_blocked = sum(1 for s in plan.steps if s.status == "blocked") if plan is not None else 0

    if safe_messages:
        latest_anchor = compute_turn_anchor(safe_messages)
    elif isinstance(raw_trace_state, Mapping):
        raw_anc = raw_trace_state.get("turn_anchor")
        latest_anchor = raw_anc.strip() if isinstance(raw_anc, str) and raw_anc.strip() else "no-human"
    else:
        latest_anchor = "no-human"

    failure_state = sync_turn_failure_state(raw_failure_state, safe_messages)
    trace_state = TurnTraceState.from_dict(raw_trace_state, expected_anchor=latest_anchor)

    safe_ckpt_events = _revalidate_trace_events(trace_state.events, redact_fn=redact_fn)
    safe_rt_events = _revalidate_trace_events(runtime_events, redact_fn=redact_fn)

    current_ckpt = [e for e in safe_ckpt_events if e.turn_anchor == latest_anchor]
    current_rt = [e for e in safe_rt_events if e.turn_anchor == latest_anchor]
    combined_turn_events = [*current_ckpt, *current_rt]

    llm_calls = 0
    llm_duration = 0.0
    last_proj_msgs: int | None = None
    last_proj_chars: int | None = None
    tool_calls = 0
    tool_failures = 0
    tool_blocked = 0
    tool_denied = 0
    dependency_skips = 0
    batch_aborts = 0
    tool_duration = 0.0
    cat_counts: dict[str, int] = {}
    last_error_summary = ""

    for ev in combined_turn_events:
        if ev.event_type == "llm_call":
            llm_calls += 1
            llm_duration += _safe_nonneg_float(ev.duration_ms)
            if isinstance(ev.metrics, Mapping):
                pm = ev.metrics.get("projected_messages")
                pc = ev.metrics.get("projected_chars")
                if isinstance(pm, int) and not isinstance(pm, bool) and pm >= 0:
                    last_proj_msgs = pm
                if isinstance(pc, int) and not isinstance(pc, bool) and pc >= 0:
                    last_proj_chars = pc
        elif ev.event_type == "tool_executed":
            tool_calls += 1
            tool_duration += _safe_nonneg_float(ev.duration_ms)
            if ev.outcome == "error":
                tool_failures += 1
        elif ev.event_type == "tool_validated_invalid" or ev.event_type == "tool_conflict":
            tool_failures += 1
        elif ev.event_type == "tool_blocked":
            if ev.outcome == "denied" or ev.error_category == "permission_denied":
                tool_denied += 1
            else:
                tool_blocked += 1
        elif ev.event_type == "dependency_skipped":
            dependency_skips += 1
        elif ev.event_type == "batch_aborted":
            batch_aborts += 1

        if ev.error_category and ev.error_category in VALID_ERROR_CATEGORIES:
            cat_counts[ev.error_category] = cat_counts.get(ev.error_category, 0) + 1

        if ev.outcome in {"error", "blocked", "stopped"} or ev.event_type in {"llm_error", "turn_runtime_error"}:
            cleaned_sum = _sanitize_diag_text(ev.summary, redact_fn=redact_fn)
            if cleaned_sum:
                last_error_summary = cleaned_sum

    sorted_cats = sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_DIAGNOSTIC_ERROR_CATEGORIES]

    thread_diag = ThreadDiagnostics(
        has_checkpoint=bool(has_checkpoint or safe_messages or plan is not None or safe_ckpt_events),
        message_count=len(safe_messages),
        always_approval_count=_safe_nonneg_int(always_approval_count),
        has_task_plan=(plan is not None),
        plan_total_steps=plan_total,
        plan_completed_steps=plan_completed,
        plan_in_progress_steps=plan_in_progress,
        plan_pending_steps=plan_pending,
        plan_blocked_steps=plan_blocked,
        retained_trace_events=len(safe_ckpt_events),
        runtime_error_events=len(safe_rt_events),
    )

    turn_diag = TurnDiagnostics(
        has_turn_anchor=(latest_anchor != "no-human"),
        total_failures=_safe_nonneg_int(failure_state.total_turn_failures),
        max_failures=MAX_TOTAL_TURN_FAILURES,
        recovery_exhausted=bool(failure_state.recovery_exhausted),
        identical_failure_count=len(failure_state.identical_failures),
        denied_signature_count=len(failure_state.denied_signatures),
        invalid_tool_call_attempts=_safe_nonneg_int(failure_state.invalid_tool_call_attempts),
        max_invalid_repairs=MAX_INVALID_TOOL_CALL_REPAIRS,
        has_pending_repair=bool(failure_state.pending_repair_feedback),
        turn_event_count=len(combined_turn_events),
        llm_call_count=llm_calls,
        llm_duration_ms=round(llm_duration, 3),
        last_projected_messages=last_proj_msgs,
        last_projected_chars=last_proj_chars,
        tool_call_count=tool_calls,
        tool_failure_count=tool_failures,
        tool_blocked_count=tool_blocked,
        tool_denied_count=tool_denied,
        dependency_skip_count=dependency_skips,
        batch_abort_count=batch_aborts,
        tool_duration_ms=round(tool_duration, 3),
        error_categories=tuple(sorted_cats),
        last_error_summary=last_error_summary,
        recent_events=tuple(combined_turn_events[-MAX_DIAGNOSTIC_RECENT_EVENTS:]),
    )

    return AgentDiagnosticsReport(
        process=process,
        thread=thread_diag,
        turn=turn_diag,
    )


def _format_event_line(ev: TraceEvent, index: int) -> str:
    """Format one TraceEvent without exposing thread_id or raw turn anchors."""
    parts = [f"  {index}. {ev.event_type}", f"outcome={ev.outcome}"]
    if ev.tool_name:
        parts.append(f"tool={ev.tool_name}")
    if ev.error_category:
        parts.append(f"cat={ev.error_category}")
    if ev.decision:
        parts.append(f"decision={ev.decision}")
    if ev.duration_ms is not None:
        parts.append(f"{ev.duration_ms:.1f}ms")
    header = " ".join(parts)
    if ev.summary:
        return f"{header}: {ev.summary}"
    return header


def format_agent_diagnostics(
    report: AgentDiagnosticsReport,
    *,
    max_events: int = MAX_DIAGNOSTIC_RECENT_EVENTS,
    max_chars: int = MAX_DIAGNOSTIC_OUTPUT_CHARS,
) -> str:
    """Format AgentDiagnosticsReport into strictly bounded diagnostic sections."""
    cap_chars = max(120, min(max_chars, MAX_DIAGNOSTIC_OUTPUT_CHARS))
    cap_events = max(0, min(max_events, MAX_DIAGNOSTIC_RECENT_EVENTS))

    p = report.process
    th = report.thread
    tu = report.turn
    progress = derive_operation_progress(report)

    plan_summary = (
        f"active ({th.plan_completed_steps}/{th.plan_total_steps} completed, "
        f"{th.plan_in_progress_steps} in_progress, {th.plan_pending_steps} pending, "
        f"{th.plan_blocked_steps} blocked)"
        if th.has_task_plan
        else "none"
    )
    proj_summary = (
        f"{tu.last_projected_messages} msgs / ~{tu.last_projected_chars} chars"
        if tu.last_projected_messages is not None and tu.last_projected_chars is not None
        else "n/a"
    )
    cats_summary = (
        ", ".join(f"{cat}={cnt}" for cat, cnt in tu.error_categories)
        if tu.error_categories
        else "none"
    )

    base_lines = [
        "Process:",
        f"  Provider: {p.provider}",
        f"  Model: {p.model_name}",
        f"  Workspace: {p.workspace_display_name}",
        f"  Language: {p.language_name} ({p.language_native}) [{p.language_code}]",
        f"  TTS: {'enabled' if p.tts_enabled else 'muted'}",
        f"  Recursion limit: {p.recursion_limit}",
        f"  Web search: {'enabled' if p.web_search_enabled else 'disabled'}",
        f"  Voice STT: {'configured' if p.voice_configured else 'not configured'}",
        f"  Terminal mode: {p.terminal_mode}",
        "Thread:",
        f"  Checkpoint active: {'yes' if th.has_checkpoint else 'no'}",
        f"  Messages: {th.message_count}",
        f"  Always-approval rules: {th.always_approval_count}",
        f"  Task plan: {plan_summary}",
        f"  Retained trace events: {th.retained_trace_events}",
        f"  Runtime error events: {th.runtime_error_events}",
        "Current Turn:",
        f"  Progress: {format_operation_progress(progress)}",
        f"  Active turn anchor: {'yes' if tu.has_turn_anchor else 'no'}",
        f"  Failures: {tu.total_failures}/{tu.max_failures} (exhausted={'yes' if tu.recovery_exhausted else 'no'})",
        f"  Tracked signatures: failures={tu.identical_failure_count}, denials={tu.denied_signature_count}",
        f"  Invalid-call repairs: {tu.invalid_tool_call_attempts}/{tu.max_invalid_repairs} (pending={'yes' if tu.has_pending_repair else 'no'})",
        f"  LLM calls: {tu.llm_call_count} ({tu.llm_duration_ms:.1f}ms total; last prompt: {proj_summary})",
        (
            f"  Tools: calls={tu.tool_call_count}, failures={tu.tool_failure_count}, "
            f"blocked={tu.tool_blocked_count}, denied={tu.tool_denied_count}, "
            f"dep_skips={tu.dependency_skip_count}, batch_aborts={tu.batch_abort_count} "
            f"({tu.tool_duration_ms:.1f}ms total)"
        ),
        f"  Error categories: {cats_summary}",
        f"  Last error: {tu.last_error_summary or 'none'}",
        "Recent Events:",
    ]

    recent = list(tu.recent_events[-cap_events:]) if cap_events > 0 else []
    if not recent:
        rendered = "\n".join([*base_lines, "  No execution trace events recorded."])
        return rendered[: cap_chars - 3].rstrip() + "..." if len(rendered) > cap_chars else rendered

    event_lines = [_format_event_line(ev, idx) for idx, ev in enumerate(recent, start=1)]
    # Trim oldest events cleanly until the full report fits within cap_chars.
    while event_lines:
        candidate = "\n".join([*base_lines, *event_lines])
        if len(candidate) <= cap_chars:
            return candidate
        event_lines.pop(0)

    fallback = "\n".join([*base_lines, "  (recent events omitted to fit diagnostic output budget)"])
    if len(fallback) > cap_chars:
        return fallback[: cap_chars - 3].rstrip() + "..."
    return fallback
