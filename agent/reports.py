from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from agent.changes import TurnChangeState
from agent.errors import redact_and_bound_error_text
from agent.tracing import TraceEvent, TraceValidationError

MAX_REPORT_OUTPUT_CHARS = 4000
MAX_REPORT_LIST_ITEMS = 15
MAX_REPORT_ITEM_CHARS = 180

_DOTENV_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])\.env(?:\.[A-Za-z0-9_.\-]+)*(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_VERIFY_HEADER_RE = re.compile(
    r"^Verification Check:\s*(.+?)\s*\|\s*Kind:\s*([a-z_]+)\s*\|\s*Outcome:\s*([a-z_]+)\s*$",
    re.MULTILINE,
)
_VERIFY_SUMMARY_RE = re.compile(r"^Summary:\s*(.+)$", re.MULTILINE)
_VERIFY_INTERPRETATION_RE = re.compile(r"^Interpretation:\s*(.+)$", re.MULTILINE)
_ERROR_PREFIX_RE = re.compile(r"^Error\s+\[([a-z_]+)\]:\s*(.*)$", re.IGNORECASE)


def _sanitize_report_text(
    raw: Any,
    *,
    max_chars: int = MAX_REPORT_ITEM_CHARS,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    text = str(raw or "").replace("\r\n", "\n")
    text = _DOTENV_TOKEN_RE.sub("[protected-env]", text)
    return redact_and_bound_error_text(text, redact_fn=redact_fn, max_chars=max_chars)


@dataclass(frozen=True)
class VerificationRecord:
    """Bounded summary of one verification tool execution in the current turn."""

    tool_name: str
    kind: str
    label: str
    outcome: str
    summary: str = ""


@dataclass(frozen=True)
class ExecutionReport:
    """Structured current-turn execution report derived from recorded state."""

    thread_id: str | None
    turn_anchor: str
    files_created: tuple[str, ...] = ()
    files_modified: tuple[str, ...] = ()
    files_unchanged: tuple[str, ...] = ()
    files_rolled_back: tuple[str, ...] = ()
    tools_succeeded: int = 0
    tools_failed: int = 0
    tools_denied: int = 0
    tools_skipped: int = 0
    verification_runs: tuple[VerificationRecord, ...] = ()
    failure_notes: tuple[str, ...] = ()
    untracked_exec_tools: tuple[str, ...] = ()

    @property
    def has_activity(self) -> bool:
        return bool(
            self.files_created
            or self.files_modified
            or self.files_unchanged
            or self.files_rolled_back
            or self.tools_succeeded
            or self.tools_failed
            or self.tools_denied
            or self.tools_skipped
            or self.verification_runs
            or self.failure_notes
            or self.untracked_exec_tools
        )


def _extract_current_turn_messages(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    last_human_idx = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = idx
    if last_human_idx >= 0:
        return list(messages[last_human_idx + 1 :])
    return list(messages)


def _parse_verification_tool_message(
    msg: ToolMessage,
    *,
    redact_fn: Callable[[str], str] | None = None,
) -> VerificationRecord:
    tool_name = str(getattr(msg, "name", "") or "verification")
    content = str(msg.content or "").replace("\r\n", "\n").strip()

    header_match = _VERIFY_HEADER_RE.search(content)
    summary_match = _VERIFY_SUMMARY_RE.search(content)
    interp_match = _VERIFY_INTERPRETATION_RE.search(content)
    if header_match:
        label = _sanitize_report_text(header_match.group(1), redact_fn=redact_fn)
        kind = header_match.group(2).strip()
        outcome = header_match.group(3).strip()
        summary = (
            _sanitize_report_text(summary_match.group(1), redact_fn=redact_fn)
            if summary_match
            else ""
        )
        if interp_match:
            interp_text = _sanitize_report_text(interp_match.group(1), redact_fn=redact_fn)
            summary = f"{summary} ({interp_text})" if summary else interp_text
        return VerificationRecord(
            tool_name=tool_name,
            kind=kind,
            label=label,
            outcome=outcome,
            summary=summary,
        )

    _TOOL_KIND_MAP = {
        "run_pytest": "pytest",
        "run_pyright": "pyright",
        "run_ruff": "ruff",
        "verify_syntax": "syntax",
    }
    fallback_kind = _TOOL_KIND_MAP.get(tool_name, "syntax")

    first_line = next((ln.strip() for ln in content.splitlines() if ln.strip()), "")
    err_match = _ERROR_PREFIX_RE.match(first_line)
    if err_match:
        cat = err_match.group(1).strip().lower()
        detail = _sanitize_report_text(err_match.group(2) or first_line, redact_fn=redact_fn)
        return VerificationRecord(
            tool_name=tool_name,
            kind=fallback_kind,
            label=tool_name,
            outcome=cat,
            summary=detail,
        )

    return VerificationRecord(
        tool_name=tool_name,
        kind=fallback_kind,
        label=tool_name,
        outcome="error" if getattr(msg, "status", None) == "error" else "unknown",
        summary=_sanitize_report_text(first_line, redact_fn=redact_fn),
    )


def build_execution_report(
    *,
    thread_id: str | None,
    change_state: TurnChangeState,
    trace_events: Sequence[TraceEvent | Mapping[str, Any]],
    messages: Sequence[BaseMessage],
    redact_fn: Callable[[str], str] | None = None,
) -> ExecutionReport:
    """Build a bounded, evidence-based current-turn ExecutionReport."""
    created: list[str] = []
    modified: list[str] = []
    unchanged: list[str] = []
    rolled_back: list[str] = []
    for rec in change_state.changes:
        safe_path = _sanitize_report_text(rec.rel_path, redact_fn=redact_fn)
        if rec.operation == "created":
            created.append(safe_path)
        elif rec.operation == "modified":
            modified.append(safe_path)
        elif rec.operation == "unchanged":
            unchanged.append(safe_path)
        elif rec.operation == "rolled_back":
            rolled_back.append(safe_path)

    tools_succeeded = 0
    tools_failed = 0
    tools_skipped = 0
    denied_keys: set[tuple[str, str]] = set()
    failure_notes: list[str] = []

    for raw_ev in trace_events:
        try:
            ev = (
                raw_ev
                if isinstance(raw_ev, TraceEvent)
                else TraceEvent.from_dict(raw_ev, redact_fn=redact_fn)
            )
        except TraceValidationError:
            continue

        if ev.event_type == "tool_executed":
            if ev.outcome == "ok":
                tools_succeeded += 1
            else:
                tools_failed += 1
                note = ev.summary or f"Tool '{ev.tool_name or 'tool'}' failed."
                failure_notes.append(_sanitize_report_text(note, redact_fn=redact_fn))
        elif ev.event_type in {"tool_validated_invalid", "tool_conflict"}:
            tools_failed += 1
            note = ev.summary or f"Tool '{ev.tool_name or 'tool'}' failed validation."
            failure_notes.append(_sanitize_report_text(note, redact_fn=redact_fn))
        elif ev.event_type == "approval_decision" and ev.outcome == "denied":
            denied_keys.add((ev.tool_call_id or ev.event_id, ev.tool_name or ""))
        elif ev.event_type == "tool_blocked":
            if ev.outcome == "denied" or ev.error_category == "permission_denied":
                denied_keys.add((ev.tool_call_id or ev.event_id, ev.tool_name or ""))
            else:
                tools_skipped += 1
        elif ev.event_type in {"dependency_skipped", "batch_aborted"}:
            tools_skipped += 1
        elif ev.event_type in {"llm_error", "turn_runtime_error", "recovery_stopped"}:
            note = ev.summary or f"{ev.event_type} ({ev.outcome})"
            failure_notes.append(_sanitize_report_text(note, redact_fn=redact_fn))

    verification_runs: list[VerificationRecord] = []
    for msg in _extract_current_turn_messages(messages):
        if isinstance(msg, ToolMessage) and getattr(msg, "name", None) in {
            "run_pytest",
            "run_pyright",
            "run_ruff",
            "verify_syntax",
        }:
            vrec = _parse_verification_tool_message(msg, redact_fn=redact_fn)
            verification_runs.append(vrec)
            if vrec.outcome != "passed":
                vnote = f"Verification {vrec.kind} ({vrec.outcome}): {vrec.summary or vrec.label}"
                safe_vnote = _sanitize_report_text(vnote, redact_fn=redact_fn)
                if safe_vnote not in failure_notes:
                    failure_notes.append(safe_vnote)

    return ExecutionReport(
        thread_id=(thread_id.strip()[:128] if isinstance(thread_id, str) and thread_id.strip() else None),
        turn_anchor=change_state.turn_anchor,
        files_created=tuple(created),
        files_modified=tuple(modified),
        files_unchanged=tuple(unchanged),
        files_rolled_back=tuple(rolled_back),
        tools_succeeded=tools_succeeded,
        tools_failed=tools_failed,
        tools_denied=len(denied_keys),
        tools_skipped=tools_skipped,
        verification_runs=tuple(verification_runs),
        failure_notes=tuple(failure_notes[:MAX_REPORT_LIST_ITEMS]),
        untracked_exec_tools=change_state.untracked_exec_tools,
    )


def format_execution_report(
    report: ExecutionReport,
    *,
    max_chars: int = MAX_REPORT_OUTPUT_CHARS,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Format an ExecutionReport into bounded, readable, secret-safe CLI text."""
    if not report.has_activity:
        return "No reportable execution activity recorded for the current turn."

    header_parts: list[str] = []
    if report.thread_id:
        header_parts.append(f"Thread: {report.thread_id}")
    if report.turn_anchor and report.turn_anchor != "no-human":
        header_parts.append(f"Turn: {report.turn_anchor}")

    lines: list[str] = ["Execution Report" + (f" ({' | '.join(header_parts)})" if header_parts else "")]

    file_parts: list[str] = []
    if report.files_modified:
        file_parts.append(f"{len(report.files_modified)} modified ({', '.join(report.files_modified[:5])})")
    if report.files_created:
        file_parts.append(f"{len(report.files_created)} created ({', '.join(report.files_created[:5])})")
    if report.files_unchanged:
        file_parts.append(f"{len(report.files_unchanged)} unchanged ({', '.join(report.files_unchanged[:5])})")
    if report.files_rolled_back:
        file_parts.append(f"{len(report.files_rolled_back)} rolled back ({', '.join(report.files_rolled_back[:5])})")
    lines.append("- Files: " + (", ".join(file_parts) if file_parts else "none"))

    tool_parts = [
        f"{report.tools_succeeded} successful",
        f"{report.tools_failed} failed",
        f"{report.tools_denied} denied",
    ]
    if report.tools_skipped:
        tool_parts.append(f"{report.tools_skipped} skipped/blocked")
    lines.append("- Tools: " + ", ".join(tool_parts))

    if report.verification_runs:
        ver_parts = [
            f"{v.kind} {v.outcome}" + (f" ({v.summary})" if v.summary else "")
            for v in report.verification_runs[-5:]
        ]
        lines.append("- Verification: " + "; ".join(ver_parts))
    else:
        lines.append("- Verification: none")

    if report.failure_notes:
        lines.append("- Failures:")
        for note in report.failure_notes[:MAX_REPORT_LIST_ITEMS]:
            lines.append(f"  * {note}")

    if report.untracked_exec_tools:
        tools_str = ", ".join(report.untracked_exec_tools)
        lines.append(
            f"- Potential side effects: {tools_str} execution may have modified untracked files."
        )

    return _sanitize_report_text("\n".join(lines), max_chars=max_chars, redact_fn=redact_fn)
