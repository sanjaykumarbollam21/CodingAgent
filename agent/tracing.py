from __future__ import annotations

import json
import math
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from langchain_core.messages import BaseMessage
from langgraph.errors import GraphRecursionError

from agent.errors import (
    VALID_ERROR_CATEGORIES,
    Recoverability,
    ToolErrorCategory,
    redact_and_bound_error_text,
)
from agent.recovery import compute_args_digest, compute_turn_anchor

MAX_TRACE_EVENTS_PER_TURN = 100
MAX_TRACE_EVENTS_PER_THREAD = 250
MAX_SUMMARY_CHARS = 240
MAX_ACTION_DIGEST_HEX_CHARS = 16
MAX_SERIALIZED_TRACE_BYTES = 128 * 1024
MAX_RUNTIME_THREADS = 128
MAX_RUNTIME_EVENTS_PER_THREAD = 100
MAX_TRACE_DISPLAY_EVENTS = 50
MAX_TRACE_OUTPUT_CHARS = 4000

TraceEventType = Literal[
    "llm_call",
    "llm_error",
    "tool_validated_invalid",
    "tool_blocked",
    "tool_conflict",
    "dependency_skipped",
    "batch_aborted",
    "approval_requested",
    "approval_decision",
    "tool_executed",
    "invalid_calls_repaired",
    "recovery_stopped",
    "turn_runtime_error",
]

VALID_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "llm_call",
        "llm_error",
        "tool_validated_invalid",
        "tool_blocked",
        "tool_conflict",
        "dependency_skipped",
        "batch_aborted",
        "approval_requested",
        "approval_decision",
        "tool_executed",
        "invalid_calls_repaired",
        "recovery_stopped",
        "turn_runtime_error",
    }
)

TraceOutcome = Literal[
    "ok",
    "error",
    "blocked",
    "denied",
    "skipped",
    "pending",
    "stopped",
]

VALID_OUTCOMES: frozenset[str] = frozenset(
    {
        "ok",
        "error",
        "blocked",
        "denied",
        "skipped",
        "pending",
        "stopped",
    }
)

_ALLOWED_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "projected_messages",
        "projected_chars",
        "valid_tool_calls",
        "invalid_tool_calls",
        "uncertain_mutation",
        "turn_failures",
        "repair_attempts",
        "attempt_count",
    }
)

_DOTENV_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])\.env(?:\.[A-Za-z0-9_.\-]+)*(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


class TraceValidationError(ValueError):
    """Raised when trace event payloads violate schema invariants."""


def utc_timestamp_iso() -> str:
    """Return a millisecond-precision UTC ISO-8601 timestamp ending in Z."""
    return (
        datetime.now(UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def safe_action_digest_prefix(tool_name: str, args: Any) -> str:
    """Return bounded 16-hex-char SHA-256 prefix without storing raw arguments."""
    return compute_args_digest(tool_name, args)[:MAX_ACTION_DIGEST_HEX_CHARS]


def _sanitize_summary(
    raw_summary: str,
    *,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Enforce bounded, newline-free, secret-free and dotenv-safe diagnostic text."""
    text = str(raw_summary or "").strip()
    if not text:
        return ""
    text = _DOTENV_TOKEN_RE.sub("[protected-env]", text)
    text = redact_and_bound_error_text(
        text,
        redact_fn=redact_fn,
        max_chars=MAX_SUMMARY_CHARS,
    )
    collapsed = " ".join(text.split())
    if len(collapsed) > MAX_SUMMARY_CHARS:
        return collapsed[: MAX_SUMMARY_CHARS - 3].rstrip() + "..."
    return collapsed


def _normalize_thread_label(thread_id: str | None) -> str:
    if isinstance(thread_id, str) and thread_id.strip():
        return thread_id.strip()[:128]
    return "<unknown>"


def _sanitize_metrics(raw_metrics: Mapping[str, Any] | None) -> dict[str, int | bool] | None:
    """Filter telemetry metrics strictly to allowlisted scalar ints/bools."""
    if not isinstance(raw_metrics, Mapping):
        return None
    cleaned: dict[str, int | bool] = {}
    for k, v in raw_metrics.items():
        ks = str(k)
        if ks not in _ALLOWED_METRIC_KEYS:
            continue
        if isinstance(v, bool) or isinstance(v, int) and v >= 0:
            cleaned[ks] = v
    return cleaned or None


@dataclass(frozen=True)
class TraceEvent:
    """Immutable, bounded, allowlisted execution trace event."""

    event_id: str
    seq: int
    idempotency_key: str
    timestamp_utc: str
    thread_id: str
    turn_anchor: str
    event_type: TraceEventType
    outcome: TraceOutcome
    tool_name: str | None = None
    tool_call_id: str | None = None
    duration_ms: float | None = None
    error_category: ToolErrorCategory | None = None
    recoverability: Recoverability | None = None
    decision: str | None = None
    action_digest: str | None = None
    summary: str = ""
    metrics: dict[str, int | bool] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "event_id": self.event_id,
            "seq": self.seq,
            "idempotency_key": self.idempotency_key,
            "timestamp_utc": self.timestamp_utc,
            "thread_id": self.thread_id,
            "turn_anchor": self.turn_anchor,
            "event_type": self.event_type,
            "outcome": self.outcome,
            "tool_name": self.tool_name,
            "tool_call_id": self.tool_call_id,
            "duration_ms": self.duration_ms,
            "error_category": self.error_category,
            "recoverability": self.recoverability,
            "decision": self.decision,
            "action_digest": self.action_digest,
            "summary": self.summary,
        }
        if self.metrics:
            payload["metrics"] = dict(self.metrics)
        return payload

    @classmethod
    def from_dict(
        cls,
        raw: Any,
        *,
        redact_fn: Callable[[str], str] | None = None,
    ) -> TraceEvent:
        if not isinstance(raw, Mapping):
            raise TraceValidationError("TraceEvent payload must be a mapping.")

        raw_seq = raw.get("seq")
        if not isinstance(raw_seq, int) or isinstance(raw_seq, bool) or raw_seq < 1:
            raise TraceValidationError("TraceEvent.seq must be a positive integer.")

        raw_type = str(raw.get("event_type") or "").strip()
        if raw_type not in VALID_EVENT_TYPES:
            raise TraceValidationError(f"Invalid TraceEvent.event_type: '{raw_type}'.")

        raw_outcome = str(raw.get("outcome") or "").strip()
        if raw_outcome not in VALID_OUTCOMES:
            raise TraceValidationError(f"Invalid TraceEvent.outcome: '{raw_outcome}'.")

        raw_duration = raw.get("duration_ms")
        duration: float | None = None
        if raw_duration is not None:
            if isinstance(raw_duration, bool) or not isinstance(raw_duration, (int, float)):
                raise TraceValidationError("TraceEvent.duration_ms must be numeric or None.")
            try:
                duration_value = float(raw_duration)
            except OverflowError as exc:
                raise TraceValidationError("TraceEvent.duration_ms must be a finite number.") from exc
            if not math.isfinite(duration_value):
                raise TraceValidationError("TraceEvent.duration_ms must be a finite number.")
            if duration_value < 0.0:
                raise TraceValidationError("TraceEvent.duration_ms must be non-negative.")
            duration = round(duration_value, 3)

        raw_cat = raw.get("error_category")
        cat: ToolErrorCategory | None = None
        if raw_cat is not None:
            cs = str(raw_cat).strip()
            if cs not in VALID_ERROR_CATEGORIES:
                raise TraceValidationError(f"Invalid TraceEvent.error_category: '{cs}'.")
            cat = cs  # type: ignore[assignment]

        raw_rec = raw.get("recoverability")
        rec: Recoverability | None = None
        if raw_rec is not None:
            rs = str(raw_rec).strip()
            if rs not in {"recoverable", "non_recoverable"}:
                raise TraceValidationError(f"Invalid TraceEvent.recoverability: '{rs}'.")
            rec = rs  # type: ignore[assignment]

        raw_digest = raw.get("action_digest")
        digest: str | None = None
        if isinstance(raw_digest, str) and raw_digest.strip():
            digest = raw_digest.strip()[:MAX_ACTION_DIGEST_HEX_CHARS]

        raw_tid = raw.get("tool_call_id")
        call_id = raw_tid.strip()[:256] if isinstance(raw_tid, str) and raw_tid.strip() else None

        raw_tname = raw.get("tool_name")
        tool_name = (
            _sanitize_summary(raw_tname, redact_fn=redact_fn)[:128]
            if isinstance(raw_tname, str) and raw_tname.strip()
            else None
        )

        raw_dec = raw.get("decision")
        decision = (
            _sanitize_summary(raw_dec, redact_fn=redact_fn)[:32]
            if isinstance(raw_dec, str) and raw_dec.strip()
            else None
        )

        event_id = str(raw.get("event_id") or f"ev-{raw_seq}").strip()[:160]
        idem = str(raw.get("idempotency_key") or "").strip()[:160]
        ts = str(raw.get("timestamp_utc") or utc_timestamp_iso()).strip()[:64]
        thread_id = _normalize_thread_label(raw.get("thread_id") if isinstance(raw.get("thread_id"), str) else None)
        turn_anchor = str(raw.get("turn_anchor") or "no-human").strip()[:160]
        summary = _sanitize_summary(str(raw.get("summary") or ""), redact_fn=redact_fn)
        metrics = _sanitize_metrics(raw.get("metrics"))

        return cls(
            event_id=event_id,
            seq=raw_seq,
            idempotency_key=idem,
            timestamp_utc=ts,
            thread_id=thread_id,
            turn_anchor=turn_anchor,
            event_type=raw_type,  # type: ignore[arg-type]
            outcome=raw_outcome,  # type: ignore[arg-type]
            tool_name=tool_name,
            tool_call_id=call_id,
            duration_ms=duration,
            error_category=cat,
            recoverability=rec,
            decision=decision,
            action_digest=digest,
            summary=summary,
            metrics=metrics,
        )


def make_trace_event(
    *,
    seq: int,
    idempotency_key: str,
    thread_id: str | None,
    turn_anchor: str,
    event_type: TraceEventType,
    outcome: TraceOutcome,
    tool_name: str | None = None,
    tool_call_id: str | None = None,
    duration_ms: float | None = None,
    error_category: ToolErrorCategory | None = None,
    recoverability: Recoverability | None = None,
    decision: str | None = None,
    action_digest: str | None = None,
    summary: str = "",
    metrics: Mapping[str, Any] | None = None,
    timestamp_utc: str | None = None,
    redact_fn: Callable[[str], str] | None = None,
) -> TraceEvent:
    """Construct and validate a bounded, secret-safe TraceEvent."""
    clean_idem = str(idempotency_key or "").strip()[:160]
    event_id = f"ev-{seq}:{clean_idem}"[:160] if clean_idem else f"ev-{seq}"
    safe_summary = _sanitize_summary(summary, redact_fn=redact_fn)
    payload: dict[str, Any] = {
        "event_id": event_id,
        "seq": seq,
        "idempotency_key": clean_idem,
        "timestamp_utc": timestamp_utc or utc_timestamp_iso(),
        "thread_id": _normalize_thread_label(thread_id),
        "turn_anchor": str(turn_anchor or "no-human").strip()[:160],
        "event_type": event_type,
        "outcome": outcome,
        "tool_name": tool_name,
        "tool_call_id": tool_call_id,
        "duration_ms": duration_ms,
        "error_category": error_category,
        "recoverability": recoverability,
        "decision": decision,
        "action_digest": action_digest,
        "summary": safe_summary,
        "metrics": metrics,
    }
    return TraceEvent.from_dict(payload, redact_fn=redact_fn)


def _enforce_trace_bounds(
    events: list[TraceEvent],
    *,
    active_anchor: str,
) -> list[TraceEvent]:
    """Enforce per-turn, per-thread, and serialized-byte caps via oldest-first eviction."""
    bounded = list(events)

    # 1. Per-turn cap for active turn (drop oldest current-turn event while preserving cross-turn order).
    current_indices = [i for i, ev in enumerate(bounded) if ev.turn_anchor == active_anchor]
    if len(current_indices) > MAX_TRACE_EVENTS_PER_TURN:
        drop_count = len(current_indices) - MAX_TRACE_EVENTS_PER_TURN
        to_drop = set(current_indices[:drop_count])
        bounded = [ev for i, ev in enumerate(bounded) if i not in to_drop]

    # 2. Total per-thread cap.
    if len(bounded) > MAX_TRACE_EVENTS_PER_THREAD:
        bounded = bounded[-MAX_TRACE_EVENTS_PER_THREAD:]

    # 3. Serialized byte cap.
    while bounded:
        encoded = json.dumps(
            {
                "turn_anchor": active_anchor,
                "next_seq": bounded[-1].seq + 1,
                "events": [e.to_dict() for e in bounded],
            },
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        if len(encoded) <= MAX_SERIALIZED_TRACE_BYTES:
            break
        bounded.pop(0)

    return bounded


@dataclass(frozen=True)
class TurnTraceState:
    """Immutable, bounded, thread-isolated LangGraph trace state."""

    turn_anchor: str
    next_seq: int = 1
    events: tuple[TraceEvent, ...] = ()

    @property
    def current_turn_events(self) -> tuple[TraceEvent, ...]:
        """Return chronological events belonging only to the active user turn."""
        return tuple(e for e in self.events if e.turn_anchor == self.turn_anchor)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_anchor": self.turn_anchor,
            "next_seq": self.next_seq,
            "events": [e.to_dict() for e in self.events],
        }

    @classmethod
    def empty(cls, turn_anchor: str) -> TurnTraceState:
        return cls(turn_anchor=turn_anchor, next_seq=1, events=())

    @classmethod
    def from_dict(cls, raw: Any, *, expected_anchor: str) -> TurnTraceState:
        if not isinstance(raw, Mapping):
            return cls.empty(expected_anchor)

        raw_next_seq = raw.get("next_seq", 1)
        next_seq = (
            raw_next_seq
            if isinstance(raw_next_seq, int) and not isinstance(raw_next_seq, bool) and raw_next_seq >= 1
            else 1
        )
        raw_events = raw.get("events")
        parsed: list[TraceEvent] = []
        if isinstance(raw_events, Sequence) and not isinstance(raw_events, (str, bytes)):
            for item in raw_events:
                try:
                    ev = item if isinstance(item, TraceEvent) else TraceEvent.from_dict(item)
                except TraceValidationError:
                    continue
                parsed.append(ev)
                if ev.seq >= next_seq:
                    next_seq = ev.seq + 1

        bounded = _enforce_trace_bounds(parsed, active_anchor=expected_anchor)
        return cls(
            turn_anchor=expected_anchor,
            next_seq=next_seq,
            events=tuple(bounded),
        )

    def append_event(
        self,
        *,
        idempotency_key: str,
        thread_id: str | None,
        event_type: TraceEventType,
        outcome: TraceOutcome,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        duration_ms: float | None = None,
        error_category: ToolErrorCategory | None = None,
        recoverability: Recoverability | None = None,
        decision: str | None = None,
        action_digest: str | None = None,
        summary: str = "",
        metrics: Mapping[str, Any] | None = None,
        timestamp_utc: str | None = None,
        redact_fn: Callable[[str], str] | None = None,
    ) -> TurnTraceState:
        """Return a new TurnTraceState appending the event unless already recorded for this turn."""
        clean_idem = str(idempotency_key or "").strip()[:160]
        if clean_idem and any(
            e.turn_anchor == self.turn_anchor and e.idempotency_key == clean_idem
            for e in self.events
        ):
            return self

        event = make_trace_event(
            seq=self.next_seq,
            idempotency_key=clean_idem,
            thread_id=thread_id,
            turn_anchor=self.turn_anchor,
            event_type=event_type,
            outcome=outcome,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            duration_ms=duration_ms,
            error_category=error_category,
            recoverability=recoverability,
            decision=decision,
            action_digest=action_digest,
            summary=summary,
            metrics=metrics,
            timestamp_utc=timestamp_utc,
            redact_fn=redact_fn,
        )
        bounded = _enforce_trace_bounds(
            [*self.events, event],
            active_anchor=self.turn_anchor,
        )
        return TurnTraceState(
            turn_anchor=self.turn_anchor,
            next_seq=self.next_seq + 1,
            events=tuple(bounded),
        )


def sync_turn_trace_state(
    raw_state: Any,
    messages: Sequence[BaseMessage],
) -> TurnTraceState:
    """Return checkpointed TurnTraceState synchronized to the current user-turn anchor."""
    anchor = compute_turn_anchor(messages)
    return TurnTraceState.from_dict(raw_state, expected_anchor=anchor)


def classify_runtime_exception_safe(
    exc: BaseException,
    *,
    stage: str = "invoke",
) -> tuple[TraceEventType, TraceOutcome, ToolErrorCategory, str]:
    """Map an uncaught runtime/LLM exception to safe enum metadata without raw messages."""
    exc_type = type(exc).__name__
    lowered = f"{exc_type} {exc}".lower()

    if isinstance(exc, KeyboardInterrupt):
        return (
            "turn_runtime_error",
            "stopped",
            "internal_error",
            f"Turn interrupted by user ({exc_type}) during {stage}.",
        )
    if isinstance(exc, GraphRecursionError) or "recursion limit" in lowered:
        return (
            "turn_runtime_error",
            "stopped",
            "retry_exhausted",
            f"Reached graph recursion limit ({exc_type}) during {stage}.",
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
            "llm_error",
            "error",
            "network_or_api",
            f"Provider authentication or permission error ({exc_type}) during {stage}.",
        )
    if "429" in lowered or "rate limit" in lowered or "quota" in lowered or "resourceexhausted" in lowered:
        return (
            "llm_error",
            "error",
            "rate_limit",
            f"API rate limit or quota error ({exc_type}) during {stage}.",
        )
    if isinstance(exc, TimeoutError) or "timeout" in lowered or "timed out" in lowered:
        return (
            "llm_error",
            "error",
            "timeout",
            f"Request timed out ({exc_type}) during {stage}.",
        )
    if (
        isinstance(exc, ConnectionError)
        or "getaddrinfo" in lowered
        or "connecterror" in lowered
        or "connection" in lowered
        or "network" in lowered
    ):
        return (
            "llm_error",
            "error",
            "network_or_api",
            f"Network connection failure ({exc_type}) during {stage}.",
        )
    return (
        "turn_runtime_error",
        "error",
        "internal_error",
        f"Unexpected runtime exception ({exc_type}) during {stage}.",
    )


_DEFAULT_RUNTIME_WORKSPACE = "__default__"


class ThreadRuntimeTraceStore:
    """Lock-protected, bounded workspace- and thread-scoped diagnostic store for uncommitted turn errors."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_workspace: str = _DEFAULT_RUNTIME_WORKSPACE
        self._by_thread: dict[tuple[str, str], list[TraceEvent]] = {}
        self._seq_by_thread: dict[tuple[str, str], int] = {}

    @staticmethod
    def _valid_thread(thread_id: str | None) -> str | None:
        if not isinstance(thread_id, str):
            return None
        cleaned = thread_id.strip()
        return cleaned if cleaned else None

    @staticmethod
    def _valid_workspace(workspace_id: str | None) -> str | None:
        if not isinstance(workspace_id, str):
            return None
        cleaned = workspace_id.strip()
        return cleaned if cleaned else None

    def _scope_workspace(self, workspace_id: str | None) -> str:
        explicit = self._valid_workspace(workspace_id)
        return explicit if explicit is not None else self._active_workspace

    def set_active_workspace(self, workspace_id: str | None) -> None:
        with self._lock:
            self._active_workspace = self._valid_workspace(workspace_id) or _DEFAULT_RUNTIME_WORKSPACE

    def record(
        self,
        thread_id: str | None,
        *,
        turn_anchor: str,
        event_type: TraceEventType,
        outcome: TraceOutcome,
        idempotency_key: str = "",
        duration_ms: float | None = None,
        error_category: ToolErrorCategory | None = None,
        recoverability: Recoverability | None = None,
        summary: str = "",
        workspace_id: str | None = None,
    ) -> TraceEvent | None:
        tid = self._valid_thread(thread_id)
        if tid is None:
            return None
        with self._lock:
            ws = self._scope_workspace(workspace_id)
            key = (ws, tid)
            if key not in self._by_thread and len(self._by_thread) >= MAX_RUNTIME_THREADS:
                oldest_key = next(iter(self._by_thread))
                self._by_thread.pop(oldest_key, None)
                self._seq_by_thread.pop(oldest_key, None)

            existing = self._by_thread.setdefault(key, [])
            clean_idem = str(idempotency_key or "").strip()[:160]
            if clean_idem:
                for ev in existing:
                    if ev.turn_anchor == turn_anchor and ev.idempotency_key == clean_idem:
                        return ev

            seq = self._seq_by_thread.get(key, 1)
            self._seq_by_thread[key] = seq + 1
            event = make_trace_event(
                seq=seq,
                idempotency_key=clean_idem or f"rt-{seq}",
                thread_id=tid,
                turn_anchor=turn_anchor,
                event_type=event_type,
                outcome=outcome,
                duration_ms=duration_ms,
                error_category=error_category,
                recoverability=recoverability,
                summary=summary,
            )
            existing.append(event)
            if len(existing) > MAX_RUNTIME_EVENTS_PER_THREAD:
                del existing[: len(existing) - MAX_RUNTIME_EVENTS_PER_THREAD]
            return event

    def get_events(
        self,
        thread_id: str | None,
        *,
        turn_anchor: str | None = None,
        workspace_id: str | None = None,
    ) -> tuple[TraceEvent, ...]:
        tid = self._valid_thread(thread_id)
        if tid is None:
            return ()
        with self._lock:
            ws = self._scope_workspace(workspace_id)
            events = list(self._by_thread.get((ws, tid), ()))
        if turn_anchor is not None:
            events = [e for e in events if e.turn_anchor == turn_anchor]
        return tuple(events)

    def clear_thread(
        self,
        thread_id: str | None,
        *,
        workspace_id: str | None = None,
    ) -> None:
        tid = self._valid_thread(thread_id)
        if tid is None:
            return
        with self._lock:
            ws = self._scope_workspace(workspace_id)
            key = (ws, tid)
            self._by_thread.pop(key, None)
            self._seq_by_thread.pop(key, None)

    def clear_workspace(self, workspace_id: str | None) -> None:
        ws = self._valid_workspace(workspace_id)
        if ws is None:
            return
        with self._lock:
            for k in [k for k in self._by_thread if k[0] == ws]:
                self._by_thread.pop(k, None)
                self._seq_by_thread.pop(k, None)

    def clear(self) -> None:
        with self._lock:
            self._by_thread.clear()
            self._seq_by_thread.clear()


def _coerce_display_event(
    entry: TraceEvent | Mapping[str, Any],
    *,
    redact_fn: Callable[[str], str] | None = None,
) -> TraceEvent | None:
    """Validate and re-sanitize a trace event or mapping for display."""
    try:
        if isinstance(entry, TraceEvent):
            return TraceEvent.from_dict(entry.to_dict(), redact_fn=redact_fn)
        if isinstance(entry, Mapping):
            return TraceEvent.from_dict(entry, redact_fn=redact_fn)
    except TraceValidationError:
        return None
    return None


def _format_trace_line(ev: TraceEvent, *, index: int) -> str:
    """Format a single validated TraceEvent line without leaking thread or anchor IDs."""
    parts = [
        f"[{index}]",
        ev.event_type,
        f"outcome={ev.outcome}",
    ]
    if ev.tool_name:
        parts.append(f"tool={ev.tool_name}")
    if ev.error_category:
        parts.append(f"cat={ev.error_category}")
    if ev.decision:
        parts.append(f"decision={ev.decision}")
    if ev.duration_ms is not None:
        parts.append(f"{ev.duration_ms:.1f}ms")
    header = " ".join(parts)
    return f"{header}: {ev.summary}" if ev.summary else header


def _omission_notice_line(omitted: int, shown: int) -> str:
    noun = "event" if omitted == 1 else "events"
    return f"... ({omitted} earlier {noun} omitted; showing latest {shown})"


def format_execution_trace(
    events: Sequence[TraceEvent | Mapping[str, Any]],
    *,
    max_events: int = MAX_TRACE_DISPLAY_EVENTS,
    max_chars: int = MAX_TRACE_OUTPUT_CHARS,
    empty_message: str = "No execution trace events recorded.",
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Format trace events chronologically within deterministic event and character bounds."""
    max_events = max(max_events, 1)
    max_chars = max(max_chars, 1)

    normalized: list[TraceEvent] = []
    for entry in events:
        coerced = _coerce_display_event(entry, redact_fn=redact_fn)
        if coerced is not None:
            normalized.append(coerced)

    if not normalized:
        return empty_message

    total = len(normalized)
    candidate = normalized[-max_events:]
    omitted_by_count = total - len(candidate)

    # Number sequentially starting after any events omitted by count so combined
    # checkpoint + runtime traces remain unambiguous while reflecting tail order.
    lines = [
        _format_trace_line(ev, index=omitted_by_count + offset + 1)
        for offset, ev in enumerate(candidate)
    ]

    # Select as many trailing lines as fit within max_chars, reserving space for an
    # omission notice whenever any earlier events are omitted.
    selected_reversed: list[str] = []
    body_chars = 0
    for idx in range(len(lines) - 1, -1, -1):
        line = lines[idx]
        next_shown = len(selected_reversed) + 1
        next_body_chars = body_chars + len(line) + (1 if selected_reversed else 0)
        omitted_total = total - next_shown
        if omitted_total > 0:
            notice = _omission_notice_line(omitted_total, next_shown)
            projected = len(notice) + 1 + next_body_chars
        else:
            projected = next_body_chars
        if projected > max_chars:
            break
        selected_reversed.append(line)
        body_chars = next_body_chars

    if not selected_reversed:
        # Even the single latest event exceeded max_chars; truncate it deterministically.
        omitted_total = total - 1
        prefix = (
            f"{_omission_notice_line(omitted_total, 1)}\n" if omitted_total > 0 else ""
        )
        latest = lines[-1]
        if len(prefix) + 1 < max_chars:
            avail = max_chars - len(prefix)
            if len(latest) > avail:
                latest = (latest[: avail - 3] + "...") if avail > 3 else latest[:avail]
            return f"{prefix}{latest}"
        text = f"{prefix}{latest}"
        return (text[: max_chars - 3] + "...") if max_chars > 3 else text[:max_chars]

    selected = list(reversed(selected_reversed))
    omitted_total = total - len(selected)
    if omitted_total > 0:
        notice = _omission_notice_line(omitted_total, len(selected))
        return "\n".join([notice, *selected])
    return "\n".join(selected)
