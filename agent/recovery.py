from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage

from agent.approval_preview import normalize_conflict_path
from agent.errors import (
    RECOVERABLE_CATEGORIES,
    ClassifiedToolError,
    ToolErrorCategory,
    redact_and_bound_error_text,
)
from agent.planning import (
    PlanValidationError,
    parse_task_plan,
    update_task_plan_step,
)

MAX_IDENTICAL_RECOVERABLE_FAILURES = 2
MAX_IDENTICAL_NON_RECOVERABLE_FAILURES = 1
MAX_DENIED_CALLS_PER_TURN = 1
MAX_TOTAL_TURN_FAILURES = 6
MAX_INVALID_TOOL_CALL_REPAIRS = 2
MAX_REPAIR_FEEDBACK_CHARS = 800
MAX_TRACKED_SIGNATURES = 64


@dataclass(frozen=True)
class BatchStepOutcome:
    """Recorded outcome of an earlier call in the current sequential tools() batch."""

    tool_name: str
    target_path: str
    succeeded: bool
    denied: bool = False
    category: ToolErrorCategory | None = None


@dataclass(frozen=True)
class TurnFailureState:
    """Immutable, thread-scoped, per-user-turn failure and recovery tracker."""

    turn_anchor: str
    identical_failures: dict[str, int]
    denied_signatures: tuple[str, ...] = ()
    notified_blocked_signatures: tuple[str, ...] = ()
    total_turn_failures: int = 0
    invalid_tool_call_attempts: int = 0
    pending_repair_feedback: str | None = None
    recovery_exhausted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_anchor": self.turn_anchor,
            "identical_failures": dict(self.identical_failures),
            "denied_signatures": list(self.denied_signatures),
            "notified_blocked_signatures": list(self.notified_blocked_signatures),
            "total_turn_failures": self.total_turn_failures,
            "invalid_tool_call_attempts": self.invalid_tool_call_attempts,
            "pending_repair_feedback": self.pending_repair_feedback,
            "recovery_exhausted": self.recovery_exhausted,
        }

    @classmethod
    def empty(cls, turn_anchor: str) -> TurnFailureState:
        return cls(turn_anchor=turn_anchor, identical_failures={})

    @classmethod
    def from_dict(cls, raw: Any, expected_anchor: str) -> TurnFailureState:
        if not isinstance(raw, Mapping):
            return cls.empty(expected_anchor)
        if str(raw.get("turn_anchor", "")) != expected_anchor:
            return cls.empty(expected_anchor)

        raw_identical = raw.get("identical_failures")
        identical: dict[str, int] = {}
        if isinstance(raw_identical, Mapping):
            for k, v in list(raw_identical.items())[:MAX_TRACKED_SIGNATURES]:
                if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                    identical[k] = v

        raw_denied = raw.get("denied_signatures")
        denied: list[str] = []
        if isinstance(raw_denied, Sequence) and not isinstance(raw_denied, (str, bytes)):
            for item in raw_denied:
                if isinstance(item, str) and item and item not in denied:
                    denied.append(item)
                if len(denied) >= MAX_TRACKED_SIGNATURES:
                    break

        raw_notified = raw.get("notified_blocked_signatures")
        notified: list[str] = []
        if isinstance(raw_notified, Sequence) and not isinstance(raw_notified, (str, bytes)):
            for item in raw_notified:
                if isinstance(item, str) and item and item not in notified:
                    notified.append(item)
                if len(notified) >= MAX_TRACKED_SIGNATURES:
                    break

        raw_total = raw.get("total_turn_failures", 0)
        total = raw_total if isinstance(raw_total, int) and not isinstance(raw_total, bool) and raw_total >= 0 else 0

        raw_inv = raw.get("invalid_tool_call_attempts", 0)
        inv_attempts = raw_inv if isinstance(raw_inv, int) and not isinstance(raw_inv, bool) and raw_inv >= 0 else 0

        raw_fb = raw.get("pending_repair_feedback")
        fb = raw_fb if isinstance(raw_fb, str) and raw_fb.strip() else None

        exhausted = bool(raw.get("recovery_exhausted", False)) or total >= MAX_TOTAL_TURN_FAILURES
        return cls(
            turn_anchor=expected_anchor,
            identical_failures=identical,
            denied_signatures=tuple(denied),
            notified_blocked_signatures=tuple(notified),
            total_turn_failures=total,
            invalid_tool_call_attempts=inv_attempts,
            pending_repair_feedback=fb,
            recovery_exhausted=exhausted,
        )


def compute_turn_anchor(messages: Sequence[BaseMessage]) -> str:
    """Return a deterministic anchor tied to the latest user HumanMessage."""
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if isinstance(msg, HumanMessage):
            msg_id = str(getattr(msg, "id", "") or "").strip()
            return f"{idx}:{msg_id}"
    return "no-human"


def sync_turn_failure_state(
    raw_state: Any,
    messages: Sequence[BaseMessage],
) -> TurnFailureState:
    """Return checkpointed TurnFailureState for the active user turn, resetting on new turns."""
    anchor = compute_turn_anchor(messages)
    return TurnFailureState.from_dict(raw_state, expected_anchor=anchor)


def _normalize_rel_path(raw_path: Any) -> str:
    cleaned = str(raw_path or "").strip().replace("\\", "/")
    if not cleaned or cleaned == ".":
        return "."
    parts = [p for p in PurePosixPath(cleaned).parts if p not in ("", ".")]
    return "/".join(parts) or "."


def _normalize_terminal_commands(commands: Any) -> str:
    if isinstance(commands, list):
        items = [str(c).strip() for c in commands if str(c).strip()]
        return " && ".join(items)
    return str(commands or "").strip()


def _normalize_pytest_target(raw_target: Any) -> str:
    cleaned = str(raw_target or "").strip().replace("\\", "/")
    if "::" in cleaned:
        file_part, node_part = cleaned.split("::", 1)
        return f"{_normalize_rel_path(file_part)}::{node_part.strip()}"
    return _normalize_rel_path(cleaned)


def canonicalize_tool_args(tool_name: str, args: Any) -> dict[str, Any]:
    """Deterministically canonicalize tool arguments without mutating inputs."""
    if not isinstance(args, Mapping):
        return {"__invalid_type__": type(args).__name__, "__repr__": repr(args)[:512]}

    if tool_name == "terminal":
        raw_timeout = args.get("timeout_seconds")
        timeout_val = int(raw_timeout) if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool) else raw_timeout
        return {
            "commands": _normalize_terminal_commands(args.get("commands", "")),
            "working_dir": _normalize_rel_path(args.get("working_dir") or "."),
            "timeout_seconds": timeout_val,
        }

    if tool_name == "write_file":
        return {
            "file_path": _normalize_rel_path(args.get("file_path", "")),
            "text": str(args.get("text", "")),
            "append": bool(args.get("append", False)),
        }

    if tool_name == "edit_file":
        return {
            "file_path": _normalize_rel_path(args.get("file_path", "")),
            "old_text": str(args.get("old_text", "")),
            "new_text": str(args.get("new_text", "")),
            "replace_all": bool(args.get("replace_all", False)),
        }

    if tool_name in {"read_file", "python_outline"}:
        out: dict[str, Any] = {str(k): v for k, v in args.items()}
        if "file_path" in out:
            out["file_path"] = _normalize_rel_path(out["file_path"])
        return out

    if tool_name in {
        "glob_search",
        "grep_search",
        "project_overview",
        "repo_map",
        "import_graph",
        "symbol_search",
        "symbol_references",
    }:
        out = {str(k): v for k, v in args.items()}
        raw_p = str(out.get("path") or "").strip().replace("\\", "/")
        if raw_p in ("", "/", "."):
            out["path"] = "."
        else:
            out["path"] = _normalize_rel_path(raw_p)
        for str_key in ("symbol", "query", "target"):
            if str_key in out and isinstance(out[str_key], str):
                out[str_key] = out[str_key].strip()
        return out

    if tool_name == "verify_syntax":
        out = {str(k): v for k, v in args.items()}
        raw_p = str(out.get("path") or "").strip().replace("\\", "/")
        if "path" in out:
            out["path"] = "." if raw_p in ("", "/", ".") else _normalize_rel_path(raw_p)
        if isinstance(out.get("paths"), list):
            out["paths"] = [_normalize_rel_path(p) for p in out["paths"]]
        return out

    if tool_name == "impact_analysis":
        out = {str(k): v for k, v in args.items()}
        if isinstance(out.get("paths"), list):
            out["paths"] = [
                _normalize_rel_path(p) if isinstance(p, str) else p
                for p in out["paths"]
            ]
        return out

    if tool_name == "run_pytest":
        raw_paths = args.get("paths")
        norm_paths = (
            [_normalize_pytest_target(p) for p in raw_paths]
            if isinstance(raw_paths, list)
            else raw_paths
        )
        raw_timeout = args.get("timeout_seconds")
        timeout_val = (
            int(raw_timeout)
            if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool)
            else raw_timeout
        )
        raw_maxfail = args.get("maxfail")
        maxfail_val = (
            int(raw_maxfail)
            if isinstance(raw_maxfail, (int, float)) and not isinstance(raw_maxfail, bool)
            else raw_maxfail
        )
        raw_kw = args.get("keyword")
        return {
            "paths": norm_paths,
            "keyword": raw_kw.strip() if isinstance(raw_kw, str) else raw_kw,
            "maxfail": maxfail_val,
            "timeout_seconds": timeout_val,
        }

    if tool_name in {"run_pyright", "run_ruff"}:
        raw_paths = args.get("paths")
        norm_paths = (
            [_normalize_rel_path(p) for p in raw_paths]
            if isinstance(raw_paths, list)
            else raw_paths
        )
        raw_timeout = args.get("timeout_seconds")
        timeout_val = (
            int(raw_timeout)
            if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool)
            else raw_timeout
        )
        out: dict[str, Any] = {"paths": norm_paths, "timeout_seconds": timeout_val}
        if tool_name == "run_ruff":
            raw_select = args.get("select")
            out["select"] = (
                [str(s).strip() for s in raw_select]
                if isinstance(raw_select, list)
                else raw_select
            )
        return out

    if tool_name == "tavily_search":
        return {
            str(k): (v.strip() if k == "query" and isinstance(v, str) else v)
            for k, v in args.items()
        }

    return {str(k): v for k, v in args.items()}


def compute_args_digest(tool_name: str, args: Any) -> str:
    """Return a SHA-256 hex digest of canonicalized arguments (never storing raw values)."""
    canonical = canonicalize_tool_args(tool_name, args)
    encoded = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=repr,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_action_signature(tool_name: str, args: Any) -> str:
    """Return deterministic hashed signature for (tool_name, normalized_args)."""
    return f"{tool_name}:{compute_args_digest(tool_name, args)}"


def compute_failure_signature(
    tool_name: str,
    category: ToolErrorCategory,
    args: Any,
) -> str:
    """Return deterministic hashed signature for (tool_name, category, normalized_args)."""
    return f"{tool_name}:{category}:{compute_args_digest(tool_name, args)}"


def _retry_threshold(category: str) -> int:
    if category in RECOVERABLE_CATEGORIES:
        return MAX_IDENTICAL_RECOVERABLE_FAILURES
    return MAX_IDENTICAL_NON_RECOVERABLE_FAILURES


def is_allowed_exhaustion_plan_block_call(
    tool_name: str,
    args: Any,
    *,
    task_plan: Any = None,
) -> bool:
    """Allow only marking an existing non-completed plan step 'blocked' after exhaustion."""
    if tool_name != "update_plan_step" or not isinstance(args, Mapping):
        return False
    allowed_keys = {"step_id", "status", "note"}
    if not set(args.keys()).issubset(allowed_keys):
        return False

    raw_status = args.get("status")
    if not isinstance(raw_status, str) or raw_status.strip().lower() != "blocked":
        return False

    raw_step_id = args.get("step_id")
    if not isinstance(raw_step_id, str) or not raw_step_id.strip():
        return False

    raw_note = args.get("note")
    if raw_note is not None and not isinstance(raw_note, str):
        return False

    plan = parse_task_plan(task_plan)
    if plan is None:
        return False

    try:
        updated = update_task_plan_step(
            plan,
            step_id=raw_step_id,
            status="blocked",
            note=raw_note,
        )
    except PlanValidationError:
        return False

    clean_id = raw_step_id.strip()
    old_step = next((s for s in plan.steps if s.id == clean_id), None)
    new_step = next((s for s in updated.steps if s.id == clean_id), None)
    if old_step is None or new_step is None:
        return False
    if old_step.status == "blocked" and old_step.note == new_step.note:
        return False
    return True


def check_call_blocked(
    fs: TurnFailureState,
    tool_name: str,
    args: Any,
    *,
    task_plan: Any = None,
) -> tuple[bool, ToolErrorCategory | None, str, str]:
    """Determine if a tool call is blocked by denial, identical-failure limit, or turn failure cap.

    Returns (is_blocked, category, message, notice_signature).
    """
    digest = compute_args_digest(tool_name, args)
    action_sig = f"{tool_name}:{digest}"

    if action_sig in fs.denied_signatures:
        return (
            True,
            "permission_denied",
            (
                f"Error [permission_denied]: Identical '{tool_name}' call was already denied by the "
                "user in this turn and was not re-prompted or run. Choose a different approach or ask the user."
            ),
            action_sig,
        )

    prefix = f"{tool_name}:"
    suffix = f":{digest}"
    for fsig, count in fs.identical_failures.items():
        if fsig.startswith(prefix) and fsig.endswith(suffix):
            cat = fsig[len(prefix) : -len(suffix)]
            limit = _retry_threshold(cat)
            if count >= limit:
                return (
                    True,
                    "retry_exhausted",
                    (
                        f"Error [retry_exhausted]: Identical '{tool_name}' call already failed "
                        f"{count} time(s) with '{cat}'. Change your arguments or strategy before trying again."
                    ),
                    fsig,
                )

    if fs.recovery_exhausted or fs.total_turn_failures >= MAX_TOTAL_TURN_FAILURES:
        if is_allowed_exhaustion_plan_block_call(tool_name, args, task_plan=task_plan):
            return False, None, "", ""
        return (
            True,
            "retry_exhausted",
            (
                f"Error [retry_exhausted]: Maximum tool failures ({MAX_TOTAL_TURN_FAILURES}) reached "
                "for this user turn. Stop calling failing tools, summarize the blockers, and update any active plan step to 'blocked'."
            ),
            "__recovery_exhausted__",
        )

    return False, None, "", ""


def should_stop_on_blocked_repeat(
    fs: TurnFailureState,
    calls: Sequence[Mapping[str, Any]],
    *,
    task_plan: Any = None,
) -> tuple[bool, str]:
    """Return True when the model repeats already-notified blocked calls or exhausted recovery."""
    if not calls:
        return False, ""

    blocked_sigs: list[str] = []
    for call in calls:
        cname = str(call.get("name", ""))
        cargs = call.get("args")
        is_blocked, _cat, _msg, notice_sig = check_call_blocked(
            fs,
            cname,
            cargs,
            task_plan=task_plan,
        )
        if not is_blocked:
            return False, ""
        blocked_sigs.append(notice_sig)

    if blocked_sigs and all(sig in fs.notified_blocked_signatures for sig in blocked_sigs):
        msg = (
            "Error [retry_exhausted]: Maximum tool failures reached for this user turn "
            "and repeated blocked calls were stopped. Please review the errors and try a new request."
            if "__recovery_exhausted__" in blocked_sigs
            else (
                "Error [retry_exhausted]: Repeated identical failed or denied tool calls "
                "cannot continue in this turn. Please adjust your request or mark the task blocked."
            )
        )
        return True, msg

    return False, ""


def mark_blocked_notified(
    fs: TurnFailureState,
    notice_sigs: Sequence[str],
) -> TurnFailureState:
    """Record blocked notice signatures so repeated unheeded calls stop cleanly."""
    notified = list(fs.notified_blocked_signatures)
    for sig in notice_sigs:
        if sig and sig not in notified and len(notified) < MAX_TRACKED_SIGNATURES:
            notified.append(sig)
    return TurnFailureState(
        turn_anchor=fs.turn_anchor,
        identical_failures=dict(fs.identical_failures),
        denied_signatures=fs.denied_signatures,
        notified_blocked_signatures=tuple(notified),
        total_turn_failures=fs.total_turn_failures,
        invalid_tool_call_attempts=fs.invalid_tool_call_attempts,
        pending_repair_feedback=fs.pending_repair_feedback,
        recovery_exhausted=fs.recovery_exhausted,
    )


def record_denial(
    fs: TurnFailureState,
    tool_name: str,
    args: Any,
) -> TurnFailureState:
    """Record one user HITL denial signature for the current turn (idempotent)."""
    action_sig = compute_action_signature(tool_name, args)
    if action_sig in fs.denied_signatures:
        return fs
    denied = list(fs.denied_signatures)
    if len(denied) < MAX_TRACKED_SIGNATURES:
        denied.append(action_sig)
    return TurnFailureState(
        turn_anchor=fs.turn_anchor,
        identical_failures=dict(fs.identical_failures),
        denied_signatures=tuple(denied),
        notified_blocked_signatures=fs.notified_blocked_signatures,
        total_turn_failures=fs.total_turn_failures,
        invalid_tool_call_attempts=fs.invalid_tool_call_attempts,
        pending_repair_feedback=fs.pending_repair_feedback,
        recovery_exhausted=fs.recovery_exhausted,
    )


def record_execution_outcome(
    fs: TurnFailureState,
    tool_name: str,
    args: Any,
    classified_error: ClassifiedToolError | None,
) -> TurnFailureState:
    """Update TurnFailureState after one actual tool execution outcome."""
    digest = compute_args_digest(tool_name, args)
    prefix = f"{tool_name}:"
    suffix = f":{digest}"
    action_sig = f"{tool_name}:{digest}"

    identical = dict(fs.identical_failures)
    notified = list(fs.notified_blocked_signatures)

    if classified_error is None:
        # Clear prior failure entries for the exact successful action.
        for key in list(identical):
            if key.startswith(prefix) and key.endswith(suffix):
                identical.pop(key, None)
                if key in notified:
                    notified.remove(key)
        if action_sig in notified:
            notified.remove(action_sig)
        return TurnFailureState(
            turn_anchor=fs.turn_anchor,
            identical_failures=identical,
            denied_signatures=fs.denied_signatures,
            notified_blocked_signatures=tuple(notified),
            total_turn_failures=fs.total_turn_failures,
            invalid_tool_call_attempts=fs.invalid_tool_call_attempts,
            pending_repair_feedback=fs.pending_repair_feedback,
            recovery_exhausted=fs.recovery_exhausted,
        )

    fsig = f"{tool_name}:{classified_error.category}:{digest}"
    if fsig in identical or len(identical) < MAX_TRACKED_SIGNATURES:
        identical[fsig] = identical.get(fsig, 0) + 1

    new_total = fs.total_turn_failures + 1
    exhausted = fs.recovery_exhausted or new_total >= MAX_TOTAL_TURN_FAILURES
    return TurnFailureState(
        turn_anchor=fs.turn_anchor,
        identical_failures=identical,
        denied_signatures=fs.denied_signatures,
        notified_blocked_signatures=tuple(notified),
        total_turn_failures=new_total,
        invalid_tool_call_attempts=fs.invalid_tool_call_attempts,
        pending_repair_feedback=fs.pending_repair_feedback,
        recovery_exhausted=exhausted,
    )


def format_invalid_tool_calls_feedback(
    invalid_calls: Sequence[Any],
    *,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Build bounded, secret-free corrective feedback for provider invalid_tool_calls.

    Never echoes raw broken JSON arguments.
    """
    parts: list[str] = []
    for entry in invalid_calls[:4]:
        if isinstance(entry, Mapping):
            raw_name = str(entry.get("name") or "<unknown>").strip() or "<unknown>"
            safe_name = redact_and_bound_error_text(raw_name, redact_fn=redact_fn, max_chars=64)
            raw_err = str(entry.get("error") or "malformed tool call arguments").strip()
            safe_err = redact_and_bound_error_text(raw_err, redact_fn=redact_fn, max_chars=160)
            parts.append(f"- '{safe_name}': {safe_err}")
        else:
            parts.append("- '<malformed>': invalid tool call payload")

    extra = len(invalid_calls) - 4
    if extra > 0:
        parts.append(f"- ... ({extra} more invalid call(s))")

    body = "\n".join(parts)
    msg = (
        "Malformed tool call(s) were ignored and NOT executed:\n"
        f"{body}\n"
        "Re-emit valid JSON matching the exact tool schema, or answer directly without invalid tool calls."
    )
    return redact_and_bound_error_text(msg, redact_fn=redact_fn, max_chars=MAX_REPAIR_FEEDBACK_CHARS)


def record_invalid_tool_calls(
    fs: TurnFailureState,
    invalid_calls: Sequence[Any],
    *,
    redact_fn: Callable[[str], str] | None = None,
    has_valid_calls: bool = False,
) -> TurnFailureState:
    """Increment invalid_tool_call_attempts and attach transient sanitized repair feedback."""
    next_attempts = fs.invalid_tool_call_attempts + 1
    feedback = format_invalid_tool_calls_feedback(invalid_calls, redact_fn=redact_fn)
    exhausted = fs.recovery_exhausted or (
        not has_valid_calls and next_attempts > MAX_INVALID_TOOL_CALL_REPAIRS
    )
    return TurnFailureState(
        turn_anchor=fs.turn_anchor,
        identical_failures=dict(fs.identical_failures),
        denied_signatures=fs.denied_signatures,
        notified_blocked_signatures=fs.notified_blocked_signatures,
        total_turn_failures=fs.total_turn_failures,
        invalid_tool_call_attempts=next_attempts,
        pending_repair_feedback=feedback,
        recovery_exhausted=exhausted,
    )


def clear_pending_repair_feedback(fs: TurnFailureState) -> TurnFailureState:
    """Return a copy of fs with transient pending_repair_feedback cleared."""
    if fs.pending_repair_feedback is None:
        return fs
    return TurnFailureState(
        turn_anchor=fs.turn_anchor,
        identical_failures=dict(fs.identical_failures),
        denied_signatures=fs.denied_signatures,
        notified_blocked_signatures=fs.notified_blocked_signatures,
        total_turn_failures=fs.total_turn_failures,
        invalid_tool_call_attempts=fs.invalid_tool_call_attempts,
        pending_repair_feedback=None,
        recovery_exhausted=fs.recovery_exhausted,
    )


def extract_target_path(workdir: Path, tool_name: str, args: Any) -> str:
    """Return normalized conflict target path for file-targeted tools, or ''."""
    if tool_name not in {"write_file", "edit_file", "read_file", "python_outline"}:
        return ""
    if not isinstance(args, Mapping):
        return ""
    raw_fp = args.get("file_path")
    if not isinstance(raw_fp, str) or not raw_fp.strip():
        return ""
    return normalize_conflict_path(workdir, raw_fp)


def evaluate_batch_dependency(
    prior_outcomes: Sequence[BatchStepOutcome],
    next_call: Mapping[str, Any],
    *,
    workdir: Path,
) -> tuple[bool, str]:
    """Conservative, explicit intra-batch dependency check after prerequisite failures/denials.

    Never blocks unrelated read-only discovery or mutations on unrelated files.
    """
    next_name = str(next_call.get("name", ""))
    next_args = next_call.get("args")
    next_target = extract_target_path(workdir, next_name, next_args)

    for prior in prior_outcomes:
        if prior.succeeded:
            continue

        # Earlier failed/denied terminal or test runner -> skip trailing execution/mutating steps in same batch
        if prior.tool_name in {"terminal", "run_pytest"} and next_name in {
            "terminal",
            "run_pytest",
            "write_file",
            "edit_file",
        }:
            status_word = "denied" if prior.denied else "failed"
            return (
                True,
                (
                    f"Error [dependency_failed]: Skipped '{next_name}' because an earlier "
                    f"'{prior.tool_name}' call in this batch {status_word}."
                ),
            )

        # Earlier failed/denied filesystem mutation -> skip trailing terminal/run_pytest, or same-target file reads/edits
        if prior.tool_name in {"write_file", "edit_file"}:
            status_word = "denied" if prior.denied else "failed"
            if next_name in {"terminal", "run_pytest"}:
                return (
                    True,
                    (
                        f"Error [dependency_failed]: Skipped '{next_name}' because an earlier "
                        f"'{prior.tool_name}' call in this batch {status_word}."
                    ),
                )
            if (
                prior.target_path
                and next_target
                and next_target == prior.target_path
                and next_name in {"write_file", "edit_file", "read_file", "python_outline"}
            ):
                return (
                    True,
                    (
                        f"Error [dependency_failed]: Skipped '{next_name}' on the same target file "
                        f"because an earlier '{prior.tool_name}' in this batch {status_word}."
                    ),
                )

    return False, ""
