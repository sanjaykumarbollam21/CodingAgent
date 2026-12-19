from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import BaseMessage

from agent.approval_preview import FILESYSTEM_MUTATION_TOOLS
from agent.errors import redact_and_bound_error_text
from agent.recovery import compute_turn_anchor
from tools.filesystem import (
    DEFAULT_MAX_FILE_BYTES,
    FileSnapshot,
    PathSecurityError,
    StaleFileError,
    _assert_snapshot_matches,
    _atomic_write_text,
    _ensure_link_stays_inside_workdir,
    _is_reparse_link,
    _to_rel_posix,
    _walk_and_validate_ancestors,
    capture_file_snapshot_and_text,
    resolve_workspace_path,
)

ChangeOperation = Literal["created", "modified", "unchanged", "rolled_back"]

VALID_CHANGE_OPERATIONS: frozenset[str] = frozenset(
    {"created", "modified", "unchanged", "rolled_back"}
)
UNTRACKED_SIDE_EFFECT_TOOLS: frozenset[str] = frozenset({"terminal", "run_pytest"})

MAX_TRACKED_FILES_PER_TURN = 50
MAX_CHANGE_OUTPUT_CHARS = 4000
MAX_CHANGE_PATH_CHARS = 240

_DOTENV_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])\.env(?:\.[A-Za-z0-9_.\-]+)*(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _sanitize_change_text(
    raw: Any,
    *,
    max_chars: int = MAX_CHANGE_PATH_CHARS,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Mask dotenv tokens, redact secrets, and bound display text."""
    text = str(raw or "").replace("\r\n", "\n")
    text = _DOTENV_TOKEN_RE.sub("[protected-env]", text)
    return redact_and_bound_error_text(text, redact_fn=redact_fn, max_chars=max_chars)


def _normalize_path_key(rel_path: str) -> str:
    cleaned = rel_path.strip().replace("\\", "/")
    return cleaned.casefold() if os.name == "nt" else cleaned


def _classify_net_operation(
    before_status: str,
    before_sha256: str,
    after_status: str,
    after_sha256: str,
) -> ChangeOperation:
    """Classify net turn-level change from initial before-state to latest after-state."""
    if before_status == "missing" and after_status == "existing":
        return "created"
    if (
        before_status == "existing"
        and after_status == "existing"
        and before_sha256
        and before_sha256 == after_sha256
    ):
        return "unchanged"
    return "modified"


@dataclass(frozen=True)
class FileChangeRecord:
    """Immutable turn-level change record for one workspace file."""

    rel_path: str
    operation: ChangeOperation
    before_status: str
    after_status: str
    before_sha256: str = ""
    after_sha256: str = ""
    before_size: int = 0
    after_size: int = 0
    before_st_dev: int | None = None
    before_st_ino: int | None = None
    after_st_dev: int | None = None
    after_st_ino: int | None = None
    before_content: str | None = None
    tool_names: tuple[str, ...] = ()
    edit_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "operation": self.operation,
            "before_status": self.before_status,
            "after_status": self.after_status,
            "before_sha256": self.before_sha256,
            "after_sha256": self.after_sha256,
            "before_size": self.before_size,
            "after_size": self.after_size,
            "before_st_dev": self.before_st_dev,
            "before_st_ino": self.before_st_ino,
            "after_st_dev": self.after_st_dev,
            "after_st_ino": self.after_st_ino,
            "before_content": self.before_content,
            "tool_names": list(self.tool_names),
            "edit_count": self.edit_count,
        }

    def after_snapshot(self) -> FileSnapshot:
        """Build a FileSnapshot representing the agent's recorded post-edit state."""
        return FileSnapshot(
            rel_path=self.rel_path,
            status=self.after_status,  # type: ignore[arg-type]
            sha256=self.after_sha256,
            size=self.after_size,
            st_dev=self.after_st_dev,
            st_ino=self.after_st_ino,
        )

    @classmethod
    def from_dict(cls, raw: Any) -> FileChangeRecord | None:
        if not isinstance(raw, Mapping):
            return None
        rel_path = str(raw.get("rel_path", "")).strip()
        if not rel_path:
            return None
        raw_op = str(raw.get("operation", ""))
        if raw_op not in VALID_CHANGE_OPERATIONS:
            return None
        before_status = str(raw.get("before_status", "")).strip() or "unknown"
        after_status = str(raw.get("after_status", "")).strip() or "unknown"
        before_sha = str(raw.get("before_sha256", ""))
        after_sha = str(raw.get("after_sha256", ""))
        raw_bsize = raw.get("before_size", 0)
        raw_asize = raw.get("after_size", 0)
        before_size = raw_bsize if isinstance(raw_bsize, int) and not isinstance(raw_bsize, bool) and raw_bsize >= 0 else 0
        after_size = raw_asize if isinstance(raw_asize, int) and not isinstance(raw_asize, bool) and raw_asize >= 0 else 0
        raw_bdev = raw.get("before_st_dev")
        raw_bino = raw.get("before_st_ino")
        raw_adev = raw.get("after_st_dev")
        raw_aino = raw.get("after_st_ino")
        before_st_dev = raw_bdev if isinstance(raw_bdev, int) and not isinstance(raw_bdev, bool) else None
        before_st_ino = raw_bino if isinstance(raw_bino, int) and not isinstance(raw_bino, bool) else None
        after_st_dev = raw_adev if isinstance(raw_adev, int) and not isinstance(raw_adev, bool) else None
        after_st_ino = raw_aino if isinstance(raw_aino, int) and not isinstance(raw_aino, bool) else None
        raw_bcontent = raw.get("before_content")
        before_content = raw_bcontent if isinstance(raw_bcontent, str) else None
        raw_tools = raw.get("tool_names")
        tool_names: tuple[str, ...] = (
            tuple(str(t) for t in raw_tools if isinstance(t, str) and t.strip())
            if isinstance(raw_tools, Sequence) and not isinstance(raw_tools, (str, bytes))
            else ()
        )
        raw_cnt = raw.get("edit_count", 1)
        edit_count = raw_cnt if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool) and raw_cnt >= 1 else 1
        return cls(
            rel_path=rel_path[:MAX_CHANGE_PATH_CHARS],
            operation=raw_op,  # type: ignore[arg-type]
            before_status=before_status,
            after_status=after_status,
            before_sha256=before_sha,
            after_sha256=after_sha,
            before_size=before_size,
            after_size=after_size,
            before_st_dev=before_st_dev,
            before_st_ino=before_st_ino,
            after_st_dev=after_st_dev,
            after_st_ino=after_st_ino,
            before_content=before_content,
            tool_names=tool_names,
            edit_count=edit_count,
        )


@dataclass(frozen=True)
class TurnChangeState:
    """Bounded, turn-anchored record of agent-made file changes."""

    turn_anchor: str = "no-human"
    changes: tuple[FileChangeRecord, ...] = ()
    untracked_exec_tools: tuple[str, ...] = ()
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_anchor": self.turn_anchor,
            "changes": [c.to_dict() for c in self.changes],
            "untracked_exec_tools": list(self.untracked_exec_tools),
            "truncated": self.truncated,
        }

    @classmethod
    def from_dict(
        cls,
        raw: Any,
        *,
        expected_anchor: str | None = None,
    ) -> TurnChangeState:
        if not isinstance(raw, Mapping):
            return cls(turn_anchor=expected_anchor or "no-human")

        raw_anchor = str(raw.get("turn_anchor") or "no-human")
        if expected_anchor is not None and raw_anchor != expected_anchor:
            return cls(turn_anchor=expected_anchor)

        parsed_changes: list[FileChangeRecord] = []
        raw_changes = raw.get("changes")
        if isinstance(raw_changes, Sequence) and not isinstance(raw_changes, (str, bytes)):
            for entry in raw_changes[:MAX_TRACKED_FILES_PER_TURN]:
                rec = FileChangeRecord.from_dict(entry)
                if rec is not None:
                    parsed_changes.append(rec)

        untracked: list[str] = []
        raw_untracked = raw.get("untracked_exec_tools")
        if isinstance(raw_untracked, Sequence) and not isinstance(raw_untracked, (str, bytes)):
            for tool_name in raw_untracked:
                tstr = str(tool_name).strip()
                if tstr in UNTRACKED_SIDE_EFFECT_TOOLS and tstr not in untracked:
                    untracked.append(tstr)

        return cls(
            turn_anchor=expected_anchor or raw_anchor,
            changes=tuple(parsed_changes),
            untracked_exec_tools=tuple(untracked),
            truncated=bool(raw.get("truncated", False)),
        )


def sync_turn_change_state(
    raw_state: Any,
    messages: Sequence[BaseMessage],
) -> TurnChangeState:
    """Return TurnChangeState for the active user turn, resetting cleanly on new turns."""
    anchor = compute_turn_anchor(messages)
    return TurnChangeState.from_dict(raw_state, expected_anchor=anchor)


def record_file_change(
    state: TurnChangeState,
    *,
    rel_path: str,
    tool_name: str,
    before_snapshot: FileSnapshot,
    after_snapshot: FileSnapshot,
    before_content: str | None = None,
    redact_fn: Callable[[str], str] | None = None,
) -> TurnChangeState:
    """Record or merge a successful write_file/edit_file mutation into TurnChangeState."""
    if tool_name not in FILESYSTEM_MUTATION_TOOLS:
        return state

    display_path = _sanitize_change_text(
        after_snapshot.rel_path or before_snapshot.rel_path or rel_path,
        max_chars=MAX_CHANGE_PATH_CHARS,
        redact_fn=redact_fn,
    )
    if not display_path:
        return state

    target_key = _normalize_path_key(display_path)
    existing_list = list(state.changes)
    for idx, rec in enumerate(existing_list):
        if _normalize_path_key(rec.rel_path) == target_key:
            merged_tools = (
                rec.tool_names
                if tool_name in rec.tool_names
                else (*rec.tool_names, tool_name)
            )
            net_op = _classify_net_operation(
                rec.before_status,
                rec.before_sha256,
                after_snapshot.status,
                after_snapshot.sha256,
            )
            existing_list[idx] = FileChangeRecord(
                rel_path=rec.rel_path,
                operation=net_op,
                before_status=rec.before_status,
                after_status=after_snapshot.status,
                before_sha256=rec.before_sha256,
                after_sha256=after_snapshot.sha256,
                before_size=rec.before_size,
                after_size=after_snapshot.size,
                before_st_dev=rec.before_st_dev,
                before_st_ino=rec.before_st_ino,
                after_st_dev=after_snapshot.st_dev,
                after_st_ino=after_snapshot.st_ino,
                before_content=rec.before_content,
                tool_names=merged_tools,
                edit_count=rec.edit_count + 1,
            )
            return TurnChangeState(
                turn_anchor=state.turn_anchor,
                changes=tuple(existing_list),
                untracked_exec_tools=state.untracked_exec_tools,
                truncated=state.truncated,
            )

    if len(existing_list) >= MAX_TRACKED_FILES_PER_TURN:
        return TurnChangeState(
            turn_anchor=state.turn_anchor,
            changes=state.changes,
            untracked_exec_tools=state.untracked_exec_tools,
            truncated=True,
        )

    op = _classify_net_operation(
        before_snapshot.status,
        before_snapshot.sha256,
        after_snapshot.status,
        after_snapshot.sha256,
    )
    new_rec = FileChangeRecord(
        rel_path=display_path,
        operation=op,
        before_status=before_snapshot.status,
        after_status=after_snapshot.status,
        before_sha256=before_snapshot.sha256,
        after_sha256=after_snapshot.sha256,
        before_size=before_snapshot.size,
        after_size=after_snapshot.size,
        before_st_dev=before_snapshot.st_dev,
        before_st_ino=before_snapshot.st_ino,
        after_st_dev=after_snapshot.st_dev,
        after_st_ino=after_snapshot.st_ino,
        before_content=before_content if before_snapshot.status == "existing" else None,
        tool_names=(tool_name,),
        edit_count=1,
    )
    return TurnChangeState(
        turn_anchor=state.turn_anchor,
        changes=(*existing_list, new_rec),
        untracked_exec_tools=state.untracked_exec_tools,
        truncated=state.truncated,
    )


def record_untracked_execution(
    state: TurnChangeState,
    tool_name: str,
) -> TurnChangeState:
    """Record that terminal or run_pytest succeeded and may have untracked file side effects."""
    if tool_name not in UNTRACKED_SIDE_EFFECT_TOOLS:
        return state
    if tool_name in state.untracked_exec_tools:
        return state
    return TurnChangeState(
        turn_anchor=state.turn_anchor,
        changes=state.changes,
        untracked_exec_tools=(*state.untracked_exec_tools, tool_name),
        truncated=state.truncated,
    )


def format_turn_changes(
    state: TurnChangeState,
    *,
    max_chars: int = MAX_CHANGE_OUTPUT_CHARS,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Format bounded, secret-free current-turn file change summary for CLI display."""
    if not state.changes and not state.untracked_exec_tools:
        return "No files were modified by the agent in the current turn."

    lines: list[str] = []
    if state.changes:
        lines.append(f"Agent-modified files in current turn ({len(state.changes)}):")
        for idx, rec in enumerate(state.changes, start=1):
            safe_path = _sanitize_change_text(
                rec.rel_path,
                max_chars=MAX_CHANGE_PATH_CHARS,
                redact_fn=redact_fn,
            )
            tools_label = ", ".join(rec.tool_names) if rec.tool_names else "file_tool"
            edits_label = f"{rec.edit_count} edit" if rec.edit_count == 1 else f"{rec.edit_count} edits"
            extra_note = ""
            if rec.operation == "unchanged":
                extra_note = "; reverted to original content"
            elif rec.operation == "rolled_back":
                extra_note = (
                    "; rolled back (deleted)"
                    if rec.after_status == "missing"
                    else "; rolled back to original state"
                )
            lines.append(
                f"{idx}. [{rec.operation}] {safe_path} "
                f"({rec.before_size}B -> {rec.after_size}B; {tools_label}; {edits_label}{extra_note})"
            )
    else:
        lines.append("No files were modified via write_file/edit_file in the current turn.")

    if state.truncated:
        lines.append(
            f"Note: Additional changed files were omitted (limit {MAX_TRACKED_FILES_PER_TURN} files per turn)."
        )

    if state.untracked_exec_tools:
        tools_str = ", ".join(state.untracked_exec_tools)
        lines.append(
            f"Note: {tools_str} also ran in this turn; any file side effects from command/test execution are not tracked here."
        )

    rendered = "\n".join(lines)
    return _sanitize_change_text(rendered, max_chars=max_chars, redact_fn=redact_fn)



@dataclass(frozen=True)
class RollbackPlan:
    """Validated rollback preview before requesting explicit user confirmation."""

    allowed: bool
    rel_path: str
    action: Literal["delete", "restore", ""]
    preview: str = ""
    reason: str = ""


def _find_change_record(
    state: TurnChangeState,
    rel_posix: str,
) -> tuple[int, FileChangeRecord] | tuple[None, None]:
    target_key = _normalize_path_key(rel_posix)
    for idx, rec in enumerate(state.changes):
        if _normalize_path_key(rec.rel_path) == target_key:
            return idx, rec
    return None, None


def _updated_rolled_back_state(
    state: TurnChangeState,
    idx: int,
    rec: FileChangeRecord,
    post_snapshot: FileSnapshot,
) -> TurnChangeState:
    updated = list(state.changes)
    updated[idx] = FileChangeRecord(
        rel_path=rec.rel_path,
        operation="rolled_back",
        before_status=rec.before_status,
        after_status=post_snapshot.status,
        before_sha256=rec.before_sha256,
        after_sha256=post_snapshot.sha256,
        before_size=rec.before_size,
        after_size=post_snapshot.size,
        before_st_dev=rec.before_st_dev,
        before_st_ino=rec.before_st_ino,
        after_st_dev=post_snapshot.st_dev,
        after_st_ino=post_snapshot.st_ino,
        before_content=rec.before_content,
        tool_names=rec.tool_names,
        edit_count=rec.edit_count,
    )
    return TurnChangeState(
        turn_anchor=state.turn_anchor,
        changes=tuple(updated),
        untracked_exec_tools=state.untracked_exec_tools,
        truncated=state.truncated,
    )


def prepare_rollback(
    workdir: Path,
    state: TurnChangeState,
    raw_path: str,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    redact_fn: Callable[[str], str] | None = None,
) -> RollbackPlan:
    """Validate path security, tracked change eligibility, and after-snapshot freshness."""
    resolved_workdir = workdir.resolve()
    cleaned = str(raw_path or "").strip()
    if not cleaned:
        return RollbackPlan(
            allowed=False,
            rel_path="",
            action="",
            reason="Specify a workspace-relative file path to roll back.",
        )

    try:
        resolved = resolve_workspace_path(resolved_workdir, cleaned)
        _walk_and_validate_ancestors(resolved, resolved_workdir, cleaned)
        if _is_reparse_link(resolved):
            _ensure_link_stays_inside_workdir(resolved, resolved_workdir, cleaned)
    except PathSecurityError as exc:
        safe_err = _sanitize_change_text(str(exc), max_chars=400, redact_fn=redact_fn)
        return RollbackPlan(allowed=False, rel_path="", action="", reason=safe_err)

    rel_posix = _to_rel_posix(resolved, resolved_workdir)
    safe_rel = _sanitize_change_text(rel_posix, max_chars=MAX_CHANGE_PATH_CHARS, redact_fn=redact_fn)
    _, rec = _find_change_record(state, rel_posix)
    if rec is None:
        return RollbackPlan(
            allowed=False,
            rel_path=safe_rel,
            action="",
            reason=f"No tracked agent change found for '{safe_rel}' in the current turn.",
        )

    if rec.operation == "unchanged":
        return RollbackPlan(
            allowed=False,
            rel_path=safe_rel,
            action="",
            reason=f"'{safe_rel}' has no net agent changes in the current turn (unchanged); nothing to roll back.",
        )
    if rec.operation == "rolled_back":
        return RollbackPlan(
            allowed=False,
            rel_path=safe_rel,
            action="",
            reason=f"'{safe_rel}' was already rolled back in this turn.",
        )
    if rec.operation == "modified" and (rec.before_status != "existing" or rec.before_content is None):
        return RollbackPlan(
            allowed=False,
            rel_path=safe_rel,
            action="",
            reason=f"Original contents for '{safe_rel}' are unavailable; rollback cannot be performed.",
        )

    current, _ = capture_file_snapshot_and_text(
        resolved_workdir,
        rec.rel_path,
        max_file_bytes=max_file_bytes,
        read_text=False,
    )
    if current.status == "missing":
        return RollbackPlan(
            allowed=False,
            rel_path=safe_rel,
            action="",
            reason=f"Cannot roll back '{safe_rel}': file is currently missing on disk.",
        )

    try:
        _assert_snapshot_matches(
            resolved_workdir,
            rec.rel_path,
            rec.after_snapshot(),
            max_file_bytes=max_file_bytes,
            read_text=False,
        )
    except StaleFileError:
        return RollbackPlan(
            allowed=False,
            rel_path=safe_rel,
            action="",
            reason=(
                f"Refused rollback for '{safe_rel}': current file state differs from the agent's "
                "recorded after-snapshot (modified externally)."
            ),
        )

    if rec.operation == "created":
        return RollbackPlan(
            allowed=True,
            rel_path=safe_rel,
            action="delete",
            preview=(
                f"Target: {safe_rel}\n"
                f"Action: Delete agent-created file ({rec.after_size}B)"
            ),
        )

    return RollbackPlan(
        allowed=True,
        rel_path=safe_rel,
        action="restore",
        preview=(
            f"Target: {safe_rel}\n"
            f"Action: Restore previous contents ({rec.after_size}B -> {rec.before_size}B)"
        ),
    )


def execute_rollback(
    workdir: Path,
    state: TurnChangeState,
    raw_path: str,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    redact_fn: Callable[[str], str] | None = None,
) -> tuple[bool, str, TurnChangeState]:
    """Safely execute a validated rollback and return (success, message, updated_state)."""
    resolved_workdir = workdir.resolve()
    plan = prepare_rollback(
        resolved_workdir,
        state,
        raw_path,
        max_file_bytes=max_file_bytes,
        redact_fn=redact_fn,
    )
    if not plan.allowed:
        return False, plan.reason, state

    resolved = resolve_workspace_path(resolved_workdir, raw_path.strip())
    rel_posix = _to_rel_posix(resolved, resolved_workdir)
    idx, rec = _find_change_record(state, rel_posix)
    if idx is None or rec is None:
        return False, f"No tracked agent change found for '{plan.rel_path}' in the current turn.", state

    expected_after = rec.after_snapshot()
    try:
        if plan.action == "delete":
            _walk_and_validate_ancestors(resolved, resolved_workdir, rec.rel_path)
            if _is_reparse_link(resolved):
                _ensure_link_stays_inside_workdir(resolved, resolved_workdir, rec.rel_path)
            _assert_snapshot_matches(
                resolved_workdir,
                rec.rel_path,
                expected_after,
                max_file_bytes=max_file_bytes,
                read_text=False,
            )
            resolved.unlink()
            post_snap = FileSnapshot(rel_path=rec.rel_path, status="missing")
            return (
                True,
                f"Rolled back '{plan.rel_path}' (deleted agent-created file).",
                _updated_rolled_back_state(state, idx, rec, post_snap),
            )

        assert rec.before_content is not None
        if rec.before_sha256:
            expected_before_sha = hashlib.sha256(rec.before_content.encode("utf-8")).hexdigest()
            if expected_before_sha != rec.before_sha256:
                return (
                    False,
                    (
                        f"Refused rollback for '{plan.rel_path}': stored original content "
                        "does not match the original snapshot SHA-256."
                    ),
                    state,
                )
        pre_rollback_snap, _ = capture_file_snapshot_and_text(
            resolved_workdir,
            rec.rel_path,
            max_file_bytes=max_file_bytes,
            read_text=False,
        )
        if (
            pre_rollback_snap.status != expected_after.status
            or pre_rollback_snap.size != expected_after.size
            or pre_rollback_snap.sha256 != expected_after.sha256
            or (
                expected_after.st_dev is not None
                and pre_rollback_snap.st_dev is not None
                and pre_rollback_snap.st_dev != expected_after.st_dev
            )
            or (
                expected_after.st_ino is not None
                and pre_rollback_snap.st_ino is not None
                and pre_rollback_snap.st_ino != expected_after.st_ino
            )
        ):
            raise StaleFileError(
                f"Error: {rec.rel_path} changed on disk before rollback write."
            )
        _atomic_write_text(
            resolved,
            rec.before_content,
            resolved_workdir,
            expected_snapshot=expected_after,
            raw_path=rec.rel_path,
            max_file_bytes=max_file_bytes,
        )
        post_snap, _ = capture_file_snapshot_and_text(
            resolved_workdir,
            rec.rel_path,
            max_file_bytes=max_file_bytes,
            read_text=False,
        )
        if rec.before_sha256 and post_snap.sha256 != rec.before_sha256:
            return (
                False,
                (
                    f"Rollback verification failed for '{plan.rel_path}': restored file "
                    "SHA-256 does not match the original snapshot; "
                    f"'{plan.rel_path}' may have been modified externally or be in an uncertain state "
                    "and was left untouched."
                ),
                state,
            )
        return (
            True,
            f"Rolled back '{plan.rel_path}' to its previous contents.",
            _updated_rolled_back_state(state, idx, rec, post_snap),
        )
    except StaleFileError:
        return (
            False,
            (
                f"Refused rollback for '{plan.rel_path}': current file state differs from the agent's "
                "recorded after-snapshot (modified externally)."
            ),
            state,
        )
    except (PathSecurityError, OSError, ValueError) as exc:
        safe_err = _sanitize_change_text(str(exc), max_chars=400, redact_fn=redact_fn)
        return False, f"Rollback failed for '{plan.rel_path}': {safe_err}", state
