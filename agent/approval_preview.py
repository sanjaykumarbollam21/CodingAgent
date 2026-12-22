from __future__ import annotations

import difflib
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tools.filesystem import (
    DEFAULT_MAX_FILE_BYTES,
    FileSnapshot,
    PathSecurityError,
    _to_rel_posix,
    capture_file_snapshot_and_text,
    is_protected_dotenv_name,
    resolve_workspace_path,
)

MAX_PREVIEW_LINES = 60
MAX_PREVIEW_CHARS = 3500
FILESYSTEM_MUTATION_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file"})

_DEFAULT_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"tvly-[0-9A-Za-z\-_]{12,}"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{16,}"),
    re.compile(r"\bgh[pousr]_[0-9A-Za-z]{20,}"),
    re.compile(r"\bgithub_pat_[0-9A-Za-z_]{20,}"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bBearer\s+[0-9A-Za-z._\-]{16,}", re.IGNORECASE),
)

_SENSITIVE_ASSIGNMENT_PATTERN = re.compile(
    r"([A-Za-z0-9_]*(?:api[_-]?key|secret(?:[_-]?key|[_-]?token)?|"
    r"access[_-]?token|auth[_-]?token|auth[_-]?secret|private[_-]?key|"
    r"password|passwd)\s*[:=]\s*['\"]?)([^\s'\",;]+)",
    re.IGNORECASE,
)

_NON_SECRET_PLACEHOLDERS = frozenset(
    {"", "none", "null", "true", "false", "[redacted]", "redacted", "***"}
)


def default_redact_text(text: str) -> str:
    """Redact recognized token prefixes and non-placeholder credential assignments."""
    redacted = text
    for pattern in _DEFAULT_SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)

    def _mask_assignment(match: re.Match[str]) -> str:
        val = match.group(2)
        if val.strip().casefold() in _NON_SECRET_PLACEHOLDERS or val.startswith("<") and val.endswith(">"):
            return match.group(0)
        return f"{match.group(1)}[REDACTED]"

    return _SENSITIVE_ASSIGNMENT_PATTERN.sub(_mask_assignment, redacted)


def is_dotenv_path(rel_path: str, raw_path: str = "") -> bool:
    """Return True if any path component is a protected .env or .env.* name (case-insensitive)."""
    for candidate in (rel_path, raw_path):
        cleaned = candidate.strip().replace("\\", "/")
        if not cleaned:
            continue
        for part in cleaned.split("/"):
            if part and is_protected_dotenv_name(part):
                return True
    return False


def normalize_conflict_path(workdir: Path, raw_path: str) -> str:
    """Normalize a workspace target path deterministically for same-file conflict detection."""
    resolved_workdir = workdir.resolve()
    try:
        resolved = resolve_workspace_path(resolved_workdir, raw_path)
        norm = _to_rel_posix(resolved, resolved_workdir)
    except PathSecurityError:
        norm = raw_path.strip().replace("\\", "/").lstrip("./")
    return norm.casefold() if os.name == "nt" else norm


def detect_same_file_conflicts(
    workdir: Path,
    calls: Sequence[Mapping[str, Any]],
) -> set[str]:
    """Return normalized paths targeted by multiple filesystem mutation calls in calls."""
    counts: dict[str, int] = {}
    for call in calls:
        name = str(call.get("name") or call.get("tool") or "")
        if name not in FILESYSTEM_MUTATION_TOOLS:
            continue
        raw_args = call.get("args")
        args: Mapping[str, Any] = raw_args if isinstance(raw_args, Mapping) else {}
        norm = normalize_conflict_path(workdir, str(args.get("file_path", "")))
        counts[norm] = counts.get(norm, 0) + 1
    return {path for path, cnt in counts.items() if cnt > 1}


def _apply_redaction(
    text: str,
    redact_fn: Callable[[str], str] | None,
) -> str:
    out = default_redact_text(text)
    if redact_fn is not None:
        out = redact_fn(out)
    return out


def _bound_preview_lines(
    header_lines: list[str],
    body_lines: list[str],
    *,
    max_lines: int = MAX_PREVIEW_LINES,
    max_chars: int = MAX_PREVIEW_CHARS,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Redact and bound preview lines cleanly without exceeding line or character caps."""
    safe_headers = [_apply_redaction(line, redact_fn) for line in header_lines]
    safe_body = [_apply_redaction(line, redact_fn) for line in body_lines]
    trunc_notice = f"... (preview truncated at {max_lines} lines / {max_chars} chars)"

    all_lines = [*safe_headers, *safe_body]
    kept: list[str] = []
    truncated = False
    total_chars = 0
    reserve = len(trunc_notice) + 1

    for idx, line in enumerate(all_lines):
        if len(kept) >= max_lines:
            truncated = True
            break
        remaining = len(all_lines) - idx - 1
        needed_reserve = reserve if remaining > 0 else 0
        line_cost = len(line) + (1 if kept else 0)
        if total_chars + line_cost + needed_reserve > max_chars:
            if not kept:
                budget = max(20, max_chars - reserve)
                kept.append(line[: max(1, budget - 3)] + "...")
                total_chars = len(kept[0])
            truncated = True
            break
        kept.append(line)
        total_chars += line_cost

    if truncated:
        kept.append(trunc_notice)

    result = "\n".join(kept)
    if len(result) > max_chars:
        result = result[: max(1, max_chars - 3)].rstrip() + "..."
    return result


def build_approval_preview(
    workdir: Path,
    call: Mapping[str, Any],
    *,
    redact_fn: Callable[[str], str] | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_lines: int = MAX_PREVIEW_LINES,
    max_chars: int = MAX_PREVIEW_CHARS,
) -> tuple[FileSnapshot, str | None]:
    """Capture a safe FileSnapshot and human-readable unified diff preview for write_file/edit_file."""
    tool_name = str(call.get("name") or call.get("tool") or "")
    if tool_name not in FILESYSTEM_MUTATION_TOOLS:
        return FileSnapshot(rel_path="", status="missing"), None

    raw_args = call.get("args")
    args: Mapping[str, Any] = raw_args if isinstance(raw_args, Mapping) else {}
    file_path = str(args.get("file_path", ""))

    snapshot, existing_text = capture_file_snapshot_and_text(
        workdir,
        file_path,
        max_file_bytes=max_file_bytes,
        read_text=True,
    )
    rel_display = snapshot.rel_path or _apply_redaction(file_path, redact_fn)

    if snapshot.status == "blocked":
        msg = _bound_preview_lines(
            [f"Target: {file_path}", "Operation: BLOCKED", _apply_redaction(snapshot.error, redact_fn)],
            [],
            max_lines=max_lines,
            max_chars=max_chars,
            redact_fn=redact_fn,
        )
        return snapshot, msg

    if snapshot.status == "directory":
        msg = _bound_preview_lines(
            [f"Target: {rel_display}", "Operation: INVALID (target is a directory, not a file)"],
            [],
            max_lines=max_lines,
            max_chars=max_chars,
            redact_fn=redact_fn,
        )
        return snapshot, msg

    if snapshot.status == "unreadable":
        msg = _bound_preview_lines(
            [f"Target: {rel_display}", "Operation: UNREADABLE", _apply_redaction(snapshot.error, redact_fn)],
            [],
            max_lines=max_lines,
            max_chars=max_chars,
            redact_fn=redact_fn,
        )
        return snapshot, msg

    if tool_name == "write_file":
        text = str(args.get("text", ""))
        append = bool(args.get("append", False))

        if is_dotenv_path(rel_display, file_path):
            op = "APPEND" if (append and snapshot.status == "existing") else (
                "CREATE" if snapshot.status == "missing" else "REPLACE"
            )
            msg = _bound_preview_lines(
                [
                    f"Target: {rel_display}",
                    f"Operation: {op} (.env* file; {len(text)} chars)",
                    "[Sensitive dotenv file: contents and diff suppressed from preview.]",
                ],
                [],
                max_lines=max_lines,
                max_chars=max_chars,
                redact_fn=redact_fn,
            )
            return snapshot, msg

        if append and snapshot.status == "existing" and existing_text is not None:
            existing_lines = existing_text.splitlines()
            appended_lines = text.replace("\r\n", "\n").splitlines()
            context = [f" {line}" for line in existing_lines[-3:]]
            added = [f"+{line}" for line in appended_lines] if appended_lines else ["+ (empty append)"]
            msg = _bound_preview_lines(
                [f"Target: {rel_display}", f"Operation: APPEND (+{len(text)} chars)"],
                [*context, *added],
                max_lines=max_lines,
                max_chars=max_chars,
                redact_fn=redact_fn,
            )
            return snapshot, msg

        if snapshot.status == "missing":
            proposed_lines = text.replace("\r\n", "\n").splitlines()
            body = (
                ["--- /dev/null", f"+++ b/{rel_display}", *(f"+{line}" for line in proposed_lines)]
                if proposed_lines
                else ["--- /dev/null", f"+++ b/{rel_display}", "(empty file)"]
            )
            msg = _bound_preview_lines(
                [f"Target: {rel_display}", f"Operation: CREATE ({len(text)} chars)"],
                body,
                max_lines=max_lines,
                max_chars=max_chars,
                redact_fn=redact_fn,
            )
            return snapshot, msg

        if snapshot.status == "existing" and existing_text is not None:
            proposed = text.replace("\r\n", "\n")
            if existing_text == proposed:
                msg = _bound_preview_lines(
                    [f"Target: {rel_display}", "Operation: REPLACE (no content changes)"],
                    [],
                    max_lines=max_lines,
                    max_chars=max_chars,
                    redact_fn=redact_fn,
                )
                return snapshot, msg

            diff_lines = list(
                difflib.unified_diff(
                    existing_text.splitlines(),
                    proposed.splitlines(),
                    fromfile=f"a/{rel_display}",
                    tofile=f"b/{rel_display}",
                    n=3,
                    lineterm="",
                )
            )
            msg = _bound_preview_lines(
                [f"Target: {rel_display}", f"Operation: REPLACE ({len(text)} chars)"],
                diff_lines,
                max_lines=max_lines,
                max_chars=max_chars,
                redact_fn=redact_fn,
            )
            return snapshot, msg

        # binary or oversized existing target on write_file replace/append
        note = (
            "Append will fail because existing file is binary or oversized."
            if append
            else f"Existing file is {snapshot.status}; unified diff unavailable."
        )
        msg = _bound_preview_lines(
            [f"Target: {rel_display}", f"Operation: REPLACE ({snapshot.status} target)", note],
            [],
            max_lines=max_lines,
            max_chars=max_chars,
            redact_fn=redact_fn,
        )
        return snapshot, msg

    # edit_file
    old_text = str(args.get("old_text", ""))
    new_text = str(args.get("new_text", ""))
    replace_all = bool(args.get("replace_all", False))

    if is_dotenv_path(rel_display, file_path):
        msg = _bound_preview_lines(
            [
                f"Target: {rel_display}",
                f"Operation: EDIT (replace_all={replace_all})",
                "[Sensitive dotenv file: contents and diff suppressed from preview.]",
            ],
            [],
            max_lines=max_lines,
            max_chars=max_chars,
            redact_fn=redact_fn,
        )
        return snapshot, msg

    if snapshot.status == "missing":
        msg = _bound_preview_lines(
            [
                f"Target: {rel_display}",
                "Operation: EDIT (warning: target file does not exist; edit_file will fail)",
            ],
            [],
            max_lines=max_lines,
            max_chars=max_chars,
            redact_fn=redact_fn,
        )
        return snapshot, msg

    if snapshot.status in {"binary", "oversized"} or existing_text is None:
        msg = _bound_preview_lines(
            [
                f"Target: {rel_display}",
                f"Operation: EDIT (warning: existing file is {snapshot.status}; diff unavailable and edit_file will fail)",
            ],
            [],
            max_lines=max_lines,
            max_chars=max_chars,
            redact_fn=redact_fn,
        )
        return snapshot, msg

    if not old_text:
        msg = _bound_preview_lines(
            [f"Target: {rel_display}", "Operation: EDIT (warning: old_text is empty; edit_file will reject)"],
            [],
            max_lines=max_lines,
            max_chars=max_chars,
            redact_fn=redact_fn,
        )
        return snapshot, msg

    count = existing_text.count(old_text)
    if count == 0:
        msg = _bound_preview_lines(
            [
                f"Target: {rel_display}",
                "Operation: EDIT (warning: old_text not found; execution will fail without modifying disk)",
            ],
            [],
            max_lines=max_lines,
            max_chars=max_chars,
            redact_fn=redact_fn,
        )
        return snapshot, msg

    if count > 1 and not replace_all:
        msg = _bound_preview_lines(
            [
                f"Target: {rel_display}",
                f"Operation: EDIT (warning: old_text matched {count} times; execution will fail unless replace_all=True)",
            ],
            [],
            max_lines=max_lines,
            max_chars=max_chars,
            redact_fn=redact_fn,
        )
        return snapshot, msg

    updated = existing_text.replace(old_text, new_text)
    diff_lines = list(
        difflib.unified_diff(
            existing_text.splitlines(),
            updated.splitlines(),
            fromfile=f"a/{rel_display}",
            tofile=f"b/{rel_display}",
            n=3,
            lineterm="",
        )
    )
    mode_desc = f"{count} replacement{'s' if count != 1 else ''}" + (
        ", replace_all=True" if replace_all else ""
    )
    msg = _bound_preview_lines(
        [f"Target: {rel_display}", f"Operation: EDIT ({mode_desc})"],
        diff_lines,
        max_lines=max_lines,
        max_chars=max_chars,
        redact_fn=redact_fn,
    )
    return snapshot, msg
