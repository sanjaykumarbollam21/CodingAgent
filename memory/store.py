from __future__ import annotations

import re
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from langchain.tools import tool

from tools.filesystem import (
    PathSecurityError,
    _atomic_write_text,
    _ensure_safe_parent_dirs,
    _read_text_safely,
    resolve_workspace_path,
)

MAX_MEMORY_NOTE_CHARS = 500
MAX_MEMORY_FILE_BYTES = 64 * 1024
MAX_CLAUDE_FILE_BYTES = 64 * 1024
MAX_MEMORY_ENTRIES = 200

_MEMORY_WRITE_LOCK = threading.RLock()

_TOKEN_PREFIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"tvly-[0-9A-Za-z\-_]{12,}"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{16,}"),
    re.compile(r"\bgh[pousr]_[0-9A-Za-z]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bBearer\s+[0-9A-Za-z._\-]{16,}", re.IGNORECASE),
)

_CREDENTIAL_ASSIGNMENT_PATTERN = re.compile(
    r"(?:^|[^A-Za-z0-9_])"
    r"([A-Za-z0-9_]*(?:api[_-]?key|secret(?:[_-]?key|[_-]?token)?|"
    r"access[_-]?token|auth[_-]?token|auth[_-]?secret|private[_-]?key|"
    r"password|passwd|[_-]pass|token)|tavilyAPI)"
    r"\s*[:=]\s*(['\"]?)([^\s'\",;]+)\2",
    re.IGNORECASE,
)

_PROSE_SECRET_PATTERN = re.compile(
    r"\b(?:api[ _-]?key|secret|token|password)\s+is\s+(['\"]?)([A-Za-z0-9._\-/+=]{6,})\1",
    re.IGNORECASE,
)

_NON_SECRET_LITERALS: frozenset[str] = frozenset(
    {
        "",
        "none",
        "null",
        "nil",
        "true",
        "false",
        "empty",
        "unset",
        "changeme",
        "replace_me",
        "replace-me",
        "***",
        "...",
        "redacted",
        "[redacted]",
        "your-google-gemini-api-key",
        "your-tavily-api-key",
        "your-assemblyai-api-key",
        "your_google_gemini_api_key",
        "your_tavily_api_key",
        "your_assemblyai_api_key",
    }
)


def _is_placeholder_value(value: str) -> bool:
    """Return True only for explicit non-secret literals or documented placeholders."""
    stripped = value.strip()
    lowered = stripped.casefold()
    if lowered in _NON_SECRET_LITERALS or lowered.rstrip(".") in _NON_SECRET_LITERALS:
        return True
    if re.fullmatch(r"<[A-Za-z0-9_.\-]+>", stripped):
        return True
    return bool(re.fullmatch(r"\*{3,}", stripped))


def contains_secret(text: str, known_secrets: Sequence[str] = ()) -> bool:
    """Return True if text contains a known secret or common credential pattern."""
    for secret in known_secrets:
        if secret and len(secret) >= 8 and secret in text:
            return True
    if any(pattern.search(text) for pattern in _TOKEN_PREFIX_PATTERNS):
        return True
    for match in _CREDENTIAL_ASSIGNMENT_PATTERN.finditer(text):
        if not _is_placeholder_value(match.group(3)):
            return True
    for match in _PROSE_SECRET_PATTERN.finditer(text):
        if not _is_placeholder_value(match.group(2)):
            return True
    return False


def normalize_memory_note(note: str) -> str:
    """Collapse multi-line whitespace and strip a leading bullet prefix."""
    collapsed = " ".join(note.split())
    if collapsed in {"-", "*"}:
        return ""
    if collapsed.startswith(("- ", "* ")):
        collapsed = collapsed[2:].strip()
    return collapsed


def _extract_normalized_entries(content: str) -> list[str]:
    """Extract normalized comparison keys for existing entries in MEMORY.md."""
    entries: list[str] = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("- ", "* ")):
            line = line[2:].strip()
        if line:
            entries.append(" ".join(line.split()).casefold())
    return entries


def load_context_file(
    workdir: Path,
    filename: str,
    *,
    missing_fallback: str,
    max_bytes: int = MAX_CLAUDE_FILE_BYTES,
) -> str:
    """Safely read a workspace instruction/memory file without crashing on errors."""
    resolved_workdir = workdir.resolve()
    try:
        resolved = resolve_workspace_path(resolved_workdir, filename)
    except PathSecurityError as exc:
        return f"[Warning: {filename} could not be loaded safely: {exc}]"

    if not resolved.exists():
        return missing_fallback

    try:
        text = _read_text_safely(resolved, filename, resolved_workdir, max_bytes)
        stripped = text.strip()
        return stripped if stripped else missing_fallback
    except IsADirectoryError:
        return f"[Warning: {filename} is a directory and was ignored.]"
    except ValueError as exc:
        return f"[Warning: {filename} is unreadable or invalid: {exc}]"
    except OSError as exc:
        return f"[Warning: {filename} could not be read: {exc}]"


def load_project_instructions(workdir: Path) -> str:
    """Safely load CLAUDE.md instructions from the workspace."""
    return load_context_file(
        workdir,
        "CLAUDE.md",
        missing_fallback="No rules yet.",
        max_bytes=MAX_CLAUDE_FILE_BYTES,
    )


def load_memory_notes(workdir: Path) -> str:
    """Safely load MEMORY.md notes from the workspace."""
    return load_context_file(
        workdir,
        "MEMORY.md",
        missing_fallback="No notes yet.",
        max_bytes=MAX_MEMORY_FILE_BYTES,
    )


def append_memory(
    workdir: Path,
    note: object,
    *,
    filename: str = "MEMORY.md",
    known_secrets: Sequence[str] = (),
    known_secrets_fn: Callable[[], Sequence[str]] | None = None,
    max_note_chars: int = MAX_MEMORY_NOTE_CHARS,
    max_file_bytes: int = MAX_MEMORY_FILE_BYTES,
    max_entries: int = MAX_MEMORY_ENTRIES,
) -> str:
    """Validate and atomically append a memory note to MEMORY.md inside workdir."""
    if not isinstance(note, str):
        return "Error: memory note must be a string."

    cleaned = normalize_memory_note(note)
    if not cleaned:
        return "Error: memory note must not be empty."

    if len(cleaned) > max_note_chars:
        return (
            f"Error: memory note is too long ({len(cleaned)} chars; "
            f"max {max_note_chars} chars)."
        )

    effective_secrets = tuple(known_secrets) + (
        tuple(known_secrets_fn()) if known_secrets_fn is not None else ()
    )
    if contains_secret(cleaned, effective_secrets):
        return (
            "Error: memory note appears to contain a secret or credential "
            "and was not saved."
        )

    resolved_workdir = workdir.resolve()
    try:
        resolved = resolve_workspace_path(resolved_workdir, filename)
    except PathSecurityError as exc:
        return str(exc)

    with _MEMORY_WRITE_LOCK:
        existing_content = ""
        if resolved.exists():
            try:
                existing_content = _read_text_safely(
                    resolved, filename, resolved_workdir, max_file_bytes
                )
            except (PathSecurityError, IsADirectoryError, ValueError, OSError) as exc:
                msg = str(exc)
                return msg if msg.startswith("Error:") else f"Error: {msg}"

            existing_entries = _extract_normalized_entries(existing_content)
            if cleaned.casefold() in existing_entries:
                return "Memory already saved (duplicate skipped)."
            if len(existing_entries) >= max_entries:
                return (
                    f"Error: {filename} has reached the maximum of "
                    f"{max_entries} entries."
                )

        prefix = existing_content
        if prefix and not prefix.endswith("\n"):
            prefix += "\n"
        updated_content = f"{prefix}- {cleaned}\n"

        if len(updated_content.encode("utf-8")) > max_file_bytes:
            return (
                f"Error: {filename} would exceed maximum allowed size "
                f"({max_file_bytes} bytes)."
            )

        try:
            _ensure_safe_parent_dirs(resolved, resolved_workdir, filename)
            _atomic_write_text(resolved, updated_content, resolved_workdir)
        except (PathSecurityError, IsADirectoryError, NotADirectoryError, ValueError, OSError) as exc:
            msg = str(exc)
            return msg if msg.startswith("Error:") else f"Error: {msg}"

    return "Saved 1 memory."


def create_save_memory_tool(
    workdir: Path,
    *,
    known_secrets: Sequence[str] = (),
    known_secrets_fn: Callable[[], Sequence[str]] | None = None,
    max_note_chars: int = MAX_MEMORY_NOTE_CHARS,
    max_file_bytes: int = MAX_MEMORY_FILE_BYTES,
    max_entries: int = MAX_MEMORY_ENTRIES,
):
    """Create the save_memory LangChain tool bound safely to workdir."""
    resolved_workdir = workdir.resolve()

    @tool("save_memory")
    def save_memory(note: str) -> str:
        """Save one short note to remember in future conversations,
        like a preference or a correction from the user."""
        return append_memory(
            resolved_workdir,
            note,
            known_secrets=known_secrets,
            known_secrets_fn=known_secrets_fn,
            max_note_chars=max_note_chars,
            max_file_bytes=max_file_bytes,
            max_entries=max_entries,
        )

    return save_memory
