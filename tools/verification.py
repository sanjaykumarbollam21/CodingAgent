"""Verification core models, pure failure diagnostic parsers, and static syntax checks.

Phase 8C.1 provides the foundational verification subsystem:
- Immutable, validated, deterministically serializable verification result models.
- Centralized diagnostic, path, excerpt, scan-size, and output-character limits.
- Pure parsers for Pytest, Pyright JSON, Ruff JSON, and generic fallback outputs.
- Workspace-confined, static AST-only Python syntax validation (`verify_syntax`).

No subprocess execution, code execution (`compile`/`exec`/`eval`/`importlib`),
bytecode writing, or automatic repair happens in this module.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import ntpath
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, get_args

from langchain_core.tools import BaseTool, tool
from pydantic import StrictInt, StrictStr

from agent.approval_preview import default_redact_text
from tools.filesystem import (
    DEFAULT_IGNORED_DIRS,
    DEFAULT_MAX_FILE_BYTES,
    PathSecurityError,
    _is_reparse_link,
    _read_text_safely,
    _to_rel_posix,
    _walk_and_validate_ancestors,
    is_protected_dotenv_name,
    is_protected_dotenv_path,
    resolve_workspace_path,
)
from tools.repo_index import (
    DEFAULT_MAX_INDEX_FILES,
    DEFAULT_SCAN_DEADLINE_SECONDS,
    MAX_INDEX_FILES_LIMIT,
)
from tools.terminal import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_MAX_TIMEOUT_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    _read_stream_bounded,
    _terminate_process_tree,
    build_restricted_env,
)

# ---------------------------------------------------------------------------
# Explicit verification taxonomies & centralized bounds
# ---------------------------------------------------------------------------

CheckKind = Literal["syntax", "imports", "pytest", "pyright", "ruff", "custom"]
CheckOutcome = Literal[
    "passed",
    "failed",
    "timed_out",
    "tool_unavailable",
    "invalid_configuration",
    "infrastructure_error",
    "skipped_budget",
]
DiagnosticCategory = Literal[
    "syntax_error",
    "import_error",
    "assertion_failure",
    "collection_error",
    "dependency_error",
    "lint_violation",
    "type_error",
    "timeout",
    "infrastructure_failure",
    "unknown_failure",
]
SuiteStatus = Literal["passed", "failed", "partial"]

CHECK_KINDS: frozenset[str] = frozenset(get_args(CheckKind))
CHECK_OUTCOMES: frozenset[str] = frozenset(get_args(CheckOutcome))
DIAGNOSTIC_CATEGORIES: frozenset[str] = frozenset(get_args(DiagnosticCategory))
SUITE_STATUSES: frozenset[str] = frozenset(get_args(SuiteStatus))

MAX_DIAGNOSTICS_PER_CHECK: int = 20
MAX_DIAGNOSTICS_PER_SUITE: int = 40
MAX_DIAGNOSTIC_MESSAGE_CHARS: int = 240
MAX_DIAGNOSTIC_PATH_CHARS: int = 200
MAX_VERIFY_EXCERPT_CHARS: int = 1200
MAX_VERIFY_OUTPUT_CHARS: int = 8000
MAX_VERIFY_CODE_CHARS: int = 40
MAX_VERIFY_COMMAND_LABEL_CHARS: int = 120
MAX_VERIFY_SUMMARY_CHARS: int = 400
MAX_PYTEST_KEYWORD_CHARS: int = 120
MAX_PYTEST_MAXFAIL: int = 100
MAX_RUFF_SELECT_CODES: int = 20

_RUFF_RULE_CODE_RE = re.compile(r"^[A-Z]{1,8}[0-9]{0,5}$")

MAX_SYNTAX_SCAN_FILES: int = DEFAULT_MAX_INDEX_FILES
MAX_SYNTAX_SCAN_FILES_LIMIT: int = MAX_INDEX_FILES_LIMIT
DEFAULT_SYNTAX_SCAN_DEADLINE_SECONDS: float = DEFAULT_SCAN_DEADLINE_SECONDS
MAX_SYNTAX_SCAN_DEADLINE_SECONDS: float = 30.0
MAX_EXPLICIT_SYNTAX_PATHS: int = 200

PYTHON_SYNTAX_EXTENSIONS: frozenset[str] = frozenset({".py", ".pyi"})

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_DOTENV_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])\.env(?:\.[A-Za-z0-9_.\-]+)*(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_WIN_PATH_CHAR = r"(?:[^\s\\/'\"`<>|;,\)\]:!?]|\([^\s\\/'\"`<>|;,\)\]:]+\))"
_WIN_PATH_STOP_WORDS = r"(?!and |or |at |in |on |from |to |with |is |was |for )"
_WIN_DIR_SEG = rf"{_WIN_PATH_CHAR}+(?:[ ]+{_WIN_PATH_STOP_WORDS}{_WIN_PATH_CHAR}+){{0,4}}[\\/]"
_WIN_TAIL = rf"(?:{_WIN_PATH_CHAR}+(?:[ ]+{_WIN_PATH_STOP_WORDS}{_WIN_PATH_CHAR}+){{0,4}}\.[A-Za-z0-9_]{{1,10}}|{_WIN_PATH_CHAR}*)"
_WINDOWS_ABS_PATH_RE = re.compile(
    rf"(?<![A-Za-z0-9_])[A-Za-z]:[\\/](?:{_WIN_DIR_SEG})*{_WIN_TAIL}"
)
_UNC_PATH_RE = re.compile(
    rf"\\\\[^\s\\/'\"`<>|;,\)\]:!?]+(?:[\\/](?:{_WIN_DIR_SEG})*{_WIN_TAIL})?"
)
_POSIX_ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:.=-])/(?:Users|home|etc|var|tmp|opt|usr|root|mnt|srv|private|Volumes|Library|System|Applications|[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+)"
)


# ---------------------------------------------------------------------------
# Sanitization & deterministic bounding helpers
# ---------------------------------------------------------------------------


def _strip_control_chars(text: str, *, preserve_newlines: bool = True) -> str:
    """Normalize line endings and strip unsafe terminal/NUL control characters."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", normalized)
    if not preserve_newlines:
        cleaned = " ".join(cleaned.splitlines())
    return cleaned


def _truncate_text(text: str, max_chars: int, *, suffix: str = "...") -> str:
    """Deterministically bound a string to max_chars."""
    if max_chars < 1:
        return ""
    if len(text) <= max_chars:
        return text
    if len(suffix) >= max_chars:
        return text[:max_chars]
    budget = max_chars - len(suffix)
    return text[:budget].rstrip() + suffix


def _bound_output(text: str, max_chars: int, *, notice: str | None = None) -> str:
    """Deterministically cap formatted verification output within max_chars."""
    if max_chars < 1:
        return ""
    if len(text) <= max_chars:
        return text
    suffix = notice if notice is not None else f"\n... [output truncated at {max_chars} chars]"
    if len(suffix) >= max_chars:
        return text[:max_chars]
    budget = max_chars - len(suffix)
    return text[:budget].rstrip() + suffix


def _apply_secret_redaction(
    text: str,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Apply default credential redaction plus any caller-provided secret redactor."""
    redacted = default_redact_text(text)
    if redact_fn is not None:
        redacted = redact_fn(redacted)
    return redacted


def _normalize_workspace_prefix(
    raw_path_token: str,
    resolved_workdir: Path | None,
) -> str:
    """Replace an absolute path token with workspace-relative POSIX or [external-path]."""
    if _DOTENV_TOKEN_RE.search(raw_path_token):
        return "[protected-env]"

    if resolved_workdir is not None:
        stripped = raw_path_token.rstrip(".,:;)")
        trailing = raw_path_token[len(stripped) :]
        try:
            candidate = Path(stripped).resolve(strict=False)
            if candidate.is_relative_to(resolved_workdir):
                if is_protected_dotenv_path(candidate, resolved_workdir, stripped):
                    return "[protected-env]" + trailing
                rel = candidate.relative_to(resolved_workdir).as_posix() or "."
                if _DOTENV_TOKEN_RE.search(rel):
                    return "[protected-env]" + trailing
                return rel + trailing
        except (OSError, ValueError):
            pass

    return "[external-path]"


def _sanitize_text(
    text: str,
    *,
    workdir: Path | None = None,
    redact_fn: Callable[[str], str] | None = None,
    max_chars: int = MAX_VERIFY_EXCERPT_CHARS,
    preserve_newlines: bool = True,
) -> str:
    """Redact secrets, mask dotenv tokens and external paths, and bound length."""
    if not isinstance(text, str):
        raise TypeError("text value must be a string.")
    resolved_workdir = workdir.resolve(strict=False) if workdir is not None else None

    cleaned = _strip_control_chars(text, preserve_newlines=preserve_newlines)
    cleaned = _apply_secret_redaction(cleaned, redact_fn)
    cleaned = _UNC_PATH_RE.sub("[external-path]", cleaned)
    cleaned = _WINDOWS_ABS_PATH_RE.sub(
        lambda m: _normalize_workspace_prefix(m.group(0), resolved_workdir),
        cleaned,
    )
    cleaned = _POSIX_ABS_PATH_RE.sub(
        lambda m: _normalize_workspace_prefix(m.group(0), resolved_workdir),
        cleaned,
    )
    cleaned = _DOTENV_TOKEN_RE.sub("[protected-env]", cleaned)
    return _truncate_text(cleaned.strip(), max_chars)


def _sanitize_diagnostic_path(
    raw_path: str | None,
    *,
    workdir: Path | None = None,
    redact_fn: Callable[[str], str] | None = None,
) -> str | None:
    """Normalize a diagnostic file path to safe workspace-relative POSIX or placeholder."""
    if raw_path is None:
        return None
    if not isinstance(raw_path, str):
        raise TypeError("file_path must be a string or None.")
    cleaned = _strip_control_chars(raw_path, preserve_newlines=False).strip()
    if not cleaned:
        return None
    cleaned = _apply_secret_redaction(cleaned, redact_fn)

    slash_norm = cleaned.replace("\\", "/")
    parts = [part for part in slash_norm.split("/") if part and part != "."]
    if any(is_protected_dotenv_name(part) for part in parts) or _DOTENV_TOKEN_RE.search(cleaned):
        return "[protected-env]"

    resolved_workdir = workdir.resolve(strict=False) if workdir is not None else None
    drive, _ = ntpath.splitdrive(cleaned)
    is_unc = cleaned.startswith(("\\\\", "//"))
    is_rooted = bool(drive) or cleaned.startswith(("/", "\\")) or Path(cleaned).is_absolute()

    if is_unc:
        return "[external-path]"

    if is_rooted:
        normalized = _normalize_workspace_prefix(cleaned, resolved_workdir)
        return _truncate_text(normalized, MAX_DIAGNOSTIC_PATH_CHARS)

    if ".." in parts:
        return "[external-path]"

    rel = "/".join(parts) if parts else "."
    if _DOTENV_TOKEN_RE.search(rel):
        return "[protected-env]"
    return _truncate_text(rel, MAX_DIAGNOSTIC_PATH_CHARS)


def _validate_positive_int(value: Any, field_name: str) -> int | None:
    """Validate optional positive 1-based integer line/column metadata."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be an integer >= 1 or None.")
    return value


def _validate_nonnegative_float(value: Any, field_name: str) -> float:
    """Validate finite non-negative float duration values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a finite non-negative number.")
    as_float = float(value)
    if not math.isfinite(as_float) or as_float < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0.0.")
    return as_float


def _compute_digest(payload: Any) -> str:
    """Compute a deterministic 16-char SHA-256 hex digest over JSON-canonical data."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()[:16]


def _require_dict_field(data: dict[str, Any], key: str) -> Any:
    """Fetch a required mapping field or raise ValueError cleanly."""
    if key not in data:
        raise ValueError(f"Missing required field {key!r}.")
    return data[key]


def _require_strict_bool(value: Any, field_name: str) -> bool:
    """Validate a strict bool value without coercing strings or integers."""
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a boolean.")
    return value


def _require_strict_int(value: Any, field_name: str) -> int:
    """Validate a strict int value without accepting booleans or strings."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer.")
    return value


def _diagnostic_digest_payload(
    *,
    category: DiagnosticCategory,
    file_path: str | None,
    line: int | None,
    col: int | None,
    code: str | None,
    message: str,
) -> dict[str, Any]:
    return {
        "category": category,
        "file_path": file_path,
        "line": line,
        "col": col,
        "code": code,
        "message": message,
    }


def _check_digest_payload(
    *,
    kind: CheckKind,
    outcome: CheckOutcome,
    command_label: str,
    exit_code: int | None,
    diagnostics: tuple[VerificationDiagnostic, ...],
    diagnostics_truncated: bool,
    total_diagnostics: int,
    files_checked: int,
    files_skipped: int,
    partial_reason: str,
    targets: tuple[str, ...] = (),
    include_targets: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "kind": kind,
        "outcome": outcome,
        "command_label": command_label,
        "exit_code": exit_code,
        "diagnostics": [d.fingerprint for d in diagnostics],
        "diagnostics_truncated": diagnostics_truncated,
        "total_diagnostics": total_diagnostics,
        "files_checked": files_checked,
        "files_skipped": files_skipped,
        "partial_reason": partial_reason,
    }
    if include_targets:
        payload["targets"] = list(targets)
    return payload


def _suite_digest_payload(
    *,
    status: SuiteStatus,
    checks: tuple[VerificationCheckResult, ...],
    diagnostics_truncated: bool,
) -> dict[str, Any]:
    return {
        "status": status,
        "checks": [chk.digest for chk in checks],
        "diagnostics_truncated": diagnostics_truncated,
    }


# ---------------------------------------------------------------------------
# Immutable, validated structured verification models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerificationDiagnostic:
    """Normalized, bounded diagnostic emitted by a verification check or parser."""

    category: DiagnosticCategory
    message: str
    file_path: str | None = None
    line: int | None = None
    col: int | None = None
    code: str | None = None
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.category not in DIAGNOSTIC_CATEGORIES:
            raise ValueError(f"Invalid diagnostic category: {self.category!r}")
        if not isinstance(self.message, str):
            raise TypeError("Diagnostic message must be a string.")

        norm_message = _sanitize_text(
            self.message,
            max_chars=MAX_DIAGNOSTIC_MESSAGE_CHARS,
            preserve_newlines=False,
        )
        if not norm_message:
            raise ValueError("Diagnostic message must not be empty.")

        norm_path = _sanitize_diagnostic_path(self.file_path)
        norm_line = _validate_positive_int(self.line, "line")
        norm_col = _validate_positive_int(self.col, "col")

        norm_code: str | None
        if self.code is None:
            norm_code = None
        else:
            if not isinstance(self.code, str):
                raise ValueError("Diagnostic code must be a string or None.")
            stripped_code = _sanitize_text(
                self.code,
                max_chars=MAX_VERIFY_CODE_CHARS,
                preserve_newlines=False,
            )
            norm_code = stripped_code or None

        object.__setattr__(self, "message", norm_message)
        object.__setattr__(self, "file_path", norm_path)
        object.__setattr__(self, "line", norm_line)
        object.__setattr__(self, "col", norm_col)
        object.__setattr__(self, "code", norm_code)

        expected_fp = _compute_digest(
            _diagnostic_digest_payload(
                category=self.category,
                file_path=norm_path,
                line=norm_line,
                col=norm_col,
                code=norm_code,
                message=norm_message,
            )
        )
        if self.fingerprint:
            if not isinstance(self.fingerprint, str):
                raise ValueError("Diagnostic fingerprint must be a string.")
            norm_fp = _strip_control_chars(self.fingerprint, preserve_newlines=False).strip()
            if norm_fp != expected_fp:
                raise ValueError("Diagnostic fingerprint does not match canonical payload.")
        else:
            norm_fp = expected_fp
        object.__setattr__(self, "fingerprint", norm_fp)

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostic into JSON-compatible primitives."""
        return {
            "category": self.category,
            "file_path": self.file_path,
            "line": self.line,
            "col": self.col,
            "code": self.code,
            "message": self.message,
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerificationDiagnostic:
        """Reconstruct and validate a VerificationDiagnostic from a mapping."""
        if not isinstance(data, dict):
            raise TypeError("VerificationDiagnostic payload must be a dict.")
        raw_fp = data.get("fingerprint", "")
        if not isinstance(raw_fp, str):
            raise TypeError("Diagnostic fingerprint must be a string.")
        return cls(
            category=_require_dict_field(data, "category"),
            message=_require_dict_field(data, "message"),
            file_path=data.get("file_path"),
            line=data.get("line"),
            col=data.get("col"),
            code=data.get("code"),
            fingerprint=raw_fp,
        )


@dataclass(frozen=True)
class VerificationCheckResult:
    """Bounded, immutable structured outcome for a single verification check."""

    kind: CheckKind
    outcome: CheckOutcome
    command_label: str
    exit_code: int | None = None
    duration_seconds: float = 0.0
    diagnostics: tuple[VerificationDiagnostic, ...] = ()
    diagnostics_truncated: bool = False
    total_diagnostics: int = 0
    summary: str = ""
    excerpt: str = ""
    files_checked: int = 0
    files_skipped: int = 0
    partial_reason: str = ""
    digest: str = ""
    targets: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in CHECK_KINDS:
            raise ValueError(f"Invalid check kind: {self.kind!r}")
        if self.outcome not in CHECK_OUTCOMES:
            raise ValueError(f"Invalid check outcome: {self.outcome!r}")
        if not isinstance(self.command_label, str):
            raise TypeError("command_label must be a string.")

        norm_label = _sanitize_text(
            self.command_label,
            max_chars=MAX_VERIFY_COMMAND_LABEL_CHARS,
            preserve_newlines=False,
        )
        if not norm_label:
            raise ValueError("command_label must not be empty.")

        if self.exit_code is not None:
            _require_strict_int(self.exit_code, "exit_code")
        if self.outcome == "passed" and self.exit_code not in (None, 0):
            raise ValueError("Passed verification check cannot have a non-zero exit_code.")

        norm_duration = _validate_nonnegative_float(self.duration_seconds, "duration_seconds")

        if not isinstance(self.diagnostics, (tuple, list)):
            raise TypeError("diagnostics must be a sequence of VerificationDiagnostic.")
        diag_list: list[VerificationDiagnostic] = []
        for item in self.diagnostics:
            if not isinstance(item, VerificationDiagnostic):
                raise TypeError("Each diagnostic must be a VerificationDiagnostic instance.")
            diag_list.append(item)

        _require_strict_bool(self.diagnostics_truncated, "diagnostics_truncated")
        _require_strict_int(self.total_diagnostics, "total_diagnostics")
        if self.total_diagnostics < 0:
            raise ValueError("total_diagnostics must be >= 0.")

        raw_count = len(diag_list)
        if 0 < self.total_diagnostics < raw_count:
            raise ValueError("total_diagnostics cannot be less than len(diagnostics).")

        capped_diags = tuple(diag_list[:MAX_DIAGNOSTICS_PER_CHECK])
        effective_total = max(self.total_diagnostics, raw_count)
        if self.diagnostics_truncated and effective_total == 0:
            raise ValueError("diagnostics_truncated cannot be True when total_diagnostics is 0.")
        was_truncated = bool(self.diagnostics_truncated) or (raw_count > MAX_DIAGNOSTICS_PER_CHECK)
        if effective_total > len(capped_diags):
            was_truncated = True

        if not isinstance(self.summary, str):
            raise TypeError("summary must be a string.")
        if not isinstance(self.excerpt, str):
            raise TypeError("excerpt must be a string.")
        if not isinstance(self.partial_reason, str):
            raise TypeError("partial_reason must be a string.")

        _require_strict_int(self.files_checked, "files_checked")
        if self.files_checked < 0:
            raise ValueError("files_checked must be a non-negative integer.")
        _require_strict_int(self.files_skipped, "files_skipped")
        if self.files_skipped < 0:
            raise ValueError("files_skipped must be a non-negative integer.")

        norm_summary = _sanitize_text(
            self.summary,
            max_chars=MAX_VERIFY_SUMMARY_CHARS,
            preserve_newlines=False,
        )
        norm_excerpt = _sanitize_text(
            self.excerpt,
            max_chars=MAX_VERIFY_EXCERPT_CHARS,
            preserve_newlines=True,
        )
        norm_partial = _sanitize_text(
            self.partial_reason,
            max_chars=MAX_VERIFY_SUMMARY_CHARS,
            preserve_newlines=False,
        )

        if self.outcome == "passed":
            if capped_diags or effective_total > 0 or was_truncated:
                raise ValueError(
                    "Passed verification check cannot contain diagnostics or truncated failure records."
                )
            if self.files_skipped > 0:
                raise ValueError("Passed verification check cannot report skipped files.")
            if norm_partial and norm_partial != "no_python_files":
                raise ValueError(
                    f"Passed verification check cannot have incomplete partial_reason {norm_partial!r}."
                )

        if not isinstance(self.targets, (tuple, list)):
            raise TypeError("targets must be a sequence of strings.")
        norm_targets_list: list[str] = []
        seen_targets: set[str] = set()
        for item in self.targets:
            if not isinstance(item, str):
                raise TypeError("Each target must be a string.")
            norm_target = (
                _sanitize_text(
                    item,
                    max_chars=MAX_VERIFY_COMMAND_LABEL_CHARS,
                    preserve_newlines=False,
                )
                .replace("\\", "/")
                .strip()
            )
            while norm_target.startswith("./"):
                norm_target = norm_target[2:]
            if norm_target and norm_target not in seen_targets:
                seen_targets.add(norm_target)
                norm_targets_list.append(norm_target)
        norm_targets = tuple(norm_targets_list)

        object.__setattr__(self, "command_label", norm_label)
        object.__setattr__(self, "duration_seconds", norm_duration)
        object.__setattr__(self, "diagnostics", capped_diags)
        object.__setattr__(self, "diagnostics_truncated", was_truncated)
        object.__setattr__(self, "total_diagnostics", effective_total)
        object.__setattr__(self, "summary", norm_summary)
        object.__setattr__(self, "excerpt", norm_excerpt)
        object.__setattr__(self, "partial_reason", norm_partial)
        object.__setattr__(self, "targets", norm_targets)

        expected_digest = _compute_digest(
            _check_digest_payload(
                kind=self.kind,
                outcome=self.outcome,
                command_label=norm_label,
                exit_code=self.exit_code,
                diagnostics=capped_diags,
                diagnostics_truncated=was_truncated,
                total_diagnostics=effective_total,
                files_checked=self.files_checked,
                files_skipped=self.files_skipped,
                partial_reason=norm_partial,
                targets=norm_targets,
            )
        )
        if self.digest:
            if not isinstance(self.digest, str):
                raise ValueError("digest must be a string.")
            norm_digest = _strip_control_chars(self.digest, preserve_newlines=False).strip()
            if norm_digest != expected_digest:
                raise ValueError("Check digest does not match canonical payload.")
        else:
            norm_digest = expected_digest
        object.__setattr__(self, "digest", norm_digest)

    def to_dict(self) -> dict[str, Any]:
        """Serialize check result into JSON-compatible primitives."""
        return {
            "kind": self.kind,
            "outcome": self.outcome,
            "command_label": self.command_label,
            "exit_code": self.exit_code,
            "duration_seconds": self.duration_seconds,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "diagnostics_truncated": self.diagnostics_truncated,
            "total_diagnostics": self.total_diagnostics,
            "summary": self.summary,
            "excerpt": self.excerpt,
            "files_checked": self.files_checked,
            "files_skipped": self.files_skipped,
            "partial_reason": self.partial_reason,
            "digest": self.digest,
            "targets": list(self.targets),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerificationCheckResult:
        """Reconstruct and validate a VerificationCheckResult from a mapping."""
        if not isinstance(data, dict):
            raise TypeError("VerificationCheckResult payload must be a dict.")
        raw_diags = data.get("diagnostics", ())
        if not isinstance(raw_diags, (list, tuple)):
            raise TypeError("diagnostics must be a list or tuple.")
        diags = tuple(VerificationDiagnostic.from_dict(item) for item in raw_diags)

        raw_truncated = data.get("diagnostics_truncated", False)
        _require_strict_bool(raw_truncated, "diagnostics_truncated")

        raw_total = data.get("total_diagnostics", len(diags))
        _require_strict_int(raw_total, "total_diagnostics")

        raw_checked = data.get("files_checked", 0)
        _require_strict_int(raw_checked, "files_checked")

        raw_skipped = data.get("files_skipped", 0)
        _require_strict_int(raw_skipped, "files_skipped")

        raw_digest = data.get("digest", "")
        if not isinstance(raw_digest, str):
            raise TypeError("digest must be a string.")

        has_targets = "targets" in data
        raw_targets = data.get("targets", ())
        if not isinstance(raw_targets, (list, tuple)):
            raise TypeError("targets must be a list or tuple.")

        if not has_targets and raw_digest:
            rebuilt = cls(
                kind=_require_dict_field(data, "kind"),
                outcome=_require_dict_field(data, "outcome"),
                command_label=_require_dict_field(data, "command_label"),
                exit_code=data.get("exit_code"),
                duration_seconds=data.get("duration_seconds", 0.0),
                diagnostics=diags,
                diagnostics_truncated=raw_truncated,
                total_diagnostics=raw_total,
                summary=data.get("summary", ""),
                excerpt=data.get("excerpt", ""),
                files_checked=raw_checked,
                files_skipped=raw_skipped,
                partial_reason=data.get("partial_reason", ""),
                digest="",
                targets=(),
            )
            legacy_expected_digest = _compute_digest(
                _check_digest_payload(
                    kind=rebuilt.kind,
                    outcome=rebuilt.outcome,
                    command_label=rebuilt.command_label,
                    exit_code=rebuilt.exit_code,
                    diagnostics=rebuilt.diagnostics,
                    diagnostics_truncated=rebuilt.diagnostics_truncated,
                    total_diagnostics=rebuilt.total_diagnostics,
                    files_checked=rebuilt.files_checked,
                    files_skipped=rebuilt.files_skipped,
                    partial_reason=rebuilt.partial_reason,
                    include_targets=False,
                )
            )
            norm_digest = _strip_control_chars(raw_digest, preserve_newlines=False).strip()
            if norm_digest != legacy_expected_digest:
                raise ValueError("Check digest does not match canonical payload.")
            return rebuilt

        return cls(
            kind=_require_dict_field(data, "kind"),
            outcome=_require_dict_field(data, "outcome"),
            command_label=_require_dict_field(data, "command_label"),
            exit_code=data.get("exit_code"),
            duration_seconds=data.get("duration_seconds", 0.0),
            diagnostics=diags,
            diagnostics_truncated=raw_truncated,
            total_diagnostics=raw_total,
            summary=data.get("summary", ""),
            excerpt=data.get("excerpt", ""),
            files_checked=raw_checked,
            files_skipped=raw_skipped,
            partial_reason=data.get("partial_reason", ""),
            digest=raw_digest,
            targets=tuple(raw_targets),
        )


@dataclass(frozen=True)
class VerificationSuiteResult:
    """Aggregated, bounded verification suite result across multiple checks."""

    status: SuiteStatus
    checks: tuple[VerificationCheckResult, ...]
    total_duration_seconds: float | None = None
    diagnostics_truncated: bool = False
    summary: str = ""
    digest: str = ""

    def __post_init__(self) -> None:
        if self.status not in SUITE_STATUSES:
            raise ValueError(f"Invalid suite status: {self.status!r}")
        if not isinstance(self.checks, (tuple, list)):
            raise TypeError("checks must be a sequence of VerificationCheckResult.")
        norm_checks: list[VerificationCheckResult] = []
        for item in self.checks:
            if not isinstance(item, VerificationCheckResult):
                raise TypeError("Each check must be a VerificationCheckResult instance.")
            norm_checks.append(item)

        _require_strict_bool(self.diagnostics_truncated, "diagnostics_truncated")

        if self.status == "passed":
            if not norm_checks or any(
                chk.outcome != "passed" or bool(chk.partial_reason) for chk in norm_checks
            ):
                raise ValueError(
                    "Suite status 'passed' requires non-empty checks with all outcomes 'passed' and no partial scan."
                )
        elif self.status == "failed":
            if not any(
                chk.outcome in {"failed", "invalid_configuration", "infrastructure_error"}
                for chk in norm_checks
            ):
                raise ValueError(
                    "Suite status 'failed' requires at least one failed/invalid/infrastructure check."
                )
        elif self.status == "partial":
            if any(
                chk.outcome in {"failed", "invalid_configuration", "infrastructure_error"}
                for chk in norm_checks
            ):
                raise ValueError(
                    "Suite status cannot be 'partial' when one or more checks failed."
                )
            if norm_checks and all(
                chk.outcome == "passed" and not chk.partial_reason for chk in norm_checks
            ):
                raise ValueError(
                    "Suite status cannot be 'partial' when all checks passed completely."
                )

        if self.total_duration_seconds is None:
            computed_duration = sum(chk.duration_seconds for chk in norm_checks)
        else:
            computed_duration = _validate_nonnegative_float(
                self.total_duration_seconds, "total_duration_seconds"
            )

        # Enforce suite-level diagnostic cap across checks cleanly without dropping check order.
        remaining_budget = MAX_DIAGNOSTICS_PER_SUITE
        capped_checks: list[VerificationCheckResult] = []
        suite_truncated = bool(self.diagnostics_truncated) or any(
            chk.diagnostics_truncated for chk in norm_checks
        )
        for chk in norm_checks:
            if len(chk.diagnostics) <= remaining_budget:
                remaining_budget -= len(chk.diagnostics)
                capped_checks.append(chk)
            else:
                kept = chk.diagnostics[:remaining_budget]
                remaining_budget = 0
                suite_truncated = True
                capped_checks.append(
                    VerificationCheckResult(
                        kind=chk.kind,
                        outcome=chk.outcome,
                        command_label=chk.command_label,
                        exit_code=chk.exit_code,
                        duration_seconds=chk.duration_seconds,
                        diagnostics=kept,
                        diagnostics_truncated=True,
                        total_diagnostics=chk.total_diagnostics,
                        summary=chk.summary,
                        excerpt=chk.excerpt,
                        files_checked=chk.files_checked,
                        files_skipped=chk.files_skipped,
                        partial_reason=chk.partial_reason,
                    )
                )

        if not isinstance(self.summary, str):
            raise TypeError("summary must be a string.")
        norm_summary = _sanitize_text(
            self.summary,
            max_chars=MAX_VERIFY_SUMMARY_CHARS,
            preserve_newlines=False,
        )

        final_checks = tuple(capped_checks)
        object.__setattr__(self, "checks", final_checks)
        object.__setattr__(self, "total_duration_seconds", computed_duration)
        object.__setattr__(self, "diagnostics_truncated", suite_truncated)
        object.__setattr__(self, "summary", norm_summary)

        expected_digest = _compute_digest(
            _suite_digest_payload(
                status=self.status,
                checks=final_checks,
                diagnostics_truncated=suite_truncated,
            )
        )
        if self.digest:
            if not isinstance(self.digest, str):
                raise ValueError("digest must be a string.")
            norm_digest = _strip_control_chars(self.digest, preserve_newlines=False).strip()
            if norm_digest != expected_digest:
                raise ValueError("Suite digest does not match canonical payload.")
        else:
            norm_digest = expected_digest
        object.__setattr__(self, "digest", norm_digest)

    def to_dict(self) -> dict[str, Any]:
        """Serialize suite result into JSON-compatible primitives."""
        return {
            "status": self.status,
            "checks": [chk.to_dict() for chk in self.checks],
            "total_duration_seconds": self.total_duration_seconds,
            "diagnostics_truncated": self.diagnostics_truncated,
            "summary": self.summary,
            "digest": self.digest,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerificationSuiteResult:
        """Reconstruct and validate a VerificationSuiteResult from a mapping."""
        if not isinstance(data, dict):
            raise TypeError("VerificationSuiteResult payload must be a dict.")
        raw_checks = _require_dict_field(data, "checks")
        if not isinstance(raw_checks, (list, tuple)):
            raise TypeError("checks must be a list or tuple.")
        checks = tuple(VerificationCheckResult.from_dict(item) for item in raw_checks)

        raw_truncated = data.get("diagnostics_truncated", False)
        _require_strict_bool(raw_truncated, "diagnostics_truncated")

        raw_digest = data.get("digest", "")
        if not isinstance(raw_digest, str):
            raise TypeError("digest must be a string.")

        return cls(
            status=_require_dict_field(data, "status"),
            checks=checks,
            total_duration_seconds=data.get("total_duration_seconds"),
            diagnostics_truncated=raw_truncated,
            summary=data.get("summary", ""),
            digest=raw_digest,
        )


def derive_suite_status(checks: tuple[VerificationCheckResult, ...] | list[VerificationCheckResult]) -> SuiteStatus:
    """Derive a conservative suite status from an ordered sequence of check results."""
    if not checks:
        return "partial"
    if any(
        chk.outcome in {"failed", "invalid_configuration", "infrastructure_error"}
        for chk in checks
    ):
        return "failed"
    if any(
        chk.outcome in {"timed_out", "tool_unavailable", "skipped_budget"} or bool(chk.partial_reason)
        for chk in checks
    ):
        return "partial"
    return "passed"


# ---------------------------------------------------------------------------
# Pure diagnostic parsers (no subprocesses)
# ---------------------------------------------------------------------------

_PYTEST_FAILED_SUMMARY_RE = re.compile(r"^FAILED\s+([^\s]+)(?:\s+-\s+(.+))?$")
_PYTEST_ERROR_COLLECT_RE = re.compile(r"^ERROR\s+(?:collecting\s+)?([^\s:]+)(?:::[^\s]+)?(?:\s+-\s+(.+))?$")
_PYTEST_FILE_LINE_RE = re.compile(r"^((?:[A-Za-z]:)?[^\s:][^:]*\.py[i]?):(\d+):(?:\s*(.*))?$")
_PYTEST_SYNTAX_POS_RE = re.compile(r'File\s+"([^"]+)",\s+line\s+(\d+)')
_PYTEST_SECTION_RE = re.compile(r"^_{3,}\s+(.+?)\s+_{3,}$")


def _classify_python_error_text(text: str, *, default: DiagnosticCategory) -> DiagnosticCategory:
    """Classify Python error text conservatively by known exception classes."""
    lowered = text.casefold()
    if "syntaxerror" in lowered or "indentationerror" in lowered or "taberror" in lowered:
        return "syntax_error"
    if "modulenotfounderror" in lowered or "importerror" in lowered:
        return "import_error"
    if "assertionerror" in lowered or lowered.lstrip().startswith("assert "):
        return "assertion_failure"
    if "fixture" in lowered and "not found" in lowered:
        return "collection_error"
    return default


def _extract_pytest_node_file(node_id: str) -> str:
    """Extract file portion from a pytest node ID (`path/to/test.py::TestCls::test_fn`)."""
    return node_id.split("::", 1)[0].strip()


def _make_diagnostic(
    category: DiagnosticCategory,
    message: str,
    *,
    file_path: str | None = None,
    line: int | None = None,
    col: int | None = None,
    code: str | None = None,
    workdir: Path | None = None,
    redact_fn: Callable[[str], str] | None = None,
) -> VerificationDiagnostic:
    """Construct a sanitized VerificationDiagnostic with optional workspace relativization."""
    sanitized_msg = _sanitize_text(
        message,
        workdir=workdir,
        redact_fn=redact_fn,
        max_chars=MAX_DIAGNOSTIC_MESSAGE_CHARS,
        preserve_newlines=False,
    )
    sanitized_path = _sanitize_diagnostic_path(file_path, workdir=workdir, redact_fn=redact_fn)
    sanitized_code: str | None = None
    if isinstance(code, str):
        sanitized_code = (
            _sanitize_text(
                code,
                workdir=workdir,
                redact_fn=redact_fn,
                max_chars=MAX_VERIFY_CODE_CHARS,
                preserve_newlines=False,
            )
            or None
        )
    elif code is not None:
        raise ValueError("Diagnostic code must be a string or None.")
    return VerificationDiagnostic(
        category=category,
        message=sanitized_msg or category,
        file_path=sanitized_path,
        line=line,
        col=col,
        code=sanitized_code,
    )


_PYTEST_MISSING_LINE_RE = re.compile(
    r"^(?:.*:\s*)?(?:No module named pytest\b|pytest:\s*command not found\b)",
    re.IGNORECASE,
)
_PYTEST_NO_TESTS_SUMMARY_RE = re.compile(r"^=+\s*no tests ran\b.*=+$", re.IGNORECASE)
_PYTEST_USAGE_LINE_RE = re.compile(
    r"^(?:ERROR:\s*usage:|pytest:\s*error:\s*unrecognized arguments:|usage:\s*pytest\b)",
    re.IGNORECASE,
)
_PYTEST_INTERNAL_ERROR_LINE_RE = re.compile(r"^INTERNALERROR>")
_PYTEST_STRUCTURED_FAILURE_LINE_RE = re.compile(
    r"^(?:FAILED\s+[^\s]+|ERROR\s+(?:collecting\s+)?[^\s:]+|=+\s*(?:FAILURES|ERRORS)\s*=+)$"
)


def parse_pytest_output(
    stdout: str,
    stderr: str = "",
    *,
    exit_code: int | None = None,
    duration_seconds: float = 0.0,
    command_label: str = "pytest",
    workdir: Path | None = None,
    redact_fn: Callable[[str], str] | None = None,
) -> VerificationCheckResult:
    """Parse Pytest text output into bounded structured diagnostics without executing tests."""
    combined = "\n".join(part for part in (stdout, stderr) if part).strip()
    lines = _strip_control_chars(combined).splitlines() if combined else []
    stripped_lines = [ln.strip() for ln in lines if ln.strip()]

    excerpt = _sanitize_text(
        combined,
        workdir=workdir,
        redact_fn=redact_fn,
        max_chars=MAX_VERIFY_EXCERPT_CHARS,
    )

    if exit_code == 0:
        return VerificationCheckResult(
            kind="pytest",
            outcome="passed",
            command_label=command_label,
            exit_code=0,
            duration_seconds=duration_seconds,
            diagnostics=(),
            summary="Pytest passed.",
            excerpt=excerpt,
        )

    has_structured_test_failure = any(
        _PYTEST_STRUCTURED_FAILURE_LINE_RE.match(ln) for ln in stripped_lines
    )

    non_captured_lines: list[str] = []
    in_captured_section = False
    for ln in stripped_lines:
        if ln.startswith("---") and "Captured " in ln and ln.endswith("---"):
            in_captured_section = True
            continue
        if ln.startswith("=") and ln.endswith("="):
            in_captured_section = False
            continue
        if not in_captured_section:
            non_captured_lines.append(ln)

    has_internal_error = any(
        _PYTEST_INTERNAL_ERROR_LINE_RE.match(ln) for ln in non_captured_lines
    )

    # Check tool-missing / CLI-usage / empty-collection / internal errors conservatively
    # so arbitrary test assertion strings (e.g. `assert 'no tests ran' in out`) cannot spoof them.
    if not has_structured_test_failure and any(
        _PYTEST_MISSING_LINE_RE.match(ln) for ln in stripped_lines
    ):
        diag = _make_diagnostic(
            "dependency_error",
            "Pytest is not installed or unavailable in the environment.",
            workdir=workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="pytest",
            outcome="tool_unavailable",
            command_label=command_label,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Pytest tool unavailable.",
            excerpt=excerpt,
        )

    if exit_code == 5 or (
        exit_code in (None, 5)
        and not has_structured_test_failure
        and any(_PYTEST_NO_TESTS_SUMMARY_RE.match(ln) for ln in stripped_lines)
    ):
        diag = _make_diagnostic(
            "collection_error",
            "Pytest collected zero tests.",
            workdir=workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="pytest",
            outcome="failed",
            command_label=command_label,
            exit_code=exit_code if exit_code is not None else 5,
            duration_seconds=duration_seconds,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Pytest collected zero tests.",
            excerpt=excerpt,
        )

    if exit_code == 4 or (
        exit_code in (None, 4)
        and not has_structured_test_failure
        and any(_PYTEST_USAGE_LINE_RE.match(ln) for ln in stripped_lines)
    ):
        usage_line = next(
            (ln for ln in stripped_lines if _PYTEST_USAGE_LINE_RE.match(ln)),
            stripped_lines[0] if stripped_lines else "Invalid pytest CLI usage or configuration.",
        )
        diag = _make_diagnostic(
            "infrastructure_failure",
            usage_line,
            workdir=workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="pytest",
            outcome="invalid_configuration",
            command_label=command_label,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Pytest configuration or CLI arguments invalid.",
            excerpt=excerpt,
        )

    if exit_code == 3 or (has_internal_error and not has_structured_test_failure):
        diag = _make_diagnostic(
            "infrastructure_failure",
            "Pytest encountered an internal runner error.",
            workdir=workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="pytest",
            outcome="infrastructure_error",
            command_label=command_label,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Pytest internal error.",
            excerpt=excerpt,
        )

    # Track exact source file:line & assertion/traceback clues per sanitized section/file path.
    location_clues: dict[str, tuple[int, str]] = {}
    section_clues: dict[tuple[str, str], tuple[int, str]] = {}
    summary_items: list[tuple[DiagnosticCategory, str | None, str | None, int | None, str]] = []
    body_error_items: list[tuple[DiagnosticCategory, str | None, str | None, int | None, str]] = []
    seen_locations: list[tuple[str, int, str]] = []

    pending_e_lines: list[str] = []
    current_section: str | None = None
    active_collect_file: str | None = None
    last_file_line: tuple[str, int, str] | None = None
    in_short_summary = False

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue

        if "short test summary info" in stripped.casefold() and stripped.startswith("="):
            in_short_summary = True
            active_collect_file = None
            continue

        m_sec = _PYTEST_SECTION_RE.match(stripped)
        if m_sec:
            current_section = m_sec.group(1).strip()
            active_collect_file = None
            last_file_line = None
            continue

        m_fail = _PYTEST_FAILED_SUMMARY_RE.match(stripped)
        if m_fail:
            active_collect_file = None
            node_id = m_fail.group(1)
            detail = (m_fail.group(2) or "").strip()
            file_part = _extract_pytest_node_file(node_id)
            test_name = node_id.split("::", 1)[1].strip() if "::" in node_id else ""
            cat = _classify_python_error_text(detail, default="assertion_failure")
            msg = f"{node_id}: {detail}" if detail else f"Test failed: {node_id}"
            summary_items.append((cat, file_part, test_name or None, None, msg))
            continue

        m_err = _PYTEST_ERROR_COLLECT_RE.match(stripped)
        if m_err:
            raw_target = m_err.group(1).strip()
            detail = (m_err.group(2) or "").strip()
            file_part = _extract_pytest_node_file(raw_target)
            test_name = raw_target.split("::", 1)[1].strip() if "::" in raw_target else ""
            active_collect_file = file_part
            cat = _classify_python_error_text(detail or stripped, default="collection_error")
            msg = f"Collection error in {raw_target}: {detail}" if detail else stripped
            target_list = summary_items if in_short_summary else body_error_items
            target_list.append((cat, file_part, test_name or None, None, msg))
            continue

        if stripped.startswith("E "):
            e_text = stripped[2:].strip()
            if e_text:
                pending_e_lines.append(e_text)
                if last_file_line is not None:
                    f_path, f_line, _ = last_file_line
                    location_clues.setdefault(f_path, (f_line, e_text))
                    if current_section:
                        section_clues.setdefault((f_path, current_section), (f_line, e_text))
                elif active_collect_file is not None:
                    prev_line = location_clues.get(active_collect_file, (0, ""))[0]
                    location_clues[active_collect_file] = (prev_line or 1, e_text)
            continue

        m_loc = _PYTEST_FILE_LINE_RE.match(stripped)
        if m_loc:
            f_path = m_loc.group(1).strip()
            line_num = int(m_loc.group(2))
            rest = (m_loc.group(3) or "").strip()
            last_file_line = (f_path, line_num, rest)
            if line_num >= 1:
                seen_locations.append((f_path, line_num, rest))
                if rest and not rest.startswith("in "):
                    location_clues[f_path] = (line_num, rest)
                    if current_section:
                        section_clues[(f_path, current_section)] = (line_num, rest)
                elif f_path not in location_clues:
                    location_clues[f_path] = (line_num, rest)
                    if current_section:
                        section_clues.setdefault((f_path, current_section), (line_num, rest))
            continue

        m_syn = _PYTEST_SYNTAX_POS_RE.search(stripped)
        if m_syn:
            f_path = m_syn.group(1).strip()
            line_num = int(m_syn.group(2))
            if line_num >= 1:
                location_clues[f_path] = (line_num, "SyntaxError during collection")
                if active_collect_file:
                    location_clues[active_collect_file] = (line_num, "SyntaxError during collection")
            continue

        if active_collect_file and any(
            exc_tok in stripped
            for exc_tok in ("SyntaxError:", "IndentationError:", "TabError:", "ImportError:", "ModuleNotFoundError:")
        ):
            prev_line = location_clues.get(active_collect_file, (0, ""))[0]
            location_clues[active_collect_file] = (prev_line or 1, stripped)
            active_collect_file = None

    if not in_short_summary:
        summary_items.extend(body_error_items)
    else:
        known_summary_files = {(fp, tn) for _, fp, tn, _, _ in summary_items}
        for item in body_error_items:
            if (item[1], item[2]) not in known_summary_files:
                summary_items.append(item)

    diagnostics: list[VerificationDiagnostic] = []
    seen_fp: set[str] = set()

    for cat, file_part, test_name, line_num, msg in summary_items:
        clue_line = line_num
        enriched_msg = msg
        resolved_clue: tuple[int, str] | None = None
        if file_part and test_name:
            resolved_clue = section_clues.get((file_part, test_name)) or section_clues.get(
                (file_part, test_name.replace("::", "."))
            )
        if resolved_clue is None and file_part:
            resolved_clue = location_clues.get(file_part)
        if resolved_clue is not None:
            clue_l, clue_detail = resolved_clue
            if clue_line is None and clue_l >= 1:
                clue_line = clue_l
            if clue_detail:
                if cat == "collection_error":
                    cat = _classify_python_error_text(clue_detail, default="collection_error")
                if clue_detail not in enriched_msg and len(enriched_msg) < 120:
                    enriched_msg = f"{enriched_msg} ({clue_detail})"
        diag = _make_diagnostic(
            cat,
            enriched_msg,
            file_path=file_part,
            line=clue_line,
            workdir=workdir,
            redact_fn=redact_fn,
        )
        if diag.fingerprint not in seen_fp:
            seen_fp.add(diag.fingerprint)
            diagnostics.append(diag)

    # If no FAILED/ERROR summary lines appeared (e.g., partial traceback or `-q` crash), extract location clues.
    if not diagnostics and seen_locations:
        for f_path, line_num, rest in seen_locations:
            clue = location_clues.get(f_path, (line_num, rest))[1]
            detail = clue or (pending_e_lines[0] if pending_e_lines else "") or rest or "Pytest failure"
            cat = _classify_python_error_text(detail, default="unknown_failure")
            diag = _make_diagnostic(
                cat,
                detail,
                file_path=f_path,
                line=line_num,
                workdir=workdir,
                redact_fn=redact_fn,
            )
            if diag.fingerprint not in seen_fp:
                seen_fp.add(diag.fingerprint)
                diagnostics.append(diag)

    if not diagnostics:
        fallback_msg = (
            pending_e_lines[0]
            if pending_e_lines
            else (stripped_lines[-1] if stripped_lines else "Pytest failed with no diagnostic details.")
        )
        diagnostics.append(
            _make_diagnostic(
                "unknown_failure",
                fallback_msg,
                workdir=workdir,
                redact_fn=redact_fn,
            )
        )

    total = len(diagnostics)
    bounded = tuple(diagnostics[:MAX_DIAGNOSTICS_PER_CHECK])
    return VerificationCheckResult(
        kind="pytest",
        outcome="failed",
        command_label=command_label,
        exit_code=exit_code,
        duration_seconds=duration_seconds,
        diagnostics=bounded,
        diagnostics_truncated=total > MAX_DIAGNOSTICS_PER_CHECK,
        total_diagnostics=total,
        summary=f"Pytest failed with {total} diagnostic(s).",
        excerpt=excerpt,
    )


def _normalize_pyright_pos(raw_val: Any) -> int | None:
    """Convert Pyright 0-based line/character into 1-based positive integer or None."""
    if isinstance(raw_val, bool) or not isinstance(raw_val, int) or raw_val < 0:
        return None
    return raw_val + 1


def parse_pyright_json(
    raw_json: str,
    stderr: str = "",
    *,
    exit_code: int | None = None,
    duration_seconds: float = 0.0,
    command_label: str = "pyright --outputjson",
    workdir: Path | None = None,
    redact_fn: Callable[[str], str] | None = None,
) -> VerificationCheckResult:
    """Parse Pyright `--outputjson` payload into 1-based bounded diagnostics."""
    combined_raw = "\n".join(part for part in (raw_json, stderr) if part).strip()
    excerpt = _sanitize_text(
        combined_raw,
        workdir=workdir,
        redact_fn=redact_fn,
        max_chars=MAX_VERIFY_EXCERPT_CHARS,
    )

    if not isinstance(raw_json, str) or not raw_json.strip():
        if exit_code == 0 and not stderr.strip():
            return VerificationCheckResult(
                kind="pyright",
                outcome="passed",
                command_label=command_label,
                exit_code=0,
                duration_seconds=duration_seconds,
                summary="Pyright passed with empty output.",
                excerpt=excerpt,
            )
        diag = _make_diagnostic(
            "infrastructure_failure",
            "Pyright produced empty JSON output."
            if not stderr.strip()
            else next((ln.strip() for ln in stderr.splitlines() if ln.strip()), "Pyright wrote stderr with empty JSON output."),
            workdir=workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="pyright",
            outcome="infrastructure_error",
            command_label=command_label,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Pyright returned empty JSON output.",
            excerpt=excerpt,
        )

    try:
        parsed = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError, RecursionError):
        diag = _make_diagnostic(
            "infrastructure_failure",
            "Malformed or truncated Pyright JSON output.",
            workdir=workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="pyright",
            outcome="infrastructure_error",
            command_label=command_label,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Pyright JSON could not be parsed.",
            excerpt=excerpt,
        )

    if not isinstance(parsed, dict) or not isinstance(parsed.get("generalDiagnostics"), list):
        diag = _make_diagnostic(
            "infrastructure_failure",
            "Unexpected Pyright JSON schema: missing generalDiagnostics list.",
            workdir=workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="pyright",
            outcome="infrastructure_error",
            command_label=command_label,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Unexpected Pyright JSON structure.",
            excerpt=excerpt,
        )

    diagnostics: list[VerificationDiagnostic] = []
    error_count = 0
    for entry in parsed["generalDiagnostics"]:
        if not isinstance(entry, dict):
            continue
        severity = str(entry.get("severity", "error")).casefold()
        if severity != "error":
            continue
        error_count += 1
        message = entry.get("message")
        if not isinstance(message, str) or not message.strip():
            message = "Pyright reported a type error."
        raw_file = entry.get("file") if isinstance(entry.get("file"), str) else None
        rule = entry.get("rule") if isinstance(entry.get("rule"), str) else None

        line: int | None = None
        col: int | None = None
        range_obj = entry.get("range")
        if isinstance(range_obj, dict) and isinstance(range_obj.get("start"), dict):
            start = range_obj["start"]
            line = _normalize_pyright_pos(start.get("line"))
            col = _normalize_pyright_pos(start.get("character"))

        category: DiagnosticCategory = (
            "import_error"
            if rule in {"reportMissingImports", "reportMissingModuleSource"}
            else "type_error"
        )
        diagnostics.append(
            _make_diagnostic(
                category,
                message,
                file_path=raw_file,
                line=line,
                col=col,
                code=rule,
                workdir=workdir,
                redact_fn=redact_fn,
            )
        )

    if error_count == 0 and exit_code == 0 and not stderr.strip():
        return VerificationCheckResult(
            kind="pyright",
            outcome="passed",
            command_label=command_label,
            exit_code=0,
            duration_seconds=duration_seconds,
            summary="Pyright passed with 0 errors.",
            excerpt=excerpt,
        )

    if error_count == 0:
        if stderr.strip():
            first_err = next((ln.strip() for ln in stderr.splitlines() if ln.strip()), "Pyright wrote to stderr.")
            diag = _make_diagnostic(
                "infrastructure_failure",
                first_err,
                workdir=workdir,
                redact_fn=redact_fn,
            )
            return VerificationCheckResult(
                kind="pyright",
                outcome="infrastructure_error" if exit_code in (None, 0) else "failed",
                command_label=command_label,
                exit_code=exit_code,
                duration_seconds=duration_seconds,
                diagnostics=(diag,),
                total_diagnostics=1,
                summary="Pyright produced stderr output without error diagnostics.",
                excerpt=excerpt,
            )
        if exit_code is None:
            diag = _make_diagnostic(
                "unknown_failure",
                "Pyright exit status unknown (exit_code=None); cannot confirm success.",
                workdir=workdir,
                redact_fn=redact_fn,
            )
            return VerificationCheckResult(
                kind="pyright",
                outcome="infrastructure_error",
                command_label=command_label,
                exit_code=None,
                duration_seconds=duration_seconds,
                diagnostics=(diag,),
                total_diagnostics=1,
                summary="Pyright exit status unavailable.",
                excerpt=excerpt,
            )
        diagnostics.append(
            _make_diagnostic(
                "unknown_failure",
                "Pyright exited non-zero without error diagnostics.",
                workdir=workdir,
                redact_fn=redact_fn,
            )
        )

    total = len(diagnostics)
    bounded = tuple(diagnostics[:MAX_DIAGNOSTICS_PER_CHECK])
    return VerificationCheckResult(
        kind="pyright",
        outcome="failed",
        command_label=command_label,
        exit_code=exit_code,
        duration_seconds=duration_seconds,
        diagnostics=bounded,
        diagnostics_truncated=total > MAX_DIAGNOSTICS_PER_CHECK,
        total_diagnostics=total,
        summary=f"Pyright failed with {total} error diagnostic(s).",
        excerpt=excerpt,
    )


def _positive_int_or_none(raw_val: Any) -> int | None:
    """Return raw_val if it is a positive int (not bool), else None."""
    if isinstance(raw_val, bool) or not isinstance(raw_val, int) or raw_val < 1:
        return None
    return raw_val


def parse_ruff_json(
    raw_json: str,
    stderr: str = "",
    *,
    exit_code: int | None = None,
    duration_seconds: float = 0.0,
    command_label: str = "ruff check --output-format json",
    workdir: Path | None = None,
    redact_fn: Callable[[str], str] | None = None,
) -> VerificationCheckResult:
    """Parse Ruff JSON diagnostics payload into bounded VerificationCheckResult."""
    combined_raw = "\n".join(part for part in (raw_json, stderr) if part).strip()
    excerpt = _sanitize_text(
        combined_raw,
        workdir=workdir,
        redact_fn=redact_fn,
        max_chars=MAX_VERIFY_EXCERPT_CHARS,
    )

    if not isinstance(raw_json, str) or not raw_json.strip():
        if exit_code == 0 and not stderr.strip():
            return VerificationCheckResult(
                kind="ruff",
                outcome="passed",
                command_label=command_label,
                exit_code=0,
                duration_seconds=duration_seconds,
                summary="Ruff passed with no diagnostics.",
                excerpt=excerpt,
            )
        diag = _make_diagnostic(
            "infrastructure_failure",
            "Ruff produced empty JSON output."
            if not stderr.strip()
            else next((ln.strip() for ln in stderr.splitlines() if ln.strip()), "Ruff wrote stderr with empty JSON output."),
            workdir=workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="ruff",
            outcome="infrastructure_error",
            command_label=command_label,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Ruff returned empty JSON output.",
            excerpt=excerpt,
        )

    try:
        parsed = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError, RecursionError):
        diag = _make_diagnostic(
            "infrastructure_failure",
            "Malformed or truncated Ruff JSON output.",
            workdir=workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="ruff",
            outcome="infrastructure_error",
            command_label=command_label,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Ruff JSON could not be parsed.",
            excerpt=excerpt,
        )

    if not isinstance(parsed, list):
        diag = _make_diagnostic(
            "infrastructure_failure",
            "Unexpected Ruff JSON schema: expected a JSON array.",
            workdir=workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="ruff",
            outcome="infrastructure_error",
            command_label=command_label,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Unexpected Ruff JSON structure.",
            excerpt=excerpt,
        )

    diagnostics: list[VerificationDiagnostic] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        code = entry.get("code") if isinstance(entry.get("code"), str) else None
        message = entry.get("message")
        if not isinstance(message, str) or not message.strip():
            message = "Ruff reported a violation."
        filename = entry.get("filename") if isinstance(entry.get("filename"), str) else None
        loc = entry.get("location")
        line = _positive_int_or_none(loc.get("row")) if isinstance(loc, dict) else None
        col = _positive_int_or_none(loc.get("column")) if isinstance(loc, dict) else None

        is_syntax = (code is not None and code.startswith("E9")) or (
            "syntax" in message.casefold() and "invalid" in message.casefold()
        )
        category: DiagnosticCategory = "syntax_error" if is_syntax else "lint_violation"
        diagnostics.append(
            _make_diagnostic(
                category,
                message,
                file_path=filename,
                line=line,
                col=col,
                code=code,
                workdir=workdir,
                redact_fn=redact_fn,
            )
        )

    if not diagnostics and exit_code == 0 and not stderr.strip():
        return VerificationCheckResult(
            kind="ruff",
            outcome="passed",
            command_label=command_label,
            exit_code=0,
            duration_seconds=duration_seconds,
            summary="Ruff passed with 0 violations.",
            excerpt=excerpt,
        )

    if not diagnostics:
        if stderr.strip():
            first_err = next((ln.strip() for ln in stderr.splitlines() if ln.strip()), "Ruff wrote to stderr.")
            diag = _make_diagnostic(
                "infrastructure_failure",
                first_err,
                workdir=workdir,
                redact_fn=redact_fn,
            )
            return VerificationCheckResult(
                kind="ruff",
                outcome="infrastructure_error" if exit_code in (None, 0) else "failed",
                command_label=command_label,
                exit_code=exit_code,
                duration_seconds=duration_seconds,
                diagnostics=(diag,),
                total_diagnostics=1,
                summary="Ruff produced stderr output without structured violations.",
                excerpt=excerpt,
            )
        if exit_code is None:
            diag = _make_diagnostic(
                "unknown_failure",
                "Ruff exit status unknown (exit_code=None); cannot confirm success.",
                workdir=workdir,
                redact_fn=redact_fn,
            )
            return VerificationCheckResult(
                kind="ruff",
                outcome="infrastructure_error",
                command_label=command_label,
                exit_code=None,
                duration_seconds=duration_seconds,
                diagnostics=(diag,),
                total_diagnostics=1,
                summary="Ruff exit status unavailable.",
                excerpt=excerpt,
            )
        diagnostics.append(
            _make_diagnostic(
                "unknown_failure",
                "Ruff exited non-zero without structured violations.",
                workdir=workdir,
                redact_fn=redact_fn,
            )
        )

    total = len(diagnostics)
    bounded = tuple(diagnostics[:MAX_DIAGNOSTICS_PER_CHECK])
    return VerificationCheckResult(
        kind="ruff",
        outcome="failed",
        command_label=command_label,
        exit_code=exit_code,
        duration_seconds=duration_seconds,
        diagnostics=bounded,
        diagnostics_truncated=total > MAX_DIAGNOSTICS_PER_CHECK,
        total_diagnostics=total,
        summary=f"Ruff failed with {total} violation(s).",
        excerpt=excerpt,
    )


def diagnose_verification_output(
    kind: CheckKind,
    stdout: str = "",
    stderr: str = "",
    *,
    exit_code: int | None = None,
    duration_seconds: float = 0.0,
    command_label: str | None = None,
    workdir: Path | None = None,
    redact_fn: Callable[[str], str] | None = None,
    timed_out: bool = False,
) -> VerificationCheckResult:
    """Dispatch captured verification output to the right parser or safe fallback."""
    if kind not in CHECK_KINDS:
        raise ValueError(f"Invalid check kind: {kind!r}")
    label = command_label or kind

    if timed_out:
        combined = "\n".join(part for part in (stdout, stderr) if part).strip()
        diag = _make_diagnostic(
            "timeout",
            f"Verification check '{label}' timed out.",
            workdir=workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind=kind,
            outcome="timed_out",
            command_label=label,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary=f"{label} timed out.",
            excerpt=_sanitize_text(
                combined,
                workdir=workdir,
                redact_fn=redact_fn,
                max_chars=MAX_VERIFY_EXCERPT_CHARS,
            ),
        )

    if kind == "pytest":
        return parse_pytest_output(
            stdout,
            stderr,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
            command_label=label,
            workdir=workdir,
            redact_fn=redact_fn,
        )
    if kind == "pyright":
        return parse_pyright_json(
            stdout,
            stderr,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
            command_label=label,
            workdir=workdir,
            redact_fn=redact_fn,
        )
    if kind == "ruff":
        return parse_ruff_json(
            stdout,
            stderr,
            exit_code=exit_code,
            duration_seconds=duration_seconds,
            command_label=label,
            workdir=workdir,
            redact_fn=redact_fn,
        )

    combined = "\n".join(part for part in (stdout, stderr) if part).strip()
    excerpt = _sanitize_text(
        combined,
        workdir=workdir,
        redact_fn=redact_fn,
        max_chars=MAX_VERIFY_EXCERPT_CHARS,
    )

    if exit_code == 0:
        return VerificationCheckResult(
            kind=kind,
            outcome="passed",
            command_label=label,
            exit_code=0,
            duration_seconds=duration_seconds,
            summary=f"{label} passed.",
            excerpt=excerpt,
        )

    # Conservative fallback for unrecognized/custom output: classify known exception classes,
    # never fabricate file paths or line numbers.
    first_nonempty = next((ln.strip() for ln in combined.splitlines() if ln.strip()), "")
    category = _classify_python_error_text(combined, default="unknown_failure")
    msg = first_nonempty or f"{label} failed with exit code {exit_code}."
    diag = _make_diagnostic(
        category,
        msg,
        workdir=workdir,
        redact_fn=redact_fn,
    )
    return VerificationCheckResult(
        kind=kind,
        outcome="failed",
        command_label=label,
        exit_code=exit_code,
        duration_seconds=duration_seconds,
        diagnostics=(diag,),
        total_diagnostics=1,
        summary=f"{label} failed.",
        excerpt=excerpt,
    )


# ---------------------------------------------------------------------------
# Static AST-only syntax validation (`verify_syntax`)
# ---------------------------------------------------------------------------


def _is_ignored_dir_name(
    name: str,
    ignored_dirs: frozenset[str],
    *,
    case_insensitive: bool | None = None,
) -> bool:
    """Return True if a directory name matches ignored_dirs using filesystem case semantics."""
    use_casefold = (os.name == "nt") if case_insensitive is None else case_insensitive
    if use_casefold:
        folded = name.casefold()
        return any(entry.casefold() == folded for entry in ignored_dirs)
    return name in ignored_dirs


def _ensure_not_ignored_scope(
    target: Path,
    resolved_workdir: Path,
    raw_path: str,
    *,
    is_dir: bool,
    ignored_dirs: frozenset[str],
) -> None:
    """Reject explicit workspace scopes inside ignored directories."""
    rel_parts = target.relative_to(resolved_workdir).parts
    dir_parts = rel_parts if is_dir else rel_parts[:-1]
    raw_parts = [p for p in raw_path.strip().replace("\\", "/").split("/") if p and p != "."]
    raw_dir_parts = raw_parts if is_dir else raw_parts[:-1]
    if any(_is_ignored_dir_name(part, ignored_dirs) for part in dir_parts) or any(
        _is_ignored_dir_name(part, ignored_dirs) for part in raw_dir_parts
    ):
        raise PathSecurityError(
            f"Error: path '{raw_path}' is inside an ignored directory."
        )


def _iter_safe_syntax_entries(
    search_root: Path,
    resolved_workdir: Path,
    ignored_dirs: frozenset[str],
):
    """Yield (kind, entry_path) without following external links, .env*, or ignored dirs."""
    for root_str, dirnames, filenames in os.walk(search_root, followlinks=False):
        root_path = Path(root_str)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if _is_ignored_dir_name(dname, ignored_dirs) or is_protected_dotenv_name(dname):
                continue
            dpath = root_path / dname
            if _is_reparse_link(dpath):
                target = dpath.resolve(strict=False)
                if not target.is_relative_to(resolved_workdir):
                    continue
                if is_protected_dotenv_path(target, resolved_workdir):
                    continue
            kept_dirs.append(dname)
            yield "dir", dpath
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if is_protected_dotenv_name(fname):
                continue
            fpath = root_path / fname
            if _is_reparse_link(fpath):
                target = fpath.resolve(strict=False)
                if not target.is_relative_to(resolved_workdir):
                    continue
                if is_protected_dotenv_path(target, resolved_workdir):
                    continue
            yield "file", fpath


def _format_syntax_exception_message(exc: SyntaxError) -> str:
    """Build a bounded syntax diagnostic without exposing raw secret-bearing source lines."""
    exc_name = type(exc).__name__
    raw_msg = exc.msg if isinstance(exc.msg, str) and exc.msg.strip() else "invalid syntax"
    return f"{exc_name}: {raw_msg}"


def run_verify_syntax(
    workdir: Path,
    *,
    paths: list[str] | None = None,
    path: str = "/",
    max_files: int = MAX_SYNTAX_SCAN_FILES,
    deadline_seconds: float = DEFAULT_SYNTAX_SCAN_DEADLINE_SECONDS,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
    redact_fn: Callable[[str], str] | None = None,
) -> VerificationCheckResult:
    """Statically parse workspace Python files with `ast.parse` only.

    Note: Best-effort ancestor and leaf reparse checks are performed immediately
    before opening each file; on platforms without directory-FD `openat`, an OS
    kernel-level race remains possible if an external attacker mutates ancestors
    between validation and `os.open()`.
    """
    started = time.monotonic()

    if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1:
        raise ValueError("Error [invalid_arguments]: max_files must be a positive integer.")
    if max_files > MAX_SYNTAX_SCAN_FILES_LIMIT:
        raise ValueError(
            f"Error [invalid_arguments]: max_files cannot exceed {MAX_SYNTAX_SCAN_FILES_LIMIT}."
        )
    if (
        isinstance(deadline_seconds, bool)
        or not isinstance(deadline_seconds, (int, float))
        or not math.isfinite(deadline_seconds)
        or deadline_seconds <= 0.0
    ):
        raise ValueError("Error [invalid_arguments]: deadline_seconds must be > 0.")
    if deadline_seconds > MAX_SYNTAX_SCAN_DEADLINE_SECONDS:
        raise ValueError(
            f"Error [invalid_arguments]: deadline_seconds cannot exceed {MAX_SYNTAX_SCAN_DEADLINE_SECONDS}."
        )

    resolved_workdir = workdir.resolve()
    deadline_at = started + float(deadline_seconds)

    targets: dict[str, Path] = {}
    files_truncated = False
    deadline_reached = False
    truncated_unparsed_count = 0

    def _collect_dir_entries(search_root: Path) -> None:
        nonlocal files_truncated, deadline_reached, truncated_unparsed_count
        for entry_kind, entry in _iter_safe_syntax_entries(
            search_root, resolved_workdir, ignored_dirs=ignored_dirs
        ):
            if time.monotonic() >= deadline_at:
                deadline_reached = True
                break
            if entry_kind == "dir" or entry.is_dir():
                continue
            if entry.suffix.casefold() not in PYTHON_SYNTAX_EXTENSIONS:
                continue
            if is_protected_dotenv_path(entry, resolved_workdir):
                continue
            rel = _to_rel_posix(entry, resolved_workdir)
            if rel in targets:
                continue
            if len(targets) >= max_files:
                files_truncated = True
                truncated_unparsed_count += 1
                break
            targets[rel] = entry

    if paths is not None:
        if not isinstance(paths, list) or not paths:
            raise ValueError("Error [invalid_arguments]: paths must be a non-empty list of file or directory paths.")
        if len(paths) > MAX_EXPLICIT_SYNTAX_PATHS:
            raise ValueError(
                f"Error [invalid_arguments]: paths cannot contain more than {MAX_EXPLICIT_SYNTAX_PATHS} entries."
            )
        for raw_entry in paths:
            resolved = resolve_workspace_path(resolved_workdir, raw_entry, allow_root=True)
            if not resolved.exists():
                raise FileNotFoundError(f"Error [not_found]: '{raw_entry}' does not exist.")
            is_dir = resolved.is_dir()
            _ensure_not_ignored_scope(
                resolved, resolved_workdir, raw_entry, is_dir=is_dir, ignored_dirs=ignored_dirs
            )
            if is_dir:
                _collect_dir_entries(resolved)
                if files_truncated or deadline_reached:
                    break
            else:
                if resolved.suffix.casefold() not in PYTHON_SYNTAX_EXTENSIONS:
                    raise ValueError(
                        f"Error [invalid_arguments]: '{raw_entry}' is not a Python file (.py or .pyi)."
                    )
                rel = _to_rel_posix(resolved, resolved_workdir)
                if rel not in targets:
                    if len(targets) >= max_files:
                        files_truncated = True
                        truncated_unparsed_count += 1
                        break
                    targets[rel] = resolved
        command_label = f"verify_syntax({len(paths)} path(s))"
    else:
        if not isinstance(path, str):
            raise ValueError("Error [invalid_arguments]: path must be a string.")
        search_root = resolve_workspace_path(resolved_workdir, path, allow_root=True)
        if not search_root.exists():
            raise FileNotFoundError(f"Error [not_found]: '{path}' does not exist.")
        is_dir = search_root.is_dir()
        _ensure_not_ignored_scope(
            search_root, resolved_workdir, path, is_dir=is_dir, ignored_dirs=ignored_dirs
        )
        if is_dir:
            _collect_dir_entries(search_root)
        else:
            if search_root.suffix.casefold() not in PYTHON_SYNTAX_EXTENSIONS:
                raise ValueError(
                    f"Error [invalid_arguments]: '{path}' is not a Python file (.py or .pyi)."
                )
            rel = _to_rel_posix(search_root, resolved_workdir)
            targets[rel] = search_root
        scope_rel = _to_rel_posix(search_root, resolved_workdir)
        command_label = f"verify_syntax({scope_rel})"

    ordered_rels = sorted(targets.keys())
    diagnostics: list[VerificationDiagnostic] = []
    syntax_error_count = 0
    infra_error_count = 0
    files_checked = 0
    files_skipped = 0

    for idx, rel in enumerate(ordered_rels):
        if time.monotonic() >= deadline_at:
            deadline_reached = True
            files_skipped += len(ordered_rels) - idx
            break
        target_path = targets[rel]
        try:
            _walk_and_validate_ancestors(target_path, resolved_workdir, rel)
            if not target_path.resolve(strict=False).is_relative_to(resolved_workdir):
                raise PathSecurityError(f"Error: {rel} resolves outside the workspace.")
            if is_protected_dotenv_path(target_path, resolved_workdir, rel):
                raise PathSecurityError(f"Error: access to .env files ({rel}) is restricted.")
            source = _read_text_safely(target_path, rel, resolved_workdir, max_file_bytes)
        except PathSecurityError as exc:
            files_skipped += 1
            infra_error_count += 1
            diagnostics.append(
                _make_diagnostic(
                    "infrastructure_failure",
                    str(exc).removeprefix("Error:").strip(),
                    file_path=rel,
                    workdir=resolved_workdir,
                    redact_fn=redact_fn,
                )
            )
            continue
        except (FileNotFoundError, IsADirectoryError, ValueError, OSError) as exc:
            files_skipped += 1
            infra_error_count += 1
            msg = str(exc).removeprefix("Error:").strip() or f"Could not read {rel}."
            diagnostics.append(
                _make_diagnostic(
                    "infrastructure_failure",
                    msg,
                    file_path=rel,
                    workdir=resolved_workdir,
                    redact_fn=redact_fn,
                )
            )
            continue

        files_checked += 1
        try:
            ast.parse(source, filename=rel)
        except SyntaxError as exc:
            syntax_error_count += 1
            line = exc.lineno if isinstance(exc.lineno, int) and exc.lineno >= 1 else None
            col = exc.offset if isinstance(exc.offset, int) and exc.offset >= 1 else None
            diagnostics.append(
                _make_diagnostic(
                    "syntax_error",
                    _format_syntax_exception_message(exc),
                    file_path=rel,
                    line=line,
                    col=col,
                    code=type(exc).__name__,
                    workdir=resolved_workdir,
                    redact_fn=redact_fn,
                )
            )
        except (RecursionError, MemoryError, ValueError) as exc:
            files_skipped += 1
            infra_error_count += 1
            diagnostics.append(
                _make_diagnostic(
                    "infrastructure_failure",
                    f"AST parsing aborted ({type(exc).__name__}).",
                    file_path=rel,
                    workdir=resolved_workdir,
                    redact_fn=redact_fn,
                )
            )

    duration = max(0.0, time.monotonic() - started)

    partial_notes: list[str] = []
    if files_truncated:
        partial_notes.append(f"file_limit={max_files}")
        files_skipped += truncated_unparsed_count
    if deadline_reached:
        partial_notes.append(f"deadline={deadline_seconds}s")
    if files_checked == 0 and files_skipped == 0 and not partial_notes:
        partial_notes.append("no_python_files")
    partial_reason = ", ".join(partial_notes)

    # Deterministic precedence: syntax errors > deadline timeout > infra errors > file budget > clean pass.
    if syntax_error_count > 0:
        outcome: CheckOutcome = "failed"
        exit_code: int | None = 1
        incomplete_note = (
            f"; scan incomplete ({partial_reason})"
            if (files_truncated or deadline_reached)
            else ""
        )
        summary = (
            f"Syntax check failed: {syntax_error_count} syntax error(s)"
            + (f", {infra_error_count} unreadable/aborted file(s)" if infra_error_count else "")
            + f" across {files_checked} file(s){incomplete_note}."
        )
    elif deadline_reached:
        outcome = "timed_out"
        exit_code = None
        diagnostics.append(
            _make_diagnostic(
                "timeout",
                f"Syntax scan exceeded deadline ({deadline_seconds}s) after checking {files_checked} file(s); scan incomplete.",
                workdir=resolved_workdir,
                redact_fn=redact_fn,
            )
        )
        summary = (
            f"Syntax check timed out after checking {files_checked} file(s)"
            + (f" ({files_skipped} skipped/unscanned)" if files_skipped else "")
            + "; scan incomplete."
        )
    elif infra_error_count > 0:
        outcome = "infrastructure_error"
        exit_code = 1
        summary = (
            f"Syntax check incomplete: {infra_error_count} unreadable/aborted file(s) "
            f"({files_checked} parsed cleanly)"
            + (f"; stopped at {partial_reason}" if files_truncated else "")
            + "."
        )
    elif files_truncated:
        outcome = "skipped_budget"
        exit_code = None
        summary = (
            f"Syntax check incomplete: file limit {max_files} reached after checking "
            f"{files_checked} file(s); additional Python files remain unparsed."
        )
    else:
        outcome = "passed"
        exit_code = 0
        if files_checked == 0:
            summary = "No Python files found in scope."
        else:
            summary = f"Syntax check passed across {files_checked} Python file(s)."

    total_diags = len(diagnostics)
    bounded_diags = tuple(diagnostics[:MAX_DIAGNOSTICS_PER_CHECK])
    return VerificationCheckResult(
        kind="syntax",
        outcome=outcome,
        command_label=command_label,
        exit_code=exit_code,
        duration_seconds=duration,
        diagnostics=bounded_diags,
        diagnostics_truncated=total_diags > MAX_DIAGNOSTICS_PER_CHECK,
        total_diagnostics=total_diags,
        summary=summary,
        files_checked=files_checked,
        files_skipped=files_skipped,
        partial_reason=partial_reason,
        targets=tuple(ordered_rels),
    )


# ---------------------------------------------------------------------------
# Deterministic, bounded human- and agent-readable formatting
# ---------------------------------------------------------------------------


def _format_diag_line(diag: VerificationDiagnostic) -> str:
    """Format one diagnostic entry deterministically."""
    loc = ""
    if diag.file_path:
        loc = diag.file_path
        if diag.line is not None:
            loc += f":L{diag.line}"
            if diag.col is not None:
                loc += f":C{diag.col}"
        loc += " "
    code_part = f" ({diag.code})" if diag.code else ""
    return f"  - [{diag.category}{code_part}] {loc}{diag.message}"


def format_verification_check(
    result: VerificationCheckResult,
    *,
    max_chars: int = MAX_VERIFY_OUTPUT_CHARS,
    redact_fn: Callable[[str], str] | None = None,
    interpretation: VerificationInterpretation | None = None,
) -> str:
    """Render a VerificationCheckResult into bounded, secret-safe text."""
    scan_label = f"partial ({result.partial_reason})" if result.partial_reason else "complete"
    exit_label = str(result.exit_code) if result.exit_code is not None else "n/a"
    lines: list[str] = [
        f"Verification Check: {result.command_label} | Kind: {result.kind} | Outcome: {result.outcome}",
        (
            f"Exit Code: {exit_label} | Duration: {result.duration_seconds:.3f}s | "
            f"Scan: {scan_label} | Digest: {result.digest}"
        ),
        (
            f"Files Checked: {result.files_checked} | Files Skipped: {result.files_skipped} | "
            f"Diagnostics: {len(result.diagnostics)} shown of {result.total_diagnostics}"
        ),
    ]
    if result.summary:
        lines.append(f"Summary: {result.summary}")
    if interpretation is not None:
        lines.append(
            f"Interpretation: status={interpretation.status} | attribution={interpretation.attribution}"
        )
        if interpretation.failure_locations:
            lines.append(
                f"Locations: {', '.join(interpretation.failure_locations[:5])}"
            )

    if result.diagnostics:
        lines.append("Diagnostics:")
        for diag in result.diagnostics:
            lines.append(_format_diag_line(diag))
        if result.diagnostics_truncated:
            omitted = max(0, result.total_diagnostics - len(result.diagnostics))
            lines.append(f"  ... ({omitted} additional diagnostic(s) omitted)")
    else:
        lines.append("Diagnostics: (none)")

    if result.excerpt and result.outcome != "passed":
        lines.append("Excerpt:")
        lines.append(result.excerpt)

    rendered = _apply_secret_redaction("\n".join(lines), redact_fn)
    return _bound_output(rendered, max_chars)


def format_verification_suite(
    suite: VerificationSuiteResult,
    *,
    max_chars: int = MAX_VERIFY_OUTPUT_CHARS,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Render a VerificationSuiteResult into bounded, secret-safe text."""
    lines: list[str] = [
        f"Verification Suite: Status={suite.status} | Checks={len(suite.checks)} | Digest={suite.digest}",
        f"Total Duration: {(suite.total_duration_seconds or 0.0):.3f}s | Truncated: {suite.diagnostics_truncated}",
    ]
    if suite.summary:
        lines.append(f"Summary: {suite.summary}")

    for idx, chk in enumerate(suite.checks, start=1):
        scan_note = f"; scan={chk.partial_reason}" if chk.partial_reason else ""
        lines.append(
            f"{idx}. [{chk.kind}] {chk.command_label} -> {chk.outcome} "
            f"(exit={chk.exit_code}, diags={len(chk.diagnostics)}/{chk.total_diagnostics}{scan_note})"
        )
        for diag in chk.diagnostics:
            lines.append("  " + _format_diag_line(diag))

    rendered = _apply_secret_redaction("\n".join(lines), redact_fn)
    return _bound_output(rendered, max_chars)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Workspace-confined, approval-gated pytest verification execution (Phase 8C.2)
# ---------------------------------------------------------------------------

_PYTEST_NODE_SUFFIX_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.:/\[\]-]{0,199}$")
_PYTEST_KEYWORD_RE = re.compile(r"^[A-Za-z0-9_.\s()\[\]-]{1,120}$")
_PYTEST_CONFIG_CANDIDATES: tuple[tuple[str, str | None], ...] = (
    ("pytest.ini", None),
    (".pytest.ini", None),
    ("pyproject.toml", "[tool.pytest"),
    ("tox.ini", "[pytest]"),
    ("setup.cfg", "[tool:pytest]"),
)
_PROXY_ENV_KEYS: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
)


def _decode_bounded_process_stream(
    chunks: list[bytes],
    truncated: bool,
    max_output_bytes: int,
) -> str:
    """Decode bounded captured bytes to UTF-8 text without adding synthetic '(empty)' text."""
    text = b"".join(chunks).decode("utf-8", errors="replace").replace("\r\n", "\n").rstrip("\n")
    if truncated:
        notice = f"[truncated at {max_output_bytes} bytes]"
        return f"{text}\n{notice}" if text else notice
    return text


def _build_pytest_env() -> dict[str, str]:
    """Build restricted child env for pytest (does not provide OS network isolation)."""
    env = build_restricted_env()
    for proxy_key in _PROXY_ENV_KEYS:
        env.pop(proxy_key, None)
    env["PIP_NO_INDEX"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _resolve_pytest_config_args(resolved_workdir: Path) -> list[str]:
    """Keep pytest config and conftest discovery confined strictly within resolved_workdir."""
    root_conftest = resolved_workdir / "conftest.py"
    if root_conftest.exists() or _is_reparse_link(root_conftest):
        resolve_workspace_path(resolved_workdir, "conftest.py")

    for filename, marker in _PYTEST_CONFIG_CANDIDATES:
        candidate = resolved_workdir / filename
        if not candidate.exists() and not _is_reparse_link(candidate):
            continue
        validated = resolve_workspace_path(resolved_workdir, filename)
        if not validated.is_file():
            continue
        if marker is None:
            return ["-c", str(validated)]
        try:
            text = _read_text_safely(
                validated, filename, resolved_workdir, DEFAULT_MAX_FILE_BYTES
            )
        except (OSError, ValueError):
            continue
        if marker in text:
            return ["-c", str(validated)]

    return ["-c", os.devnull]


def _validate_pytest_targets(
    resolved_workdir: Path,
    paths: list[str] | None,
    ignored_dirs: frozenset[str],
) -> list[str]:
    """Validate optional pytest target files, directories, or file::node_id expressions."""
    if paths is None:
        return []
    if not isinstance(paths, list) or not paths:
        raise ValueError(
            "Error [invalid_arguments]: paths must be a non-empty list of test paths or node IDs."
        )
    if len(paths) > MAX_EXPLICIT_SYNTAX_PATHS:
        raise ValueError(
            f"Error [invalid_arguments]: paths cannot exceed {MAX_EXPLICIT_SYNTAX_PATHS} entries."
        )

    validated_targets: list[str] = []
    seen: set[str] = set()
    for raw_entry in paths:
        if not isinstance(raw_entry, str):
            raise TypeError("Error [invalid_arguments]: each test path must be a string.")
        cleaned = raw_entry.strip()
        if not cleaned or "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
            raise ValueError("Error [invalid_arguments]: test path must be non-empty single-line text.")
        if cleaned.startswith("-"):
            raise ValueError(
                "Error [invalid_arguments]: test path must not start with '-' (option injection is disallowed)."
            )

        if "::" in cleaned:
            raw_file, node_suffix = cleaned.split("::", 1)
            if not raw_file.strip() or not node_suffix:
                raise ValueError(
                    f"Error [invalid_arguments]: malformed pytest node target {raw_entry!r}."
                )
            if not _PYTEST_NODE_SUFFIX_RE.match(node_suffix):
                raise ValueError(
                    f"Error [invalid_arguments]: invalid pytest node selector {raw_entry!r}."
                )
        else:
            raw_file = cleaned
            node_suffix = ""

        resolved = resolve_workspace_path(resolved_workdir, raw_file, allow_root=True)
        if not resolved.exists():
            raise FileNotFoundError(f"Error [not_found]: '{raw_file}' does not exist.")
        is_dir = resolved.is_dir()
        _ensure_not_ignored_scope(
            resolved, resolved_workdir, raw_file, is_dir=is_dir, ignored_dirs=ignored_dirs
        )
        if node_suffix:
            if is_dir or resolved.suffix.casefold() != ".py":
                raise ValueError(
                    f"Error [invalid_arguments]: node selector target '{raw_file}' must be a .py file."
                )
        elif not is_dir and resolved.suffix.casefold() != ".py":
            raise ValueError(
                f"Error [invalid_arguments]: '{raw_file}' must be a directory or .py file."
            )

        rel_target = _to_rel_posix(resolved, resolved_workdir)
        formatted = f"{rel_target}::{node_suffix}" if node_suffix else rel_target
        if formatted not in seen:
            seen.add(formatted)
            validated_targets.append(formatted)

    return validated_targets


def _validate_pytest_keyword(keyword: str | None) -> str | None:
    """Validate optional pytest `-k` keyword filter without allowing CLI option injection."""
    if keyword is None:
        return None
    if not isinstance(keyword, str):
        raise TypeError("Error [invalid_arguments]: keyword must be a string or None.")
    cleaned = keyword.strip()
    if not cleaned:
        raise ValueError("Error [invalid_arguments]: keyword must not be empty when provided.")
    if len(cleaned) > MAX_PYTEST_KEYWORD_CHARS:
        raise ValueError(
            f"Error [invalid_arguments]: keyword cannot exceed {MAX_PYTEST_KEYWORD_CHARS} chars."
        )
    if "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise ValueError("Error [invalid_arguments]: keyword must be single-line text.")
    if cleaned.startswith("-"):
        raise ValueError("Error [invalid_arguments]: keyword must not start with '-'.")
    if not _PYTEST_KEYWORD_RE.match(cleaned):
        raise ValueError(
            "Error [invalid_arguments]: keyword contains unsupported characters."
        )
    return cleaned


def _validate_timeout_seconds(
    timeout_seconds: int | None,
    *,
    default_timeout: int,
    max_timeout: int,
) -> int:
    """Validate optional timeout_seconds against configured bounds."""
    if timeout_seconds is not None:
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int):
            raise ValueError("Error [invalid_arguments]: timeout_seconds must be an integer.")
        if timeout_seconds <= 0 or timeout_seconds > max_timeout:
            raise ValueError(
                f"Error [invalid_arguments]: timeout_seconds must be between 1 and {max_timeout}."
            )
        return timeout_seconds
    return max(1, min(default_timeout, max_timeout))


def _validate_analyzer_paths(
    resolved_workdir: Path,
    paths: list[str] | None,
    ignored_dirs: frozenset[str],
) -> list[str]:
    """Validate optional workspace-relative file/directory paths for static analyzers."""
    if paths is None:
        return []
    if not isinstance(paths, list) or not paths:
        raise ValueError(
            "Error [invalid_arguments]: paths must be a non-empty list of workspace paths."
        )
    if len(paths) > MAX_EXPLICIT_SYNTAX_PATHS:
        raise ValueError(
            f"Error [invalid_arguments]: paths cannot exceed {MAX_EXPLICIT_SYNTAX_PATHS} entries."
        )

    validated: list[str] = []
    seen: set[str] = set()
    for raw_entry in paths:
        if not isinstance(raw_entry, str):
            raise TypeError("Error [invalid_arguments]: each path must be a string.")
        cleaned = raw_entry.strip()
        if not cleaned or "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
            raise ValueError("Error [invalid_arguments]: path must be non-empty single-line text.")
        if cleaned.startswith("-"):
            raise ValueError(
                "Error [invalid_arguments]: path must not start with '-' (option injection is disallowed)."
            )
        resolved = resolve_workspace_path(resolved_workdir, cleaned, allow_root=True)
        if not resolved.exists():
            raise FileNotFoundError(f"Error [not_found]: '{cleaned}' does not exist.")
        is_dir = resolved.is_dir()
        _ensure_not_ignored_scope(
            resolved, resolved_workdir, cleaned, is_dir=is_dir, ignored_dirs=ignored_dirs
        )
        if not is_dir and resolved.suffix.casefold() not in PYTHON_SYNTAX_EXTENSIONS:
            raise ValueError(
                f"Error [invalid_arguments]: '{cleaned}' must be a directory or Python (.py/.pyi) file."
            )
        rel_target = _to_rel_posix(resolved, resolved_workdir)
        if rel_target not in seen:
            seen.add(rel_target)
            validated.append(rel_target)
    return validated


def _validate_ruff_select(select: list[str] | None) -> list[str]:
    """Validate optional Ruff rule-code allowlist without permitting CLI option injection."""
    if select is None:
        return []
    if not isinstance(select, list) or not select:
        raise ValueError(
            "Error [invalid_arguments]: select must be a non-empty list of Ruff rule codes."
        )
    if len(select) > MAX_RUFF_SELECT_CODES:
        raise ValueError(
            f"Error [invalid_arguments]: select cannot exceed {MAX_RUFF_SELECT_CODES} rule codes."
        )
    validated: list[str] = []
    seen: set[str] = set()
    for raw_code in select:
        if not isinstance(raw_code, str):
            raise TypeError("Error [invalid_arguments]: each Ruff rule code must be a string.")
        cleaned = raw_code.strip()
        if not cleaned or not _RUFF_RULE_CODE_RE.match(cleaned):
            raise ValueError(
                f"Error [invalid_arguments]: invalid Ruff rule code {raw_code!r}; "
                "expected uppercase prefix/code such as 'E', 'F401', or 'UP035'."
            )
        if cleaned not in seen:
            seen.add(cleaned)
            validated.append(cleaned)
    return validated


def _is_trusted_binary_path(candidate: Path) -> bool:
    """Return True for regular trusted executable binaries, rejecting .cmd/.bat shims on Windows."""
    if not candidate.is_file():
        return False
    if os.name == "nt":
        return candidate.suffix.casefold() == ".exe"
    return os.access(candidate, os.X_OK)


def resolve_workspace_python_executable(
    workdir: Path,
    *,
    fallback_executable: str | Path | None = None,
    platform_name: str | None = None,
) -> str:
    """Resolve a workspace-local .venv Python interpreter if safely confined within workdir.

    Falls back to ``fallback_executable`` (defaulting to ``sys.executable``) whenever the
    workspace interpreter is missing, inaccessible, or escapes ``workdir`` via symlinks
    or Windows junctions.
    """
    fallback = str(fallback_executable) if fallback_executable is not None else sys.executable
    try:
        resolved_workdir = workdir.resolve(strict=True)
    except (OSError, ValueError):
        return fallback

    target_os = platform_name if platform_name is not None else os.name
    rel_candidate = ".venv/Scripts/python.exe" if target_os == "nt" else ".venv/bin/python"

    try:
        candidate = resolve_workspace_path(resolved_workdir, rel_candidate)
        if not candidate.exists() or not candidate.is_file():
            return fallback
        final_resolved = candidate.resolve(strict=True)
        if not final_resolved.is_relative_to(resolved_workdir) or not final_resolved.is_file():
            return fallback
        return str(final_resolved)
    except (PathSecurityError, OSError, ValueError):
        return fallback


def _is_path_inside_dir(candidate: Path, root_dir: Path | None) -> bool:
    if root_dir is None:
        return False
    try:
        return candidate.resolve(strict=False).is_relative_to(root_dir.resolve(strict=False))
    except (OSError, ValueError):
        return True


def _resolve_analyzer_command(
    tool_name: Literal["pyright", "ruff"],
    *,
    python_executable: str | Path | None = None,
    executable_override: str | Path | None = None,
    reject_inside_dir: Path | None = None,
) -> list[str] | None:
    """Resolve a trusted local analyzer via active Python module or .exe binary (no .cmd/.bat/npx)."""
    if executable_override is not None:
        cand = Path(executable_override)
        if _is_path_inside_dir(cand, reject_inside_dir):
            return None
        return [str(cand)] if _is_trusted_binary_path(cand) else None

    py_exe = str(python_executable) if python_executable is not None else sys.executable
    if (
        python_executable is None
        and importlib.util.find_spec(tool_name) is not None
        and not _is_path_inside_dir(Path(py_exe), reject_inside_dir)
    ):
        return [py_exe, "-I", "-m", tool_name]

    bin_name = f"{tool_name}.exe" if os.name == "nt" else tool_name
    venv_bin = Path(py_exe).resolve().parent / bin_name
    if _is_trusted_binary_path(venv_bin) and not _is_path_inside_dir(venv_bin, reject_inside_dir):
        return [str(venv_bin)]

    found = shutil.which(tool_name)
    if found:
        found_path = Path(found)
        if _is_trusted_binary_path(found_path) and not _is_path_inside_dir(found_path, reject_inside_dir):
            return [str(found_path)]

    return None


def _run_bounded_command(
    argv: list[str],
    *,
    cwd: Path,
    timeout_seconds: int,
    max_output_bytes: int,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str, int | None, float, bool]:
    """Execute a command with shell=False, bounded stdout/stderr, and timeout tree cleanup."""
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    started = time.monotonic()
    proc: subprocess.Popen[bytes] = subprocess.Popen(
        argv,
        cwd=str(cwd),
        env=dict(env) if env is not None else None,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        creationflags=creationflags,
    )

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    stdout_truncated = [False]
    stderr_truncated = [False]

    t_out = threading.Thread(
        target=_read_stream_bounded,
        args=(proc.stdout, max_output_bytes, stdout_chunks, stdout_truncated),
        daemon=True,
    )
    t_err = threading.Thread(
        target=_read_stream_bounded,
        args=(proc.stderr, max_output_bytes, stderr_chunks, stderr_truncated),
        daemon=True,
    )
    t_out.start()
    t_err.start()

    timed_out = False
    try:
        exit_code: int | None = proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_tree(proc)
        exit_code = proc.poll()

    t_out.join(timeout=2)
    t_err.join(timeout=2)
    duration = max(0.0, time.monotonic() - started)

    stdout_text = _decode_bounded_process_stream(stdout_chunks, stdout_truncated[0], max_output_bytes)
    stderr_text = _decode_bounded_process_stream(stderr_chunks, stderr_truncated[0], max_output_bytes)
    return stdout_text, stderr_text, exit_code, duration, timed_out


def run_pytest_verification(
    workdir: Path,
    *,
    paths: list[str] | None = None,
    keyword: str | None = None,
    maxfail: int | None = None,
    timeout_seconds: int | None = None,
    default_timeout: int = DEFAULT_TIMEOUT_SECONDS,
    max_timeout: int = DEFAULT_MAX_TIMEOUT_SECONDS,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
    redact_fn: Callable[[str], str] | None = None,
    python_executable: str | Path | None = None,
) -> VerificationCheckResult:
    """Execute pytest inside workdir using structured args and return a bounded result."""
    resolved_workdir = workdir.resolve()
    targets = _validate_pytest_targets(resolved_workdir, paths, ignored_dirs)
    clean_keyword = _validate_pytest_keyword(keyword)

    if maxfail is not None:
        if isinstance(maxfail, bool) or not isinstance(maxfail, int):
            raise ValueError("Error [invalid_arguments]: maxfail must be an integer.")
        if maxfail < 1 or maxfail > MAX_PYTEST_MAXFAIL:
            raise ValueError(
                f"Error [invalid_arguments]: maxfail must be between 1 and {MAX_PYTEST_MAXFAIL}."
            )

    eff_timeout = _validate_timeout_seconds(
        timeout_seconds,
        default_timeout=default_timeout,
        max_timeout=max_timeout,
    )

    py_exe = (
        str(python_executable)
        if python_executable is not None
        else resolve_workspace_python_executable(resolved_workdir)
    )
    config_args = _resolve_pytest_config_args(resolved_workdir)

    argv: list[str] = [
        py_exe,
        "-m",
        "pytest",
        "--rootdir",
        str(resolved_workdir),
        "--confcutdir",
        str(resolved_workdir),
        *config_args,
        "--disable-plugin-autoload",
        "-p",
        "no:cacheprovider",
        "--tb=short",
    ]
    if maxfail is not None:
        argv.append(f"--maxfail={maxfail}")
    if clean_keyword is not None:
        argv.extend(["-k", clean_keyword])
    if targets:
        argv.append("--")
        argv.extend(targets)

    label = f"pytest ({len(targets)} target(s))" if targets else "pytest"
    env = _build_pytest_env()
    started = time.monotonic()

    try:
        stdout_text, stderr_text, exit_code, duration, timed_out = _run_bounded_command(
            argv,
            cwd=resolved_workdir,
            timeout_seconds=eff_timeout,
            max_output_bytes=max_output_bytes,
            env=env,
        )
    except FileNotFoundError:
        duration = max(0.0, time.monotonic() - started)
        diag = _make_diagnostic(
            "dependency_error",
            "Configured Python interpreter could not be executed for pytest.",
            workdir=resolved_workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="pytest",
            outcome="tool_unavailable",
            command_label=label,
            exit_code=None,
            duration_seconds=duration,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Python interpreter unavailable for pytest.",
            targets=tuple(targets),
        )
    except OSError as exc:
        duration = max(0.0, time.monotonic() - started)
        diag = _make_diagnostic(
            "infrastructure_failure",
            f"Failed to launch pytest process ({type(exc).__name__}).",
            workdir=resolved_workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="pytest",
            outcome="infrastructure_error",
            command_label=label,
            exit_code=None,
            duration_seconds=duration,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Failed to launch pytest.",
            targets=tuple(targets),
        )

    return replace(
        diagnose_verification_output(
            "pytest",
            stdout=stdout_text,
            stderr=stderr_text,
            exit_code=exit_code,
            duration_seconds=duration,
            command_label=label,
            workdir=resolved_workdir,
            redact_fn=redact_fn,
            timed_out=timed_out,
        ),
        targets=tuple(targets),
        digest="",
    )


def run_pyright_verification(
    workdir: Path,
    *,
    paths: list[str] | None = None,
    timeout_seconds: int | None = None,
    default_timeout: int = DEFAULT_TIMEOUT_SECONDS,
    max_timeout: int = DEFAULT_MAX_TIMEOUT_SECONDS,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
    redact_fn: Callable[[str], str] | None = None,
    python_executable: str | Path | None = None,
    executable_override: str | Path | None = None,
) -> VerificationCheckResult:
    """Execute Pyright (--outputjson) inside workdir using structured args."""
    resolved_workdir = workdir.resolve()
    targets = _validate_analyzer_paths(resolved_workdir, paths, ignored_dirs)
    eff_timeout = _validate_timeout_seconds(
        timeout_seconds,
        default_timeout=default_timeout,
        max_timeout=max_timeout,
    )
    label = f"pyright ({len(targets)} target(s))" if targets else "pyright --outputjson"
    py_exe = str(python_executable) if python_executable is not None else sys.executable
    base_cmd = _resolve_analyzer_command(
        "pyright",
        python_executable=python_executable,
        executable_override=executable_override,
        reject_inside_dir=resolved_workdir,
    )
    if base_cmd is None:
        diag = _make_diagnostic(
            "dependency_error",
            "Pyright is not available as an active Python module or trusted .exe binary.",
            workdir=resolved_workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="pyright",
            outcome="tool_unavailable",
            command_label=label,
            exit_code=None,
            duration_seconds=0.0,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Pyright executable/module not found.",
            targets=tuple(targets),
        )

    argv = [
        *base_cmd,
        "--outputjson",
        "--pythonpath",
        py_exe,
        *(targets if targets else ["."]),
    ]
    started = time.monotonic()
    try:
        stdout_text, stderr_text, exit_code, duration, timed_out = _run_bounded_command(
            argv,
            cwd=resolved_workdir,
            timeout_seconds=eff_timeout,
            max_output_bytes=max_output_bytes,
            env=_build_pytest_env(),
        )
    except FileNotFoundError:
        duration = max(0.0, time.monotonic() - started)
        diag = _make_diagnostic(
            "dependency_error",
            "Pyright binary could not be executed.",
            workdir=resolved_workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="pyright",
            outcome="tool_unavailable",
            command_label=label,
            exit_code=None,
            duration_seconds=duration,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Pyright binary unavailable.",
            targets=tuple(targets),
        )
    except OSError as exc:
        duration = max(0.0, time.monotonic() - started)
        diag = _make_diagnostic(
            "infrastructure_failure",
            f"Failed to launch Pyright process ({type(exc).__name__}).",
            workdir=resolved_workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="pyright",
            outcome="infrastructure_error",
            command_label=label,
            exit_code=None,
            duration_seconds=duration,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Failed to launch Pyright.",
            targets=tuple(targets),
        )

    return replace(
        diagnose_verification_output(
            "pyright",
            stdout=stdout_text,
            stderr=stderr_text,
            exit_code=exit_code,
            duration_seconds=duration,
            command_label=label,
            workdir=resolved_workdir,
            redact_fn=redact_fn,
            timed_out=timed_out,
        ),
        targets=tuple(targets),
        digest="",
    )


def run_ruff_verification(
    workdir: Path,
    *,
    paths: list[str] | None = None,
    select: list[str] | None = None,
    timeout_seconds: int | None = None,
    default_timeout: int = DEFAULT_TIMEOUT_SECONDS,
    max_timeout: int = DEFAULT_MAX_TIMEOUT_SECONDS,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
    redact_fn: Callable[[str], str] | None = None,
    python_executable: str | Path | None = None,
    executable_override: str | Path | None = None,
) -> VerificationCheckResult:
    """Execute Ruff in check-only mode (--no-fix --output-format json) inside workdir."""
    resolved_workdir = workdir.resolve()
    targets = _validate_analyzer_paths(resolved_workdir, paths, ignored_dirs)
    clean_select = _validate_ruff_select(select)
    eff_timeout = _validate_timeout_seconds(
        timeout_seconds,
        default_timeout=default_timeout,
        max_timeout=max_timeout,
    )
    label = f"ruff check ({len(targets)} target(s))" if targets else "ruff check --no-fix"
    base_cmd = _resolve_analyzer_command(
        "ruff",
        python_executable=python_executable,
        executable_override=executable_override,
        reject_inside_dir=resolved_workdir,
    )
    if base_cmd is None:
        diag = _make_diagnostic(
            "dependency_error",
            "Ruff is not available as an active Python module or trusted .exe binary.",
            workdir=resolved_workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="ruff",
            outcome="tool_unavailable",
            command_label=label,
            exit_code=None,
            duration_seconds=0.0,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Ruff executable/module not found.",
            targets=tuple(targets),
        )

    argv: list[str] = [
        *base_cmd,
        "check",
        "--no-fix",
        "--output-format",
        "json",
    ]
    if clean_select:
        argv.extend(["--select", ",".join(clean_select)])
    argv.extend(targets if targets else ["."])

    started = time.monotonic()
    try:
        stdout_text, stderr_text, exit_code, duration, timed_out = _run_bounded_command(
            argv,
            cwd=resolved_workdir,
            timeout_seconds=eff_timeout,
            max_output_bytes=max_output_bytes,
            env=_build_pytest_env(),
        )
    except FileNotFoundError:
        duration = max(0.0, time.monotonic() - started)
        diag = _make_diagnostic(
            "dependency_error",
            "Ruff binary could not be executed.",
            workdir=resolved_workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="ruff",
            outcome="tool_unavailable",
            command_label=label,
            exit_code=None,
            duration_seconds=duration,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Ruff binary unavailable.",
            targets=tuple(targets),
        )
    except OSError as exc:
        duration = max(0.0, time.monotonic() - started)
        diag = _make_diagnostic(
            "infrastructure_failure",
            f"Failed to launch Ruff process ({type(exc).__name__}).",
            workdir=resolved_workdir,
            redact_fn=redact_fn,
        )
        return VerificationCheckResult(
            kind="ruff",
            outcome="infrastructure_error",
            command_label=label,
            exit_code=None,
            duration_seconds=duration,
            diagnostics=(diag,),
            total_diagnostics=1,
            summary="Failed to launch Ruff.",
            targets=tuple(targets),
        )

    return replace(
        diagnose_verification_output(
            "ruff",
            stdout=stdout_text,
            stderr=stderr_text,
            exit_code=exit_code,
            duration_seconds=duration,
            command_label=label,
            workdir=resolved_workdir,
            redact_fn=redact_fn,
            timed_out=timed_out,
        ),
        targets=tuple(targets),
        digest="",
    )


# ---------------------------------------------------------------------------
# Workspace-bound LangChain verification tools
# ---------------------------------------------------------------------------


def _safe_tool_error(exc: BaseException, category: str) -> str:
    """Normalize tool errors to structured `Error [category]: ...` without secrets."""
    raw = str(exc).strip()
    if raw.startswith("Error ["):
        cleaned = raw
    elif raw.startswith("Error:"):
        cleaned = f"Error [{category}]: {raw[len('Error:'):].strip()}"
    else:
        cleaned = f"Error [{category}]: {raw or type(exc).__name__}"
    return _sanitize_text(cleaned, max_chars=MAX_VERIFY_OUTPUT_CHARS, preserve_newlines=False)


def create_verification_tools(
    workdir: Path,
    *,
    max_files: int = MAX_SYNTAX_SCAN_FILES,
    deadline_seconds: float = DEFAULT_SYNTAX_SCAN_DEADLINE_SECONDS,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_output_chars: int = MAX_VERIFY_OUTPUT_CHARS,
    default_timeout: int = DEFAULT_TIMEOUT_SECONDS,
    max_timeout: int = DEFAULT_MAX_TIMEOUT_SECONDS,
    max_process_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
    redact_fn: Callable[[str], str] | None = None,
) -> list[BaseTool]:
    """Create workspace-bound verification tools (`verify_syntax` and approval-gated `run_pytest`)."""
    resolved_workdir = workdir.resolve()
    eff_max_files = max(1, min(max_files, MAX_SYNTAX_SCAN_FILES_LIMIT))
    eff_deadline = max(0.05, min(float(deadline_seconds), MAX_SYNTAX_SCAN_DEADLINE_SECONDS))
    eff_output_chars = max(256, min(int(max_output_chars), MAX_VERIFY_OUTPUT_CHARS))

    @tool("verify_syntax")
    def verify_syntax(paths: list[str] | None = None, path: str = "/") -> str:
        """Statically parse workspace Python files with ast.parse without executing code.

        Args:
            paths: Optional explicit list of workspace-relative Python file or directory paths.
            path: Workspace-relative file or directory path to scan when `paths` is omitted (default "/").
        """
        try:
            result = run_verify_syntax(
                resolved_workdir,
                paths=paths,
                path=path,
                max_files=eff_max_files,
                deadline_seconds=eff_deadline,
                max_file_bytes=max_file_bytes,
                ignored_dirs=ignored_dirs,
                redact_fn=redact_fn,
            )
            return format_verification_check(
                result,
                max_chars=eff_output_chars,
                redact_fn=redact_fn,
                interpretation=interpret_verification_result(result),
            )
        except PathSecurityError as exc:
            return _safe_tool_error(exc, "path_security")
        except FileNotFoundError as exc:
            return _safe_tool_error(exc, "not_found")
        except (TypeError, ValueError) as exc:
            msg = str(exc)
            if "Error [" in msg:
                return _sanitize_text(msg, workdir=resolved_workdir, redact_fn=redact_fn, max_chars=eff_output_chars)
            return _safe_tool_error(exc, "invalid_arguments")
        except Exception as exc:  # noqa: BLE001 - pragma: no cover - defensive @tool boundary
            return _safe_tool_error(exc, "internal_error")

    def _format_subprocess_result(result: VerificationCheckResult) -> str:
        formatted = format_verification_check(
            result,
            max_chars=eff_output_chars,
            redact_fn=redact_fn,
            interpretation=interpret_verification_result(result),
        )
        if result.outcome == "timed_out":
            return _bound_output(f"Error [timeout]:\n{formatted}", eff_output_chars)
        if result.outcome == "tool_unavailable":
            return _bound_output(f"Error [not_found]:\n{formatted}", eff_output_chars)
        if result.outcome in {"invalid_configuration", "infrastructure_error"}:
            return _bound_output(f"Error [command_failed]:\n{formatted}", eff_output_chars)
        return formatted

    @tool("run_pytest")
    def run_pytest(
        paths: list[StrictStr] | None = None,
        keyword: StrictStr | None = None,
        maxfail: StrictInt | None = None,
        timeout_seconds: StrictInt | None = None,
    ) -> str:
        """Run pytest inside the workspace using the active Python interpreter.

        Warning: Approved pytest execution runs repository Python code and tests
        with the permissions of the current OS/Windows user (requires HITL approval).

        Args:
            paths: Optional list of workspace-relative test files, directories, or `file.py::test_name` targets.
            keyword: Optional pytest `-k` expression (must not start with `-`).
            maxfail: Optional positive integer limit on failures before stopping.
            timeout_seconds: Optional timeout in seconds (1 to configured max).
        """
        try:
            result = run_pytest_verification(
                resolved_workdir,
                paths=paths,
                keyword=keyword,
                maxfail=maxfail,
                timeout_seconds=timeout_seconds,
                default_timeout=default_timeout,
                max_timeout=max_timeout,
                max_output_bytes=max_process_output_bytes,
                ignored_dirs=ignored_dirs,
                redact_fn=redact_fn,
            )
            return _format_subprocess_result(result)
        except PathSecurityError as exc:
            return _safe_tool_error(exc, "path_security")
        except FileNotFoundError as exc:
            return _safe_tool_error(exc, "not_found")
        except (TypeError, ValueError) as exc:
            msg = str(exc)
            if "Error [" in msg:
                return _sanitize_text(msg, workdir=resolved_workdir, redact_fn=redact_fn, max_chars=eff_output_chars)
            return _safe_tool_error(exc, "invalid_arguments")
        except Exception as exc:  # noqa: BLE001 - pragma: no cover - defensive @tool boundary
            return _safe_tool_error(exc, "internal_error")

    @tool("run_pyright")
    def run_pyright(
        paths: list[StrictStr] | None = None,
        timeout_seconds: StrictInt | None = None,
    ) -> str:
        """Run Pyright static type checking (--outputjson) inside the workspace.

        Args:
            paths: Optional list of workspace-relative Python (.py/.pyi) files or directories.
            timeout_seconds: Optional timeout in seconds (1 to configured max).
        """
        try:
            result = run_pyright_verification(
                resolved_workdir,
                paths=paths,
                timeout_seconds=timeout_seconds,
                default_timeout=default_timeout,
                max_timeout=max_timeout,
                max_output_bytes=max_process_output_bytes,
                ignored_dirs=ignored_dirs,
                redact_fn=redact_fn,
            )
            return _format_subprocess_result(result)
        except PathSecurityError as exc:
            return _safe_tool_error(exc, "path_security")
        except FileNotFoundError as exc:
            return _safe_tool_error(exc, "not_found")
        except (TypeError, ValueError) as exc:
            msg = str(exc)
            if "Error [" in msg:
                return _sanitize_text(msg, workdir=resolved_workdir, redact_fn=redact_fn, max_chars=eff_output_chars)
            return _safe_tool_error(exc, "invalid_arguments")
        except Exception as exc:  # noqa: BLE001 - pragma: no cover - defensive @tool boundary
            return _safe_tool_error(exc, "internal_error")

    @tool("run_ruff")
    def run_ruff(
        paths: list[StrictStr] | None = None,
        select: list[StrictStr] | None = None,
        timeout_seconds: StrictInt | None = None,
    ) -> str:
        """Run Ruff static linter in check-only mode (--no-fix) inside the workspace.

        Args:
            paths: Optional list of workspace-relative Python (.py/.pyi) files or directories.
            select: Optional list of up to 20 Ruff rule codes (uppercase prefix/code like 'E', 'F401', 'UP035').
            timeout_seconds: Optional timeout in seconds (1 to configured max).
        """
        try:
            result = run_ruff_verification(
                resolved_workdir,
                paths=paths,
                select=select,
                timeout_seconds=timeout_seconds,
                default_timeout=default_timeout,
                max_timeout=max_timeout,
                max_output_bytes=max_process_output_bytes,
                ignored_dirs=ignored_dirs,
                redact_fn=redact_fn,
            )
            return _format_subprocess_result(result)
        except PathSecurityError as exc:
            return _safe_tool_error(exc, "path_security")
        except FileNotFoundError as exc:
            return _safe_tool_error(exc, "not_found")
        except (TypeError, ValueError) as exc:
            msg = str(exc)
            if "Error [" in msg:
                return _sanitize_text(msg, workdir=resolved_workdir, redact_fn=redact_fn, max_chars=eff_output_chars)
            return _safe_tool_error(exc, "invalid_arguments")
        except Exception as exc:  # noqa: BLE001 - pragma: no cover - defensive @tool boundary
            return _safe_tool_error(exc, "internal_error")

    return [verify_syntax, run_pytest, run_pyright, run_ruff]


VerificationScopeKind = Literal[
    "empty",
    "docs_only",
    "config_only",
    "tests_only",
    "python_source",
    "mixed",
    "non_python",
]

VerificationAttribution = Literal[
    "resolved",
    "likely_current_change",
    "pre_existing",
    "new_unrelated_failure",
    "environment_or_infra",
    "unknown",
]

InterpretationStatus = Literal[
    "passed",
    "failed",
    "not_run",
    "unavailable",
    "timed_out",
    "inconclusive",
]


@dataclass(frozen=True)
class VerificationPlanStep:
    """Single prioritized verification step selected for a set of workspace changes."""

    kind: CheckKind
    tool_name: str
    targets: tuple[str, ...]
    priority: int
    available: bool
    reason: str


@dataclass(frozen=True)
class VerificationPlan:
    """Ordered, workspace-confined verification plan for changed files."""

    scope_kind: VerificationScopeKind
    changed_files: tuple[str, ...]
    steps: tuple[VerificationPlanStep, ...]
    skipped_reasons: tuple[str, ...] = ()
    escalate_after_targeted: bool = False


def format_verification_plan(plan: VerificationPlan) -> str:
    """Render a VerificationPlan into concise guidance for the model prompt."""
    files_preview = ", ".join(plan.changed_files[:5])
    if len(plan.changed_files) > 5:
        files_preview += f", +{len(plan.changed_files) - 5} more"
    lines = [
        f"Scope: {plan.scope_kind} ({len(plan.changed_files)} changed file(s): {files_preview or 'none'})",
    ]
    if plan.steps:
        step_parts: list[str] = []
        for idx, step in enumerate(plan.steps, start=1):
            avail = "" if step.available else " [unavailable]"
            tgt = f" ({', '.join(step.targets[:3])})" if step.targets else ""
            step_parts.append(f"{idx}. {step.tool_name}{tgt}{avail}")
        lines.append("Recommended order: " + "; ".join(step_parts))
        if plan.escalate_after_targeted:
            lines.append("Escalation: run broader test suite after targeted checks pass.")
    else:
        lines.append("Recommended order: none required for this change scope.")
    if plan.skipped_reasons:
        lines.append("Skipped: " + "; ".join(plan.skipped_reasons[:3]))
    return "\n".join(lines)


@dataclass(frozen=True)
class VerificationInterpretation:
    """Structured interpretation and attribution of a VerificationCheckResult."""

    status: InterpretationStatus
    attribution: VerificationAttribution
    affected_files: tuple[str, ...]
    failure_locations: tuple[str, ...]
    summary: str


_DOC_CHANGE_EXTS: frozenset[str] = frozenset({".md", ".rst", ".txt"})
_CONFIG_CHANGE_NAMES: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
        "requirements.lock",
        "pytest.ini",
        "pyrightconfig.json",
        "ruff.toml",
        ".ruff.toml",
        "tox.ini",
        "mypy.ini",
        ".flake8",
        "package.json",
        "tsconfig.json",
    }
)
_CONFIG_CHANGE_EXTS: frozenset[str] = frozenset({".toml", ".yaml", ".yml", ".ini", ".cfg", ".json"})
_PYTHON_TEST_CONFINED_NAMES: frozenset[str] = frozenset({"conftest.py"})


def _is_python_test_path(rel_path: str) -> bool:
    p = Path(rel_path)
    name = p.name.lower()
    parts_lower = [part.lower() for part in p.parts[:-1]]
    return (
        "tests" in parts_lower
        or "test" in parts_lower
        or name in _PYTHON_TEST_CONFINED_NAMES
        or (p.suffix.lower() in PYTHON_SYNTAX_EXTENSIONS and (name.startswith("test_") or name.endswith("_test.py")))
    )


def _normalize_plan_rel_paths(resolved_workdir: Path, raw_paths: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_paths:
        if not isinstance(raw, str) or not raw.strip():
            continue
        try:
            validated = resolve_workspace_path(resolved_workdir, raw)
            rel = _to_rel_posix(validated, resolved_workdir)
        except (PathSecurityError, OSError, ValueError):
            continue
        if rel not in seen:
            seen.add(rel)
            out.append(rel)
    return tuple(out)


def _normalize_target_key(path: str) -> str:
    norm = path.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _is_duplicate_prior_check(
    kind: CheckKind,
    targets: tuple[str, ...],
    prior_checks: Sequence[VerificationCheckResult],
) -> bool:
    """Return True when an identical check already passed or was already reported unavailable."""
    norm_targets = {_normalize_target_key(t) for t in targets if _normalize_target_key(t)}
    for prev in prior_checks:
        if prev.kind != kind:
            continue
        if prev.outcome not in {"passed", "tool_unavailable"}:
            continue
        prev_targets = {_normalize_target_key(t) for t in prev.targets if _normalize_target_key(t)}
        if not norm_targets:
            if not prev_targets and "(" not in prev.command_label:
                return True
            continue
        if prev_targets and prev_targets == norm_targets:
            return True
    return False


def plan_verification_for_changes(
    workdir: Path,
    changed_files: Sequence[str],
    *,
    test_targets: Sequence[str] = (),
    prior_checks: Sequence[VerificationCheckResult] = (),
    check_tool_availability: bool = True,
) -> VerificationPlan:
    """Select and order appropriate verification checks based on changed files and tool availability."""
    resolved_workdir = workdir.resolve()
    clean_changed = _normalize_plan_rel_paths(resolved_workdir, changed_files)
    clean_test_targets = _normalize_plan_rel_paths(resolved_workdir, test_targets)

    if not clean_changed:
        return VerificationPlan(
            scope_kind="empty",
            changed_files=(),
            steps=(),
            skipped_reasons=("No valid workspace changes provided for verification.",),
        )

    py_sources: list[str] = []
    py_tests: list[str] = []
    configs: list[str] = []
    docs: list[str] = []
    non_python: list[str] = []

    for rel in clean_changed:
        p = Path(rel)
        name_l = p.name.lower()
        ext_l = p.suffix.lower()
        if ext_l in PYTHON_SYNTAX_EXTENSIONS:
            if _is_python_test_path(rel):
                py_tests.append(rel)
            else:
                py_sources.append(rel)
        elif name_l in _CONFIG_CHANGE_NAMES or ext_l in _CONFIG_CHANGE_EXTS:
            configs.append(rel)
        elif ext_l in _DOC_CHANGE_EXTS and not name_l.startswith("requirements"):
            docs.append(rel)
        else:
            non_python.append(rel)

    if docs and not (py_sources or py_tests or configs or non_python):
        return VerificationPlan(
            scope_kind="docs_only",
            changed_files=clean_changed,
            steps=(),
            skipped_reasons=("Documentation-only changes: skipping test and static-analysis suites.",),
        )

    if non_python and not (py_sources or py_tests or configs):
        return VerificationPlan(
            scope_kind="non_python",
            changed_files=clean_changed,
            steps=(),
            skipped_reasons=(
                f"Non-Python files changed ({', '.join(non_python[:3])}): Python verification tools are not applicable.",
            ),
        )

    if py_tests and not (py_sources or configs or non_python):
        scope_kind: VerificationScopeKind = "tests_only"
    elif configs and not (py_sources or py_tests or non_python):
        scope_kind = "config_only"
    elif py_sources and not (configs or non_python):
        scope_kind = "python_source"
    else:
        scope_kind = "mixed"

    py_exe = resolve_workspace_python_executable(resolved_workdir)
    analyzer_py = py_exe if py_exe != sys.executable else None

    def _is_tool_available(name: Literal["ruff", "pyright"]) -> bool:
        if not check_tool_availability:
            return True
        cmd = _resolve_analyzer_command(name, python_executable=analyzer_py)
        if cmd is None and analyzer_py is not None:
            cmd = _resolve_analyzer_command(name)
        return cmd is not None

    ruff_ok = _is_tool_available("ruff")
    pyright_ok = _is_tool_available("pyright")

    steps: list[VerificationPlanStep] = []
    skipped: list[str] = []

    all_py = tuple(py_sources + py_tests)
    if all_py:
        if _is_duplicate_prior_check("syntax", all_py, prior_checks):
            skipped.append("Skipped duplicate passed verify_syntax check.")
        else:
            steps.append(
                VerificationPlanStep(
                    kind="syntax",
                    tool_name="verify_syntax",
                    targets=all_py,
                    priority=1,
                    available=True,
                    reason="Fast static Python syntax validation on changed Python files.",
                )
            )

        if not ruff_ok:
            skipped.append("run_ruff unavailable in workspace or Skyre environment.")
        elif _is_duplicate_prior_check("ruff", all_py, prior_checks):
            skipped.append("Skipped duplicate passed run_ruff check.")
        else:
            steps.append(
                VerificationPlanStep(
                    kind="ruff",
                    tool_name="run_ruff",
                    targets=all_py,
                    priority=1,
                    available=True,
                    reason="Fast lint check on changed Python files.",
                )
            )

        if not pyright_ok:
            skipped.append("run_pyright unavailable in workspace or Skyre environment.")
        elif _is_duplicate_prior_check("pyright", all_py, prior_checks):
            skipped.append("Skipped duplicate passed run_pyright check.")
        else:
            steps.append(
                VerificationPlanStep(
                    kind="pyright",
                    tool_name="run_pyright",
                    targets=all_py,
                    priority=2,
                    available=True,
                    reason="Static type check on changed Python files.",
                )
            )

    # Determine pytest targets: prefer explicit test_targets or changed test files before full suite
    effective_test_targets: tuple[str, ...] = ()
    escalate = False
    if clean_test_targets:
        effective_test_targets = clean_test_targets
        escalate = bool(py_sources or configs)
    elif py_tests and not py_sources and not configs:
        effective_test_targets = tuple(py_tests)
        escalate = False
    elif py_tests:
        effective_test_targets = tuple(py_tests)
        escalate = True

    needs_pytest = bool(py_sources or py_tests) or any(
        Path(c).name.lower() in {"pyproject.toml", "pytest.ini", "requirements.txt", "requirements-dev.txt"}
        for c in configs
    )
    if needs_pytest:
        if _is_duplicate_prior_check("pytest", effective_test_targets, prior_checks):
            skipped.append("Skipped duplicate passed run_pytest check.")
        else:
            steps.append(
                VerificationPlanStep(
                    kind="pytest",
                    tool_name="run_pytest",
                    targets=effective_test_targets,
                    priority=2 if effective_test_targets else 3,
                    available=True,
                    reason=(
                        "Run targeted tests covering changed modules."
                        if effective_test_targets
                        else "Run workspace pytest suite."
                    ),
                )
            )
    elif configs:
        if ruff_ok and not _is_duplicate_prior_check("ruff", (), prior_checks):
            steps.append(
                VerificationPlanStep(
                    kind="ruff",
                    tool_name="run_ruff",
                    targets=(),
                    priority=2,
                    available=True,
                    reason="Run Ruff after configuration update.",
                )
            )
        if pyright_ok and not _is_duplicate_prior_check("pyright", (), prior_checks):
            steps.append(
                VerificationPlanStep(
                    kind="pyright",
                    tool_name="run_pyright",
                    targets=(),
                    priority=2,
                    available=True,
                    reason="Run Pyright after configuration update.",
                )
            )

    if non_python:
        skipped.append(
            f"Non-Python changes ({', '.join(non_python[:3])}) are outside Python static/pytest analyzers."
        )

    steps.sort(key=lambda s: (s.priority, s.tool_name))
    return VerificationPlan(
        scope_kind=scope_kind,
        changed_files=clean_changed,
        steps=tuple(steps),
        skipped_reasons=tuple(skipped),
        escalate_after_targeted=escalate,
    )


def interpret_verification_result(
    current: VerificationCheckResult,
    *,
    prior: VerificationCheckResult | None = None,
    baseline: VerificationCheckResult | None = None,
    changed_files: Sequence[str] = (),
) -> VerificationInterpretation:
    """Interpret a VerificationCheckResult with honest failure attribution."""
    affected: list[str] = []
    locations: list[str] = []
    for diag in current.diagnostics:
        if diag.file_path:
            if diag.file_path not in affected:
                affected.append(diag.file_path)
            loc = f"{diag.file_path}:{diag.line}" if diag.line is not None else diag.file_path
            if loc not in locations:
                locations.append(loc)

    if current.outcome == "passed":
        attr: VerificationAttribution = (
            "resolved" if (prior is not None and prior.outcome != "passed") else "unknown"
        )
        return VerificationInterpretation(
            status="passed",
            attribution=attr,
            affected_files=tuple(affected),
            failure_locations=tuple(locations),
            summary=current.summary or f"{current.kind} passed.",
        )

    if current.outcome == "tool_unavailable":
        return VerificationInterpretation(
            status="unavailable",
            attribution="environment_or_infra",
            affected_files=tuple(affected),
            failure_locations=tuple(locations),
            summary=current.summary or f"{current.kind} is unavailable.",
        )

    if current.outcome == "timed_out":
        return VerificationInterpretation(
            status="timed_out",
            attribution="environment_or_infra",
            affected_files=tuple(affected),
            failure_locations=tuple(locations),
            summary=current.summary or f"{current.kind} timed out.",
        )

    if current.outcome in {"infrastructure_error", "invalid_configuration"}:
        return VerificationInterpretation(
            status="inconclusive",
            attribution="environment_or_infra",
            affected_files=tuple(affected),
            failure_locations=tuple(locations),
            summary=current.summary or f"{current.kind} encountered an infrastructure/config error.",
        )

    if current.outcome == "skipped_budget":
        return VerificationInterpretation(
            status="inconclusive",
            attribution="unknown",
            affected_files=tuple(affected),
            failure_locations=tuple(locations),
            summary=current.summary or f"{current.kind} was partial due to scan budget.",
        )

    # current.outcome == "failed"
    curr_sigs = {(d.file_path, d.message) for d in current.diagnostics}
    if baseline is not None and baseline.outcome == "failed":
        base_sigs = {(d.file_path, d.message) for d in baseline.diagnostics}
        if curr_sigs and curr_sigs.issubset(base_sigs):
            return VerificationInterpretation(
                status="failed",
                attribution="pre_existing",
                affected_files=tuple(affected),
                failure_locations=tuple(locations),
                summary=f"Pre-existing {current.kind} failure matching baseline.",
            )

    if prior is not None and prior.outcome == "failed":
        prior_sigs = {(d.file_path, d.message) for d in prior.diagnostics}
        if curr_sigs and prior_sigs and curr_sigs.isdisjoint(prior_sigs):
            return VerificationInterpretation(
                status="failed",
                attribution="new_unrelated_failure",
                affected_files=tuple(affected),
                failure_locations=tuple(locations),
                summary=f"New {current.kind} failure distinct from prior failure.",
            )

    changed_norm = {c.replace("\\", "/").lstrip("./") for c in changed_files if isinstance(c, str)}
    if any(p in changed_norm for p in affected):
        return VerificationInterpretation(
            status="failed",
            attribution="likely_current_change",
            affected_files=tuple(affected),
            failure_locations=tuple(locations),
            summary=current.summary or f"{current.kind} failed in changed file(s).",
        )

    return VerificationInterpretation(
        status="failed",
        attribution="unknown",
        affected_files=tuple(affected),
        failure_locations=tuple(locations),
        summary=current.summary or f"{current.kind} failed.",
    )


__all__ = [
    "CHECK_KINDS",
    "CHECK_OUTCOMES",
    "DEFAULT_SYNTAX_SCAN_DEADLINE_SECONDS",
    "DIAGNOSTIC_CATEGORIES",
    "MAX_DIAGNOSTICS_PER_CHECK",
    "MAX_DIAGNOSTICS_PER_SUITE",
    "MAX_DIAGNOSTIC_MESSAGE_CHARS",
    "MAX_DIAGNOSTIC_PATH_CHARS",
    "MAX_EXPLICIT_SYNTAX_PATHS",
    "MAX_PYTEST_KEYWORD_CHARS",
    "MAX_PYTEST_MAXFAIL",
    "MAX_RUFF_SELECT_CODES",
    "MAX_SYNTAX_SCAN_DEADLINE_SECONDS",
    "MAX_SYNTAX_SCAN_FILES",
    "MAX_SYNTAX_SCAN_FILES_LIMIT",
    "MAX_VERIFY_CODE_CHARS",
    "MAX_VERIFY_COMMAND_LABEL_CHARS",
    "MAX_VERIFY_EXCERPT_CHARS",
    "MAX_VERIFY_OUTPUT_CHARS",
    "MAX_VERIFY_SUMMARY_CHARS",
    "PYTHON_SYNTAX_EXTENSIONS",
    "SUITE_STATUSES",
    "CheckKind",
    "CheckOutcome",
    "DiagnosticCategory",
    "InterpretationStatus",
    "SuiteStatus",
    "VerificationAttribution",
    "VerificationCheckResult",
    "VerificationDiagnostic",
    "VerificationInterpretation",
    "VerificationPlan",
    "VerificationPlanStep",
    "VerificationScopeKind",
    "VerificationSuiteResult",
    "create_verification_tools",
    "derive_suite_status",
    "diagnose_verification_output",
    "format_verification_check",
    "format_verification_plan",
    "format_verification_suite",
    "interpret_verification_result",
    "parse_pyright_json",
    "parse_pytest_output",
    "parse_ruff_json",
    "plan_verification_for_changes",
    "run_pyright_verification",
    "run_pytest_verification",
    "run_ruff_verification",
    "run_verify_syntax",
]
