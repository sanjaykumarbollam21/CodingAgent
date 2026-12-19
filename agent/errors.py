from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.tools import ToolException

from agent.approval_preview import default_redact_text
from agent.planning import PlanValidationError
from tools.filesystem import PathSecurityError, StaleFileError

ToolErrorCategory = Literal[
    "invalid_arguments",
    "not_found",
    "edit_mismatch",
    "command_failed",
    "timeout",
    "syntax_error",
    "search_empty",
    "stale_file",
    "path_security",
    "permission_denied",
    "batch_conflict",
    "dependency_failed",
    "retry_exhausted",
    "network_or_api",
    "rate_limit",
    "memory_policy",
    "internal_error",
]

Recoverability = Literal["recoverable", "non_recoverable"]

VALID_ERROR_CATEGORIES: frozenset[str] = frozenset(
    {
        "invalid_arguments",
        "not_found",
        "edit_mismatch",
        "command_failed",
        "timeout",
        "syntax_error",
        "search_empty",
        "stale_file",
        "path_security",
        "permission_denied",
        "batch_conflict",
        "dependency_failed",
        "retry_exhausted",
        "network_or_api",
        "rate_limit",
        "memory_policy",
        "internal_error",
    }
)

RECOVERABLE_CATEGORIES: frozenset[ToolErrorCategory] = frozenset(
    {
        "invalid_arguments",
        "not_found",
        "edit_mismatch",
        "command_failed",
        "timeout",
        "syntax_error",
        "search_empty",
        "stale_file",
    }
)

UNCERTAIN_MUTATION_TOOLS: frozenset[str] = frozenset(
    {"write_file", "edit_file", "terminal"}
)

MAX_ERROR_MESSAGE_CHARS = 1500
MAX_TOOL_CALL_ID_CHARS = 256
MAX_TOOL_NAME_CHARS = 128
MAX_TOOL_ARG_KEYS = 32
MAX_TOOL_ARG_KEY_CHARS = 128
MAX_TOOL_ARG_DEPTH = 8
MAX_TOOL_ARG_ITEMS = 500
MAX_TOOL_ARG_TOTAL_CHARS = 768 * 1024

_EXTRA_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"([?&](?:api[_-]?key|key|token|access_token|auth)=)([^\s&'\"<>]+)", re.IGNORECASE),
    re.compile(
        r"(['\"]?Authorization['\"]?\s*[:=]\s*['\"]?)"
        r"(?:Bearer\s+|Basic\s+|Token\s+)?([^\s'\",;}\]]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"((?:['\"]|(?<![A-Za-z0-9_-]))x-[a-z0-9-]*api-key['\"]?\s*[:=]\s*['\"]?)([^\s'\",;}\]]+)",
        re.IGNORECASE,
    ),
)

_TRACEBACK_SPLIT_RE = re.compile(r"\bTraceback \(most recent call last\):", re.IGNORECASE)
_TERMINAL_STATUS_RE = re.compile(r"^Status:\s*([a-z_]+)\b", re.MULTILINE)
_EXPLICIT_CATEGORY_TAG_RE = re.compile(r"^Error\s+\[([a-z_]+)\]:", re.IGNORECASE)
_TAVILY_DICT_ERROR_RE = re.compile(
    r"^\s*\{\s*['\"]error['\"]\s*:\s*(.+?)\s*\}\s*$", re.DOTALL
)


@dataclass(frozen=True)
class ClassifiedToolError:
    """Immutable structured representation of a sanitized tool error."""

    category: ToolErrorCategory
    recoverability: Recoverability
    message: str
    tool_name: str = ""
    uncertain_mutation: bool = False

    @property
    def is_recoverable(self) -> bool:
        return self.recoverability == "recoverable"


@dataclass(frozen=True)
class ToolCallValidationResult:
    """Defensive validation result for one model-generated tool call."""

    is_valid: bool
    call_id: str | None
    has_usable_id: bool
    tool_name: str
    args: dict[str, Any]
    error: ClassifiedToolError | None = None


def _recoverability_for(category: ToolErrorCategory) -> Recoverability:
    return "recoverable" if category in RECOVERABLE_CATEGORIES else "non_recoverable"


def redact_and_bound_error_text(
    text: str,
    *,
    redact_fn: Callable[[str], str] | None = None,
    max_chars: int = MAX_ERROR_MESSAGE_CHARS,
) -> str:
    """Strip tracebacks, redact credentials/headers/URL tokens, and bound output length."""
    cleaned = str(text or "").replace("\r\n", "\n")
    tb_match = _TRACEBACK_SPLIT_RE.search(cleaned)
    if tb_match:
        cleaned = cleaned[: tb_match.start()].rstrip()
        if not cleaned:
            cleaned = "Error: internal execution error."

    cleaned = default_redact_text(cleaned)
    for pattern in _EXTRA_SECRET_PATTERNS:
        cleaned = pattern.sub(r"\1[REDACTED]", cleaned)

    if redact_fn is not None:
        cleaned = redact_fn(cleaned)

    cleaned = cleaned.strip()
    if max_chars < 1:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 3].rstrip() + "..."


def _make_error(
    category: ToolErrorCategory,
    message: str,
    *,
    tool_name: str = "",
    uncertain_mutation: bool = False,
    redact_fn: Callable[[str], str] | None = None,
    max_chars: int = MAX_ERROR_MESSAGE_CHARS,
) -> ClassifiedToolError:
    safe_msg = redact_and_bound_error_text(
        message, redact_fn=redact_fn, max_chars=max_chars
    )
    return ClassifiedToolError(
        category=category,
        recoverability=_recoverability_for(category),
        message=safe_msg,
        tool_name=tool_name,
        uncertain_mutation=uncertain_mutation,
    )


def _classify_message_text(
    text: str,
    *,
    tool_name: str = "",
) -> ToolErrorCategory | None:
    """Conservatively classify explicit error text without guessing on normal output."""
    lowered = text.lower()

    if lowered.startswith("the user said no, so this tool call"):
        return "permission_denied"

    if "conflicting mutations target" in lowered or "conflicting change" in lowered:
        return "batch_conflict"

    if (
        "outside the workspace" in lowered
        or "path traversal" in lowered
        or "symlink" in lowered
        or "junction" in lowered
        or "unc path" in lowered
        or "nul byte" in lowered
        or "access to .env files" in lowered
    ):
        return "path_security"

    if (
        "changed on disk after approval preview" in lowered
        or "changed state on disk after approval preview" in lowered
        or "created or replaced on disk after approval preview" in lowered
        or "file identity for" in lowered
        or "missing pre-approval file snapshot" in lowered
        or "expected file snapshot" in lowered
        or "snapshot status" in lowered
    ):
        return "stale_file"

    if tool_name == "save_memory" or "memory note" in lowered or "memory.md has reached" in lowered:
        return "memory_policy"

    if "429" in lowered or "rate limit" in lowered or "quota" in lowered or "resourceexhausted" in lowered:
        return "rate_limit"

    if "old_text not found" in lowered or (
        "old_text found" in lowered and "replace_all=true" in lowered
    ):
        return "edit_mismatch"

    if (
        "does not exist" in lowered
        or "executable not found" in lowered
        or "no such file" in lowered
        or "broken symlink" in lowered
    ):
        return "not_found"

    if "no search results found" in lowered:
        return "search_empty"

    if lowered.startswith("syntaxerror in "):
        return "syntax_error"

    if "timed out" in lowered or "timeoutexpired" in lowered:
        return "timeout"

    if (
        "is a directory" in lowered
        or "is not a directory" in lowered
        or "not a regular file" in lowered
        or "appears to be a binary file" in lowered
        or "not valid utf-8" in lowered
        or "must not be empty" in lowered
        or "must be a" in lowered
        or "must be an integer" in lowered
        or "must be >=" in lowered
        or "must be positive" in lowered
        or "too large" in lowered
        or "exceeds maximum allowed size" in lowered
        or "exceeds the maximum allowed size" in lowered
        or "exceeds file length" in lowered
        or "invalid regular expression" in lowered
        or "invalid status" in lowered
        or "unknown step_id" in lowered
        or "missing or invalid thread context" in lowered
        or "no active task plan exists" in lowered
        or "is not a valid tool" in lowered
        or "validation error" in lowered
        or "toolinvocationerror" in lowered
    ):
        return "invalid_arguments"

    if (
        "connectionerror" in lowered
        or "connecterror" in lowered
        or "getaddrinfo" in lowered
        or "http 401" in lowered
        or "http 403" in lowered
        or "http 5" in lowered
        or "network" in lowered
        or "unreachable" in lowered
    ):
        return "network_or_api"

    return None


def normalize_tavily_error_response(
    content: Any,
    *,
    redact_fn: Callable[[str], str] | None = None,
    max_chars: int = MAX_ERROR_MESSAGE_CHARS,
) -> ClassifiedToolError | None:
    """Detect and sanitize error dicts (or stringified dicts) returned by TavilySearch."""
    raw_err: Any = None
    if isinstance(content, Mapping) and "error" in content:
        raw_err = content.get("error")
    elif isinstance(content, str):
        match = _TAVILY_DICT_ERROR_RE.match(content)
        if not match:
            return None
        raw_err = match.group(1).strip()
    else:
        return None

    if isinstance(raw_err, BaseException):
        return sanitize_tool_exception(
            raw_err,
            tool_name="tavily_search",
            redact_fn=redact_fn,
            max_chars=max_chars,
        )

    err_text = str(raw_err or "")
    lowered = err_text.lower()
    if "429" in lowered or "rate limit" in lowered or "quota" in lowered:
        return _make_error(
            "rate_limit",
            f"Error [rate_limit]: Web search rate limit or quota exceeded. {err_text}",
            tool_name="tavily_search",
            redact_fn=redact_fn,
            max_chars=max_chars,
        )
    if (
        "http" in lowered
        or "401" in lowered
        or "403" in lowered
        or "timeout" in lowered
        or "timed out" in lowered
        or "connect" in lowered
        or "network" in lowered
        or "ssl" in lowered
        or "dns" in lowered
        or "requestexception" in lowered
        or "httperror" in lowered
    ):
        return _make_error(
            "network_or_api",
            f"Error [network_or_api]: Web search request failed ({redact_and_bound_error_text(err_text, redact_fn=redact_fn, max_chars=240)}).",
            tool_name="tavily_search",
            redact_fn=redact_fn,
            max_chars=max_chars,
        )

    # Unknown serialized exception or unexpected failure inside TavilySearch: do not expose raw details.
    return _make_error(
        "internal_error",
        "Error [internal_error]: Web search failed due to an internal tool error.",
        tool_name="tavily_search",
        redact_fn=redact_fn,
        max_chars=max_chars,
    )


def classify_tool_output(
    content: Any,
    *,
    tool_name: str = "",
    status: str | None = None,
    redact_fn: Callable[[str], str] | None = None,
) -> ClassifiedToolError | None:
    """Conservatively classify a ToolMessage / raw tool output if it represents an error."""
    if tool_name == "tavily_search":
        tavily_err = normalize_tavily_error_response(content, redact_fn=redact_fn)
        if tavily_err is not None:
            return tavily_err

    if isinstance(content, Mapping):
        if "error" in content and status == "error":
            return normalize_tavily_error_response(content, redact_fn=redact_fn) or _make_error(
                "internal_error",
                "Error [internal_error]: Tool returned an error payload.",
                tool_name=tool_name,
                redact_fn=redact_fn,
            )
        return None

    text = str(content or "")
    stripped = text.strip()

    if tool_name == "terminal":
        m = _TERMINAL_STATUS_RE.match(stripped)
        if m:
            term_status = m.group(1)
            if term_status == "success":
                return None
            if term_status == "timeout":
                return _make_error(
                    "timeout",
                    stripped,
                    tool_name=tool_name,
                    uncertain_mutation=True,
                    redact_fn=redact_fn,
                )
            if term_status == "launch_error":
                cat: ToolErrorCategory = (
                    "not_found" if "executable not found" in stripped.lower() else "command_failed"
                )
                return _make_error(cat, stripped, tool_name=tool_name, redact_fn=redact_fn)
            if term_status == "failed":
                return _make_error("command_failed", stripped, tool_name=tool_name, redact_fn=redact_fn)
            if term_status == "error":
                cat = _classify_message_text(stripped, tool_name=tool_name) or "invalid_arguments"
                return _make_error(cat, stripped, tool_name=tool_name, redact_fn=redact_fn)

    explicit_error_prefix = (
        stripped.lower().startswith("error:")
        or stripped.lower().startswith("error [")
        or stripped.lower().startswith("syntaxerror in ")
        or stripped.lower().startswith("the user said no, so this tool call")
    )

    if status != "error" and not explicit_error_prefix:
        return None

    tag_match = _EXPLICIT_CATEGORY_TAG_RE.match(stripped)
    tagged_category: ToolErrorCategory | None = None
    if tag_match:
        candidate = tag_match.group(1).lower()
        if candidate in VALID_ERROR_CATEGORIES:
            tagged_category = candidate  # type: ignore[assignment]

    category: ToolErrorCategory = (
        tagged_category
        or _classify_message_text(stripped, tool_name=tool_name)
        or "internal_error"
    )
    return _make_error(
        category,
        stripped,
        tool_name=tool_name,
        uncertain_mutation=(
            category in {"internal_error", "timeout"}
            and tool_name in UNCERTAIN_MUTATION_TOOLS
        ),
        redact_fn=redact_fn,
    )


def sanitize_tool_exception(
    exc: BaseException,
    *,
    tool_name: str = "",
    redact_fn: Callable[[str], str] | None = None,
    max_chars: int = MAX_ERROR_MESSAGE_CHARS,
) -> ClassifiedToolError:
    """Convert an exception into a classified, secret-free, bounded ClassifiedToolError.

    Unknown exceptions never expose raw str(exc) or repr(exc) contents.
    """
    safe_tool = redact_and_bound_error_text(tool_name, redact_fn=redact_fn, max_chars=MAX_TOOL_NAME_CHARS)

    # LangGraph ToolInvocationError (subclass of ToolException) carries Pydantic field errors
    if type(exc).__name__ == "ToolInvocationError":
        filtered = getattr(exc, "filtered_errors", None)
        tname = getattr(exc, "tool_name", None) or safe_tool or "tool"
        if isinstance(filtered, list) and filtered:
            parts: list[str] = []
            for err in filtered[:6]:
                if isinstance(err, Mapping):
                    loc = ".".join(str(x) for x in err.get("loc", ())) or "args"
                    msg = str(err.get("msg", "Invalid value"))
                    parts.append(f"{loc}: {msg}")
            detail = "; ".join(parts) if parts else "Invalid tool arguments."
        else:
            detail = str(getattr(exc, "message", "") or exc)
        return _make_error(
            "invalid_arguments",
            f"Error [invalid_arguments]: Invalid arguments for '{tname}': {detail}",
            tool_name=str(tname),
            redact_fn=redact_fn,
            max_chars=max_chars,
        )

    if isinstance(exc, PathSecurityError):
        return _make_error(
            "path_security",
            str(exc),
            tool_name=safe_tool,
            redact_fn=redact_fn,
            max_chars=max_chars,
        )

    if isinstance(exc, StaleFileError):
        return _make_error(
            "stale_file",
            str(exc),
            tool_name=safe_tool,
            redact_fn=redact_fn,
            max_chars=max_chars,
        )

    if isinstance(exc, PlanValidationError):
        return _make_error(
            "invalid_arguments",
            str(exc),
            tool_name=safe_tool,
            redact_fn=redact_fn,
            max_chars=max_chars,
        )

    if isinstance(exc, ToolException):
        raw_msg = str(exc)
        category = _classify_message_text(raw_msg, tool_name=safe_tool) or "internal_error"
        if category == "internal_error":
            return _make_error(
                "internal_error",
                f"Error [internal_error]: Tool '{safe_tool or 'tool'}' failed ({redact_and_bound_error_text(raw_msg, redact_fn=redact_fn, max_chars=240)}).",
                tool_name=safe_tool,
                uncertain_mutation=safe_tool in UNCERTAIN_MUTATION_TOOLS,
                redact_fn=redact_fn,
                max_chars=max_chars,
            )
        return _make_error(
            category,
            raw_msg,
            tool_name=safe_tool,
            redact_fn=redact_fn,
            max_chars=max_chars,
        )

    if isinstance(exc, FileNotFoundError):
        return _make_error(
            "not_found",
            f"Error [not_found]: {exc}",
            tool_name=safe_tool,
            redact_fn=redact_fn,
            max_chars=max_chars,
        )

    if isinstance(exc, (IsADirectoryError, NotADirectoryError)):
        return _make_error(
            "invalid_arguments",
            f"Error [invalid_arguments]: {exc}",
            tool_name=safe_tool,
            redact_fn=redact_fn,
            max_chars=max_chars,
        )

    if isinstance(exc, TimeoutError):
        return _make_error(
            "timeout",
            f"Error [timeout]: Operation timed out ({type(exc).__name__}).",
            tool_name=safe_tool,
            uncertain_mutation=safe_tool in UNCERTAIN_MUTATION_TOOLS,
            redact_fn=redact_fn,
            max_chars=max_chars,
        )

    if isinstance(exc, ConnectionError):
        return _make_error(
            "network_or_api",
            f"Error [network_or_api]: Network connection failure ({type(exc).__name__}).",
            tool_name=safe_tool,
            redact_fn=redact_fn,
            max_chars=max_chars,
        )

    if isinstance(exc, ValueError):
        raw_val = str(exc)
        category = _classify_message_text(raw_val, tool_name=safe_tool) or "invalid_arguments"
        return _make_error(
            category,
            raw_val if raw_val.startswith("Error:") else f"Error [{category}]: {raw_val}",
            tool_name=safe_tool,
            redact_fn=redact_fn,
            max_chars=max_chars,
        )

    if isinstance(exc, OSError):
        exc_type_lower = type(exc).__name__.lower()
        if any(tok in exc_type_lower for tok in ("http", "request", "urlerror", "ssl")):
            raw_os = str(exc)
            os_cat: ToolErrorCategory = (
                "rate_limit"
                if any(tok in raw_os.lower() for tok in ("429", "rate limit", "quota"))
                else "network_or_api"
            )
            return _make_error(
                os_cat,
                f"Error [{os_cat}]: Network or API error ({type(exc).__name__}): {redact_and_bound_error_text(raw_os, redact_fn=redact_fn, max_chars=240)}",
                tool_name=safe_tool,
                redact_fn=redact_fn,
                max_chars=max_chars,
            )
        return _make_error(
            "internal_error",
            f"Error [internal_error]: Filesystem or OS error ({type(exc).__name__}).",
            tool_name=safe_tool,
            uncertain_mutation=safe_tool in UNCERTAIN_MUTATION_TOOLS,
            redact_fn=redact_fn,
            max_chars=max_chars,
        )

    # Unknown / unexpected internal exception: NEVER expose raw str(exc) or repr(exc).
    label = f"'{safe_tool}'" if safe_tool else "execution"
    return _make_error(
        "internal_error",
        f"Error [internal_error]: Tool {label} failed due to an unexpected internal error ({type(exc).__name__}).",
        tool_name=safe_tool,
        uncertain_mutation=safe_tool in UNCERTAIN_MUTATION_TOOLS,
        redact_fn=redact_fn,
        max_chars=max_chars,
    )


def build_tool_error_handler(
    *,
    redact_fn: Callable[[str], str] | None = None,
    max_chars: int = MAX_ERROR_MESSAGE_CHARS,
) -> Callable[[Exception], str]:
    """Create a secret-safe ToolNode handle_tool_errors callable."""

    def _handle_tool_error(exc: Exception) -> str:
        tname = str(getattr(exc, "tool_name", "") or "")
        return sanitize_tool_exception(
            exc,
            tool_name=tname,
            redact_fn=redact_fn,
            max_chars=max_chars,
        ).message

    return _handle_tool_error


def _validate_arg_value(
    value: Any,
    *,
    depth: int,
    budget: list[int],
) -> str | None:
    """Verify argument values have bounded depth, item count, and total size."""
    if depth > MAX_TOOL_ARG_DEPTH:
        return f"arguments exceed maximum nesting depth ({MAX_TOOL_ARG_DEPTH})."

    if value is None or isinstance(value, (bool, int, float)):
        budget[0] -= len(repr(value))
    elif isinstance(value, str):
        budget[0] -= len(value)
    elif isinstance(value, Mapping):
        if len(value) > MAX_TOOL_ARG_KEYS:
            return f"nested mapping exceeds maximum key count ({MAX_TOOL_ARG_KEYS})."
        for k, v in value.items():
            if not isinstance(k, str) or not k or len(k) > MAX_TOOL_ARG_KEY_CHARS:
                return "nested mapping keys must be non-empty bounded strings."
            budget[0] -= len(k)
            if budget[0] < 0:
                return f"arguments exceed maximum total size ({MAX_TOOL_ARG_TOTAL_CHARS} chars)."
            err = _validate_arg_value(v, depth=depth + 1, budget=budget)
            if err:
                return err
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        if len(value) > MAX_TOOL_ARG_ITEMS:
            return f"sequence argument exceeds maximum item count ({MAX_TOOL_ARG_ITEMS})."
        for item in value:
            err = _validate_arg_value(item, depth=depth + 1, budget=budget)
            if err:
                return err
    else:
        return f"unsupported argument value type ({type(value).__name__})."

    if budget[0] < 0:
        return f"arguments exceed maximum total size ({MAX_TOOL_ARG_TOTAL_CHARS} chars)."
    return None


def validate_tool_call(
    call: Any,
    *,
    known_tools: AbstractSet[str] | None = None,
    seen_ids: set[str] | None = None,
    redact_fn: Callable[[str], str] | None = None,
) -> ToolCallValidationResult:
    """Defensively validate a single model-generated tool call mapping."""
    if not isinstance(call, Mapping):
        err = _make_error(
            "invalid_arguments",
            "Error [invalid_arguments]: Tool call entry must be a mapping.",
            redact_fn=redact_fn,
        )
        return ToolCallValidationResult(
            is_valid=False,
            call_id=None,
            has_usable_id=False,
            tool_name="",
            args={},
            error=err,
        )

    raw_id = call.get("id")
    if (
        not isinstance(raw_id, str)
        or not raw_id.strip()
        or len(raw_id.strip()) > MAX_TOOL_CALL_ID_CHARS
        or "\x00" in raw_id
    ):
        err = _make_error(
            "invalid_arguments",
            "Error [invalid_arguments]: Tool call has a missing or invalid call ID.",
            redact_fn=redact_fn,
        )
        return ToolCallValidationResult(
            is_valid=False,
            call_id=None,
            has_usable_id=False,
            tool_name="",
            args={},
            error=err,
        )

    cid = raw_id.strip()
    if seen_ids is not None:
        if cid in seen_ids:
            err = _make_error(
                "invalid_arguments",
                f"Error [invalid_arguments]: Duplicate tool call ID '{cid}'.",
                redact_fn=redact_fn,
            )
            return ToolCallValidationResult(
                is_valid=False,
                call_id=None,
                has_usable_id=False,
                tool_name="",
                args={},
                error=err,
            )
        seen_ids.add(cid)

    raw_name = call.get("name")
    if (
        not isinstance(raw_name, str)
        or not raw_name.strip()
        or len(raw_name.strip()) > MAX_TOOL_NAME_CHARS
        or "\x00" in raw_name
    ):
        err = _make_error(
            "invalid_arguments",
            "Error [invalid_arguments]: Tool name must be a non-empty string.",
            redact_fn=redact_fn,
        )
        return ToolCallValidationResult(
            is_valid=False,
            call_id=cid,
            has_usable_id=True,
            tool_name="",
            args={},
            error=err,
        )

    tool_name = raw_name.strip()
    if known_tools is not None and tool_name not in known_tools:
        err = _make_error(
            "invalid_arguments",
            f"Error [invalid_arguments]: Unknown tool '{tool_name}'. Available tools: {', '.join(sorted(known_tools))}.",
            tool_name=tool_name,
            redact_fn=redact_fn,
        )
        return ToolCallValidationResult(
            is_valid=False,
            call_id=cid,
            has_usable_id=True,
            tool_name=tool_name,
            args={},
            error=err,
        )

    raw_args = call.get("args")
    if not isinstance(raw_args, Mapping):
        err = _make_error(
            "invalid_arguments",
            f"Error [invalid_arguments]: Arguments for '{tool_name}' must be a JSON object/mapping.",
            tool_name=tool_name,
            redact_fn=redact_fn,
        )
        return ToolCallValidationResult(
            is_valid=False,
            call_id=cid,
            has_usable_id=True,
            tool_name=tool_name,
            args={},
            error=err,
        )

    if len(raw_args) > MAX_TOOL_ARG_KEYS:
        err = _make_error(
            "invalid_arguments",
            f"Error [invalid_arguments]: Too many arguments for '{tool_name}' (max {MAX_TOOL_ARG_KEYS}).",
            tool_name=tool_name,
            redact_fn=redact_fn,
        )
        return ToolCallValidationResult(
            is_valid=False,
            call_id=cid,
            has_usable_id=True,
            tool_name=tool_name,
            args={},
            error=err,
        )

    budget = [MAX_TOOL_ARG_TOTAL_CHARS]
    clean_args: dict[str, Any] = {}
    for k, v in raw_args.items():
        if not isinstance(k, str) or not k or len(k) > MAX_TOOL_ARG_KEY_CHARS:
            err = _make_error(
                "invalid_arguments",
                f"Error [invalid_arguments]: Argument names for '{tool_name}' must be non-empty bounded strings.",
                tool_name=tool_name,
                redact_fn=redact_fn,
            )
            return ToolCallValidationResult(
                is_valid=False,
                call_id=cid,
                has_usable_id=True,
                tool_name=tool_name,
                args={},
                error=err,
            )
        budget[0] -= len(k)
        val_err = _validate_arg_value(v, depth=1, budget=budget)
        if val_err is not None:
            err = _make_error(
                "invalid_arguments",
                f"Error [invalid_arguments]: Invalid arguments for '{tool_name}': {val_err}",
                tool_name=tool_name,
                redact_fn=redact_fn,
            )
            return ToolCallValidationResult(
                is_valid=False,
                call_id=cid,
                has_usable_id=True,
                tool_name=tool_name,
                args={},
                error=err,
            )
        clean_args[k] = v

    return ToolCallValidationResult(
        is_valid=True,
        call_id=cid,
        has_usable_id=True,
        tool_name=tool_name,
        args=clean_args,
        error=None,
    )
