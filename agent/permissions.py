from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any, Literal

Decision = Literal["yes", "always", "no"]

NEEDS_PERMISSION: frozenset[str] = frozenset(
    {
        "write_file",
        "edit_file",
        "terminal",
        "run_pytest",
        "tavily_search",
    }
)

VALID_DECISIONS: frozenset[str] = frozenset({"yes", "always", "no"})


DEFAULT_WORKSPACE_SCOPE = "__default__"


def get_thread_id(config: Mapping[str, Any] | None) -> str | None:
    """Extract a non-empty conversation thread_id, or None when missing."""
    if not config:
        return None
    configurable = config.get("configurable")
    if isinstance(configurable, Mapping):
        tid = configurable.get("thread_id")
        if tid is not None and str(tid).strip():
            return str(tid).strip()
    return None


def get_workspace_id(config: Mapping[str, Any] | None) -> str | None:
    """Extract a non-empty workspace_id from config['configurable'], or None when absent."""
    if not config:
        return None
    configurable = config.get("configurable")
    if isinstance(configurable, Mapping):
        wid = configurable.get("workspace_id")
        if wid is not None and str(wid).strip():
            return str(wid).strip()
    return None


def _normalize_rel_path(raw_path: Any) -> str:
    """Normalize a workspace-relative path argument deterministically."""
    cleaned = str(raw_path or "").strip().replace("\\", "/")
    if not cleaned or cleaned == ".":
        return "."
    parts = [p for p in PurePosixPath(cleaned).parts if p not in ("", ".")]
    return "/".join(parts) or "."


def _normalize_terminal_commands(commands: Any) -> str:
    """Normalize str or list[str] terminal commands into a canonical string."""
    if isinstance(commands, list):
        items = [str(c).strip() for c in commands if str(c).strip()]
        return " && ".join(items)
    return str(commands or "").strip()


def _normalize_pytest_target(raw_target: Any) -> str:
    """Normalize a workspace pytest path or `file.py::node_id` for permission matching."""
    cleaned = str(raw_target or "").strip().replace("\\", "/")
    if "::" in cleaned:
        file_part, node_part = cleaned.split("::", 1)
        return f"{_normalize_rel_path(file_part)}::{node_part.strip()}"
    return _normalize_rel_path(cleaned)


def _canonical_json_hash(payload: Mapping[str, Any]) -> str:
    """Return a deterministic SHA-256 digest of a canonicalized JSON payload."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=repr,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def permission_key(call: Mapping[str, Any]) -> tuple[str, str]:
    """Build a deterministic SHA-256 hashed permission key for exact action matching.

    Avoids storing large or sensitive argument text directly in permission state
    while ensuring materially different tool arguments produce distinct keys.
    """
    name = str(call.get("name", ""))
    raw_args = call.get("args")
    args: Mapping[str, Any] = raw_args if isinstance(raw_args, Mapping) else {}

    if name == "terminal":
        raw_timeout = args.get("timeout_seconds")
        timeout_val = int(raw_timeout) if isinstance(raw_timeout, (int, float)) else raw_timeout
        canonical: dict[str, Any] = {
            "commands": _normalize_terminal_commands(args.get("commands", "")),
            "working_dir": _normalize_rel_path(args.get("working_dir") or "."),
            "timeout_seconds": timeout_val,
        }
        return ("terminal", _canonical_json_hash(canonical))

    if name == "write_file":
        canonical = {
            "file_path": _normalize_rel_path(args.get("file_path", "")),
            "text": str(args.get("text", "")),
            "append": bool(args.get("append", False)),
        }
        return ("write_file", _canonical_json_hash(canonical))

    if name == "edit_file":
        canonical = {
            "file_path": _normalize_rel_path(args.get("file_path", "")),
            "old_text": str(args.get("old_text", "")),
            "new_text": str(args.get("new_text", "")),
            "replace_all": bool(args.get("replace_all", False)),
        }
        return ("edit_file", _canonical_json_hash(canonical))

    if name == "run_pytest":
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
        canonical = {
            "paths": norm_paths,
            "keyword": raw_kw.strip() if isinstance(raw_kw, str) else raw_kw,
            "maxfail": maxfail_val,
            "timeout_seconds": timeout_val,
        }
        return ("run_pytest", _canonical_json_hash(canonical))

    if name == "tavily_search":
        canonical = {
            str(k): (v.strip() if k == "query" and isinstance(v, str) else v)
            for k, v in args.items()
        }
        return ("tavily_search", _canonical_json_hash(canonical))

    canonical = {str(k): v for k, v in args.items()}
    return (name, _canonical_json_hash(canonical))


def always_scope_description(call: Mapping[str, Any]) -> str:
    """Describe what 'always' approves for a given sensitive tool call."""
    name = str(call.get("name", ""))
    raw_args = call.get("args")
    args: Mapping[str, Any] = raw_args if isinstance(raw_args, Mapping) else {}

    if name == "terminal":
        cwd = _normalize_rel_path(args.get("working_dir") or ".")
        return f"this exact terminal command and options in '{cwd}' for this thread"
    if name == "run_pytest":
        return "this exact run_pytest invocation in this thread (executes repository code as the current Windows user)"
    if name == "write_file":
        file_path = _normalize_rel_path(args.get("file_path", ""))
        mode = "append" if bool(args.get("append", False)) else "write"
        return f"this exact write_file ({mode}) content on '{file_path}' for this thread"
    if name == "edit_file":
        file_path = _normalize_rel_path(args.get("file_path", ""))
        return f"this exact edit_file replacement on '{file_path}' for this thread"
    if name == "tavily_search":
        return "this exact tavily_search query and parameters for this thread"
    return f"this exact {name} action for this thread"


class ThreadPermissionStore:
    """Thread-safe, workspace- and thread-isolated in-memory permission store.

    Note: Approvals are held in process memory only and do not survive
    process restarts. Missing/blank thread IDs never store or match approvals.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_workspace: str = DEFAULT_WORKSPACE_SCOPE
        self._by_thread: dict[tuple[str, str], set[tuple[str, str]]] = {}

    @staticmethod
    def _valid_thread(thread_id: str | None) -> str | None:
        if thread_id is None:
            return None
        cleaned = str(thread_id).strip()
        return cleaned if cleaned else None

    @staticmethod
    def _valid_workspace(workspace_id: str | None) -> str | None:
        if workspace_id is None:
            return None
        cleaned = str(workspace_id).strip()
        return cleaned if cleaned else None

    def _scope_workspace(self, workspace_id: str | None) -> str:
        explicit = self._valid_workspace(workspace_id)
        return explicit if explicit is not None else self._active_workspace

    def set_active_workspace(self, workspace_id: str | None) -> None:
        with self._lock:
            self._active_workspace = self._valid_workspace(workspace_id) or DEFAULT_WORKSPACE_SCOPE

    def is_allowed(
        self,
        thread_id: str | None,
        key: tuple[str, str],
        *,
        workspace_id: str | None = None,
    ) -> bool:
        tid = self._valid_thread(thread_id)
        if tid is None:
            return False
        with self._lock:
            ws = self._scope_workspace(workspace_id)
            return key in self._by_thread.get((ws, tid), ())

    def allow(
        self,
        thread_id: str | None,
        key: tuple[str, str],
        *,
        workspace_id: str | None = None,
    ) -> None:
        tid = self._valid_thread(thread_id)
        if tid is None:
            return
        with self._lock:
            ws = self._scope_workspace(workspace_id)
            self._by_thread.setdefault((ws, tid), set()).add(key)

    def allowed_for(
        self,
        thread_id: str | None,
        *,
        workspace_id: str | None = None,
    ) -> set[tuple[str, str]]:
        tid = self._valid_thread(thread_id)
        if tid is None:
            return set()
        with self._lock:
            ws = self._scope_workspace(workspace_id)
            return set(self._by_thread.get((ws, tid), ()))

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
            self._by_thread.pop((ws, tid), None)

    def clear_workspace(self, workspace_id: str | None) -> None:
        ws = self._valid_workspace(workspace_id)
        if ws is None:
            return
        with self._lock:
            for k in [k for k in self._by_thread if k[0] == ws]:
                self._by_thread.pop(k, None)

    def clear(self) -> None:
        with self._lock:
            self._by_thread.clear()


def needs_asking(
    call: Mapping[str, Any],
    *,
    thread_id: str | None = None,
    store: ThreadPermissionStore | None = None,
    workspace_id: str | None = None,
) -> bool:
    """Return True if the tool call requires user confirmation for thread_id."""
    name = str(call.get("name", ""))
    if name not in NEEDS_PERMISSION:
        return False
    if store is None or thread_id is None or not str(thread_id).strip():
        return True
    return not store.is_allowed(thread_id, permission_key(call), workspace_id=workspace_id)


def _normalize_decision(value: Any) -> Decision:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "yes":
            return "yes"
        if lowered == "always":
            return "always"
    return "no"


def parse_resume_decisions(
    resume_value: Any,
    pending_calls: Sequence[Mapping[str, Any]],
) -> dict[str, Decision]:
    """Map each pending tool call ID to an independent yes/always/no decision.

    Missing or malformed decisions always fail safely to 'no'.
    """
    decisions: dict[str, Decision] = {}

    if isinstance(resume_value, str):
        # A single string can only authorize when exactly one call is pending.
        single = _normalize_decision(resume_value) if len(pending_calls) == 1 else "no"
        for call in pending_calls:
            decisions[str(call["id"])] = single
        return decisions

    if isinstance(resume_value, Sequence) and not isinstance(resume_value, (bytes, bytearray)):
        for idx, call in enumerate(pending_calls):
            raw = resume_value[idx] if idx < len(resume_value) else "no"
            decisions[str(call["id"])] = _normalize_decision(raw)
        return decisions

    if isinstance(resume_value, Mapping):
        for idx, call in enumerate(pending_calls):
            cid = str(call["id"])
            if cid in resume_value:
                raw = resume_value[cid]
            elif idx in resume_value:
                raw = resume_value[idx]
            elif str(idx) in resume_value:
                raw = resume_value[str(idx)]
            else:
                raw = "no"
            decisions[cid] = _normalize_decision(raw)
        return decisions

    for call in pending_calls:
        decisions[str(call["id"])] = "no"
    return decisions
