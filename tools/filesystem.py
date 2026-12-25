from __future__ import annotations

import contextvars
import fnmatch
import hashlib
import ntpath
import os
import re
import stat
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from langchain.tools import tool

DEFAULT_MAX_FILE_BYTES = 512 * 1024
DEFAULT_MAX_GLOB_RESULTS = 200
MAX_GLOB_RESULTS = 1000
DEFAULT_MAX_GREP_RESULTS = 200
DEFAULT_MAX_READ_LINES = 400
DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        ".venv-1",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".ipynb_checkpoints",
        ".vscode",
    }
)


class PathSecurityError(ValueError):
    """Raised when a path escapes the workspace or violates path security rules."""


class StaleFileError(ValueError):
    """Raised when a file changes on disk or becomes unsafe after its snapshot."""


SnapshotStatus = Literal[
    "missing",
    "existing",
    "directory",
    "binary",
    "oversized",
    "blocked",
    "unreadable",
]

_VALID_SNAPSHOT_STATUSES: frozenset[str] = frozenset(
    {"missing", "existing", "directory", "binary", "oversized", "blocked", "unreadable"}
)


@dataclass(frozen=True)
class FileSnapshot:
    """Trusted pre-approval or pre-execution file-state fingerprint."""

    rel_path: str
    status: SnapshotStatus
    sha256: str = ""
    size: int = 0
    st_dev: int | None = None
    st_ino: int | None = None
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "status": self.status,
            "sha256": self.sha256,
            "size": self.size,
            "st_dev": self.st_dev,
            "st_ino": self.st_ino,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Any) -> FileSnapshot:
        if not isinstance(data, Mapping):
            raise StaleFileError("Error: invalid expected file snapshot metadata.")
        status = str(data.get("status", ""))
        if status not in _VALID_SNAPSHOT_STATUSES:
            raise StaleFileError(f"Error: invalid snapshot status '{status}'.")
        st_dev = data.get("st_dev")
        st_ino = data.get("st_ino")
        return cls(
            rel_path=str(data.get("rel_path", "")),
            status=status,  # type: ignore[arg-type]
            sha256=str(data.get("sha256", "")),
            size=int(data.get("size", 0)),
            st_dev=int(st_dev) if st_dev is not None else None,
            st_ino=int(st_ino) if st_ino is not None else None,
            error=str(data.get("error", "")),
        )


_BOUND_EXPECTED_SNAPSHOT: contextvars.ContextVar[FileSnapshot | None] = contextvars.ContextVar(
    "bound_expected_file_snapshot",
    default=None,
)


@contextmanager
def bind_expected_file_snapshot(
    snapshot: FileSnapshot | Mapping[str, Any] | None,
) -> Iterator[None]:
    """Internally bind an expected FileSnapshot to the current filesystem tool call."""
    parsed = (
        snapshot
        if (snapshot is None or isinstance(snapshot, FileSnapshot))
        else FileSnapshot.from_dict(snapshot)
    )
    token = _BOUND_EXPECTED_SNAPSHOT.set(parsed)
    try:
        yield
    finally:
        _BOUND_EXPECTED_SNAPSHOT.reset(token)


def is_protected_dotenv_name(name: str) -> bool:
    """Return True if a path component is a protected .env or .env.* file."""
    cleaned = name.strip().rstrip(". ").casefold()
    return cleaned == ".env" or cleaned.startswith(".env.")


def is_protected_dotenv_path(candidate: Path, resolved_workdir: Path, raw_path: str = "") -> bool:
    """Return True if any workspace-relative component (or raw component) is a .env* name."""
    try:
        rel_parts = candidate.relative_to(resolved_workdir).parts
        if any(is_protected_dotenv_name(part) for part in rel_parts):
            return True
    except ValueError:
        pass
    if raw_path:
        raw_parts = [p for p in raw_path.strip().replace("\\", "/").split("/") if p]
        if any(is_protected_dotenv_name(part) for part in raw_parts):
            return True
    return False


def _is_reparse_link(path: Path) -> bool:
    """Return True if path is a symlink or a Windows NTFS junction."""
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction()) if callable(is_junction) else False


def _normalize_windows_extended_path(raw: str) -> str:
    """Normalize supported Windows extended-length filesystem paths for containment checks."""
    if raw.startswith("\\\\?\\"):
        if len(raw) >= 7 and raw[4].isalpha() and raw[5] == ":" and raw[6] in ("\\", "/"):
            return raw[4:]
        if raw[:8].casefold() == "\\\\?\\unc\\":
            rest = raw[8:]
            parts = rest.split("\\")
            if len(parts) >= 2 and parts[0] and parts[1]:
                return f"\\\\{rest}"
    return raw


def _ensure_link_stays_inside_workdir(link_path: Path, resolved_workdir: Path, raw_path: str) -> None:
    """Verify a symlink/junction target does not point outside resolved_workdir."""
    target = link_path.resolve(strict=False)
    if not target.is_relative_to(resolved_workdir):
        raise PathSecurityError(
            f"Error: {raw_path} resolves through a symlink or junction outside the workspace."
        )
    if link_path.is_symlink():
        raw_link = os.readlink(link_path)
        if os.name == "nt":
            raw_link = _normalize_windows_extended_path(raw_link)
        raw_target = Path(raw_link)
        joined = raw_target if raw_target.is_absolute() else (link_path.parent / raw_target)
        if not joined.resolve(strict=False).is_relative_to(resolved_workdir):
            raise PathSecurityError(
                f"Error: {raw_path} contains a symlink pointing outside the workspace."
            )


def _walk_and_validate_ancestors(candidate: Path, resolved_workdir: Path, raw_path: str) -> None:
    """Check every path segment under WORKDIR for symlinks/junctions escaping WORKDIR."""
    rel = candidate.relative_to(resolved_workdir)
    current = resolved_workdir
    for part in rel.parts:
        current = current / part
        if _is_reparse_link(current):
            _ensure_link_stays_inside_workdir(current, resolved_workdir, raw_path)


def resolve_workspace_path(
    workdir: Path,
    raw_path: str,
    *,
    allow_root: bool = False,
) -> Path:
    """Resolve and validate a path strictly within workdir.

    Rejects `..` traversal, Windows drive/UNC escapes, absolute paths outside
    workdir, symlinks/junctions pointing outside workdir, and protected `.env`
    / `.env.*` paths.
    """
    if not isinstance(raw_path, str):
        raise PathSecurityError("Error: path must be a string.")
    if "\x00" in raw_path:
        raise PathSecurityError("Error: path contains invalid NUL byte.")

    resolved_workdir = workdir.resolve()
    cleaned = raw_path.strip()

    if allow_root and cleaned in {"", ".", "/", "\\"}:
        return resolved_workdir
    if not cleaned:
        raise PathSecurityError("Error: file_path must not be empty.")

    if cleaned.startswith(("\\\\", "//")):
        raise PathSecurityError(f"Error: UNC path {raw_path} is outside the workspace.")

    slash_norm = cleaned.replace("\\", "/")
    raw_parts = [p for p in slash_norm.split("/") if p]
    if ".." in raw_parts:
        raise PathSecurityError(f"Error: path traversal ('..') is not allowed: {raw_path}")

    drive, _ = ntpath.splitdrive(cleaned)
    is_rooted = bool(drive) or cleaned.startswith(("/", "\\")) or Path(cleaned).is_absolute()

    if is_rooted:
        candidate_abs = Path(cleaned)
        if not candidate_abs.is_absolute():
            # e.g. "/etc/passwd" on Windows has no drive letter; anchor to workdir's drive.
            candidate_abs = Path(resolved_workdir.anchor) / cleaned.lstrip("/\\")
        resolved_abs = candidate_abs.resolve(strict=False)
        if not resolved_abs.is_relative_to(resolved_workdir):
            raise PathSecurityError(
                f"Error: {raw_path} is outside the workspace. Use a workspace-relative path."
            )
        rel_candidate = resolved_workdir / resolved_abs.relative_to(resolved_workdir)
    else:
        rel_candidate = resolved_workdir / slash_norm

    if not rel_candidate.resolve(strict=False).is_relative_to(resolved_workdir):
        raise PathSecurityError(f"Error: {raw_path} is outside the workspace.")

    if is_protected_dotenv_path(rel_candidate, resolved_workdir, raw_path):
        raise PathSecurityError(
            f"Error: access to .env files ({raw_path}) is restricted for security reasons."
        )

    _walk_and_validate_ancestors(rel_candidate, resolved_workdir, raw_path)

    final_resolved = rel_candidate.resolve(strict=False)
    if not final_resolved.is_relative_to(resolved_workdir):
        raise PathSecurityError(f"Error: {raw_path} is outside the workspace.")
    if is_protected_dotenv_path(final_resolved, resolved_workdir):
        raise PathSecurityError(
            f"Error: access to .env files ({raw_path}) is restricted for security reasons."
        )
    return final_resolved


def _to_rel_posix(path: Path, resolved_workdir: Path) -> str:
    """Return a workspace-relative POSIX path string."""
    rel = path.relative_to(resolved_workdir).as_posix()
    return rel or "."


def _read_fd_bytes(fd: int, display_path: str, max_file_bytes: int) -> tuple[os.stat_result, bytes]:
    """Validate stat metadata and read bounded raw bytes from an already opened descriptor."""
    st = os.fstat(fd)
    if stat.S_ISDIR(st.st_mode):
        raise IsADirectoryError(f"Error: {display_path} is a directory, not a file.")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Error: {display_path} is not a regular file.")
    if st.st_size > max_file_bytes:
        raise ValueError(
            f"Error: {display_path} is too large ({st.st_size} bytes; max {max_file_bytes} bytes)."
        )
    chunks: list[bytes] = []
    total = 0
    while True:
        block = os.read(fd, 65536)
        if not block:
            break
        total += len(block)
        if total > max_file_bytes:
            raise ValueError(
                f"Error: {display_path} exceeds the maximum allowed size ({max_file_bytes} bytes)."
            )
        chunks.append(block)
    return st, b"".join(chunks)


def _read_text_safely(
    resolved: Path,
    display_path: str,
    resolved_workdir: Path,
    max_file_bytes: int,
) -> str:
    """Validate target type/size/encoding and read UTF-8 text from an open descriptor."""
    final_target = resolved.resolve(strict=False)
    if is_protected_dotenv_path(resolved, resolved_workdir, display_path) or (
        final_target.is_relative_to(resolved_workdir)
        and is_protected_dotenv_path(final_target, resolved_workdir)
    ):
        raise PathSecurityError(
            f"Error: access to .env files ({display_path}) is restricted for security reasons."
        )
    if not resolved.exists():
        raise FileNotFoundError(f"Error: {display_path} does not exist.")
    if resolved.is_dir():
        raise IsADirectoryError(f"Error: {display_path} is a directory, not a file.")
    if _is_reparse_link(resolved):
        _ensure_link_stays_inside_workdir(resolved, resolved_workdir, display_path)

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    fd = os.open(resolved, flags)
    try:
        _st, raw = _read_fd_bytes(fd, display_path, max_file_bytes)
    finally:
        os.close(fd)

    if b"\x00" in raw:
        raise ValueError(f"Error: {display_path} appears to be a binary file.")
    try:
        return raw.decode("utf-8").replace("\r\n", "\n")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Error: {display_path} is not valid UTF-8 text (binary or unsupported encoding)."
        ) from exc


def capture_file_snapshot_and_text(
    workdir: Path,
    raw_path: str,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    read_text: bool = True,
    normalize_newlines: bool = True,
) -> tuple[FileSnapshot, str | None]:
    """Safely capture a file snapshot (and optional UTF-8 text) from one opened descriptor."""
    resolved_workdir = workdir.resolve()
    try:
        resolved = resolve_workspace_path(resolved_workdir, raw_path)
    except PathSecurityError as exc:
        return FileSnapshot(rel_path="", status="blocked", error=str(exc)), None

    rel_display = _to_rel_posix(resolved, resolved_workdir)
    try:
        _walk_and_validate_ancestors(resolved, resolved_workdir, raw_path)
        if _is_reparse_link(resolved):
            _ensure_link_stays_inside_workdir(resolved, resolved_workdir, raw_path)
    except PathSecurityError as exc:
        return FileSnapshot(rel_path=rel_display, status="blocked", error=str(exc)), None

    try:
        lstat_res = os.lstat(resolved)
    except FileNotFoundError:
        return FileSnapshot(rel_path=rel_display, status="missing"), None
    except OSError as exc:
        return FileSnapshot(
            rel_path=rel_display,
            status="unreadable",
            error=f"Error: cannot access {raw_path}: {exc}",
        ), None

    if stat.S_ISDIR(lstat_res.st_mode) or resolved.is_dir():
        return FileSnapshot(
            rel_path=rel_display,
            status="directory",
            error=f"Error: {raw_path} is a directory, not a file.",
        ), None

    if _is_reparse_link(resolved) and not resolved.exists():
        return FileSnapshot(
            rel_path=rel_display,
            status="unreadable",
            error=f"Error: {raw_path} is a broken symlink.",
        ), None

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(resolved, flags)
    except OSError as exc:
        return FileSnapshot(
            rel_path=rel_display,
            status="unreadable",
            error=f"Error: cannot open {raw_path}: {exc}",
        ), None

    try:
        st = os.fstat(fd)
        st_dev = int(st.st_dev) if hasattr(st, "st_dev") else None
        st_ino = int(st.st_ino) if hasattr(st, "st_ino") else None
        if stat.S_ISDIR(st.st_mode):
            return FileSnapshot(
                rel_path=rel_display,
                status="directory",
                error=f"Error: {raw_path} is a directory, not a file.",
            ), None
        if not stat.S_ISREG(st.st_mode):
            return FileSnapshot(
                rel_path=rel_display,
                status="unreadable",
                error=f"Error: {raw_path} is not a regular file.",
            ), None
        if st.st_size > max_file_bytes:
            return FileSnapshot(
                rel_path=rel_display,
                status="oversized",
                size=int(st.st_size),
                st_dev=st_dev,
                st_ino=st_ino,
                error=f"Error: {raw_path} is too large ({st.st_size} bytes; max {max_file_bytes} bytes).",
            ), None

        chunks: list[bytes] = []
        total = 0
        while True:
            block = os.read(fd, 65536)
            if not block:
                break
            total += len(block)
            if total > max_file_bytes:
                return FileSnapshot(
                    rel_path=rel_display,
                    status="oversized",
                    size=int(st.st_size),
                    st_dev=st_dev,
                    st_ino=st_ino,
                    error=f"Error: {raw_path} exceeds the maximum allowed size ({max_file_bytes} bytes).",
                ), None
            chunks.append(block)
        raw = b"".join(chunks)
    finally:
        os.close(fd)

    digest = hashlib.sha256(raw).hexdigest()
    size = len(raw)
    if b"\x00" in raw:
        return FileSnapshot(
            rel_path=rel_display,
            status="binary",
            sha256=digest,
            size=size,
            st_dev=st_dev,
            st_ino=st_ino,
            error=f"Error: {raw_path} appears to be a binary file.",
        ), None
    try:
        raw_text = raw.decode("utf-8")
        decoded_text = raw_text.replace("\r\n", "\n") if normalize_newlines else raw_text
        decoded = decoded_text if read_text else None
    except UnicodeDecodeError:
        return FileSnapshot(
            rel_path=rel_display,
            status="binary",
            sha256=digest,
            size=size,
            st_dev=st_dev,
            st_ino=st_ino,
            error=f"Error: {raw_path} is not valid UTF-8 text (binary or unsupported encoding).",
        ), None

    return FileSnapshot(
        rel_path=rel_display,
        status="existing",
        sha256=digest,
        size=size,
        st_dev=st_dev,
        st_ino=st_ino,
    ), decoded


def _assert_snapshot_matches(
    workdir: Path,
    raw_path: str,
    expected: FileSnapshot,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    read_text: bool = False,
) -> str | None:
    """Verify current filesystem target matches expected FileSnapshot, else raise StaleFileError."""
    if expected.status in {"blocked", "unreadable", "directory"}:
        raise StaleFileError(
            expected.error or f"Error: cannot mutate {raw_path}; pre-execution file state is unsafe ({expected.status})."
        )

    current, text = capture_file_snapshot_and_text(
        workdir,
        raw_path,
        max_file_bytes=max_file_bytes,
        read_text=read_text,
    )
    if (
        expected.rel_path
        and current.rel_path
        and ntpath.normcase(current.rel_path) != ntpath.normcase(expected.rel_path)
    ):
        raise StaleFileError(
            f"Error: target path '{current.rel_path}' does not match expected '{expected.rel_path}'."
        )

    if current.status == "blocked":
        raise StaleFileError(current.error or f"Error: {raw_path} resolves outside the workspace.")

    if expected.status == "missing":
        if current.status != "missing":
            raise StaleFileError(
                f"Error: {raw_path} was created or replaced on disk after approval preview (now {current.status}); request approval again."
            )
        return None

    if current.status != expected.status:
        raise StaleFileError(
            f"Error: {raw_path} changed state on disk after approval preview (was {expected.status}, now {current.status}); nothing was modified."
        )
    if current.size != expected.size or current.sha256 != expected.sha256:
        raise StaleFileError(
            f"Error: {raw_path} changed on disk after approval preview; nothing was modified. Re-inspect and request approval again."
        )
    if (
        expected.st_dev is not None
        and current.st_dev is not None
        and current.st_dev != expected.st_dev
    ) or (
        expected.st_ino is not None
        and current.st_ino is not None
        and current.st_ino != expected.st_ino
    ):
        raise StaleFileError(
            f"Error: file identity for {raw_path} changed on disk after approval preview; nothing was modified."
        )
    return text


def _atomic_write_text(
    resolved: Path,
    text: str,
    resolved_workdir: Path,
    *,
    expected_snapshot: FileSnapshot | None = None,
    raw_path: str = "",
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> None:
    """Atomically write UTF-8 text to resolved after revalidating parent/target paths and optional snapshot."""
    if not resolved.resolve(strict=False).is_relative_to(resolved_workdir):
        raise PathSecurityError("Error: target path is outside the workspace.")
    _walk_and_validate_ancestors(resolved, resolved_workdir, raw_path or str(resolved))
    if _is_reparse_link(resolved):
        _ensure_link_stays_inside_workdir(resolved, resolved_workdir, str(resolved))
    if resolved.exists() and resolved.is_dir():
        raise IsADirectoryError("Error: target path is a directory, not a file.")

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=resolved.parent,
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        _walk_and_validate_ancestors(resolved, resolved_workdir, raw_path or str(resolved))
        if _is_reparse_link(resolved):
            _ensure_link_stays_inside_workdir(resolved, resolved_workdir, str(resolved))
        if expected_snapshot is not None:
            _assert_snapshot_matches(
                resolved_workdir,
                raw_path or _to_rel_posix(resolved, resolved_workdir),
                expected_snapshot,
                max_file_bytes=max_file_bytes,
                read_text=False,
            )
        os.replace(tmp_path, resolved)
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def _ensure_safe_parent_dirs(target: Path, resolved_workdir: Path, raw_path: str) -> None:
    """Create parent directories safely while checking for external symlinks/junctions."""
    rel_parent = target.parent.relative_to(resolved_workdir)
    current = resolved_workdir
    for part in rel_parent.parts:
        current = current / part
        if _is_reparse_link(current):
            _ensure_link_stays_inside_workdir(current, resolved_workdir, raw_path)
        if current.exists() and not current.is_dir():
            raise NotADirectoryError(
                f"Error: parent path { _to_rel_posix(current, resolved_workdir) } is not a directory."
            )
        current.mkdir(exist_ok=True)


def _iter_safe_workspace_entries(
    search_root: Path,
    resolved_workdir: Path,
    ignored_dirs: frozenset[str],
):
    """Yield (kind, entry_path) inside search_root without following external symlinks or .env* paths."""
    for root_str, dirnames, filenames in os.walk(search_root, followlinks=False):
        root_path = Path(root_str)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname in ignored_dirs or is_protected_dotenv_name(dname):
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


def _glob_matches(rel_posix: str, pattern: str) -> bool:
    """Match a POSIX relative path against a normalized glob pattern."""
    norm_pat = pattern.strip().replace("\\", "/").lstrip("/")
    if not norm_pat:
        return False

    path_parts = PurePosixPath(rel_posix).parts
    pattern_parts = PurePosixPath(norm_pat).parts

    @cache
    def matches(path_index: int, pattern_index: int) -> bool:
        if pattern_index == len(pattern_parts):
            return path_index == len(path_parts)

        segment = pattern_parts[pattern_index]
        if segment == "**":
            return matches(path_index, pattern_index + 1) or (
                path_index < len(path_parts)
                and matches(path_index + 1, pattern_index)
            )

        return (
            path_index < len(path_parts)
            and fnmatch.fnmatchcase(path_parts[path_index], segment)
            and matches(path_index + 1, pattern_index + 1)
        )

    return matches(0, 0)


def create_filesystem_tools(
    workdir: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_glob_results: int = DEFAULT_MAX_GLOB_RESULTS,
    max_grep_results: int = DEFAULT_MAX_GREP_RESULTS,
    max_read_lines: int = DEFAULT_MAX_READ_LINES,
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
) -> list:
    """Create workspace-scoped filesystem and search tools rooted at workdir."""
    resolved_workdir = workdir.resolve()

    @tool
    def read_file(
        file_path: str,
        start_line: int | None = None,
        end_line: int | None = None,
        line_numbers: bool = False,
    ) -> str:
        """Read a UTF-8 text file inside the workspace, optionally by 1-based line range."""
        if start_line is not None and (isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1):
            return "Error: start_line must be an integer >= 1."
        if end_line is not None and (isinstance(end_line, bool) or not isinstance(end_line, int) or end_line < 1):
            return "Error: end_line must be an integer >= 1."
        if start_line is not None and end_line is not None and end_line < start_line:
            return f"Error: end_line ({end_line}) must be >= start_line ({start_line})."

        try:
            resolved = resolve_workspace_path(resolved_workdir, file_path)
            content = _read_text_safely(resolved, file_path, resolved_workdir, max_file_bytes)
        except (PathSecurityError, FileNotFoundError, IsADirectoryError, ValueError, OSError) as exc:
            msg = str(exc)
            return msg if msg.startswith("Error:") else f"Error: {msg}"

        if start_line is None and end_line is None and not line_numbers:
            return content

        lines = content.splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            return "(empty file; 0 lines)"

        eff_start = start_line if start_line is not None else 1
        if eff_start > total_lines:
            return (
                f"Error: start_line ({eff_start}) exceeds file length "
                f"({total_lines} line{'s' if total_lines != 1 else ''})."
            )

        requested_end = end_line if end_line is not None else total_lines
        clamped_end = min(requested_end, total_lines)

        truncated_by_cap = False
        if (clamped_end - eff_start + 1) > max_read_lines:
            clamped_end = eff_start + max_read_lines - 1
            truncated_by_cap = True

        selected = lines[eff_start - 1 : clamped_end]
        if line_numbers:
            body = "\n".join(
                f"{lineno}: {line}"
                for lineno, line in enumerate(selected, start=eff_start)
            )
        else:
            body = "\n".join(selected)

        notes: list[str] = []
        if end_line is not None and end_line > total_lines:
            notes.append(
                f"[Showing lines {eff_start}-{clamped_end} of {total_lines}; "
                f"requested end_line {end_line} exceeded file length.]"
            )
        if truncated_by_cap:
            notes.append(
                f"[Output capped at {max_read_lines} lines (showing {eff_start}-{clamped_end} "
                f"of {total_lines}); use start_line/end_line to read remaining lines.]"
            )

        return f"{body}\n" + "\n".join(notes) if notes else body

    @tool
    def write_file(file_path: str, text: str, append: bool = False) -> str:
        """Create or replace (or append to) a UTF-8 text file inside the workspace."""
        expected = _BOUND_EXPECTED_SNAPSHOT.get()
        try:
            resolved = resolve_workspace_path(resolved_workdir, file_path)
            if resolved.exists() and resolved.is_dir():
                return f"Error: {file_path} is a directory, not a file."
            rel_display = _to_rel_posix(resolved, resolved_workdir)
            verified_text: str | None = None
            if expected is not None:
                verified_text = _assert_snapshot_matches(
                    resolved_workdir,
                    file_path,
                    expected,
                    max_file_bytes=max_file_bytes,
                    read_text=append,
                )

            _ensure_safe_parent_dirs(resolved, resolved_workdir, file_path)
            existed = resolved.exists()

            if append and existed:
                existing = (
                    verified_text
                    if verified_text is not None
                    else _read_text_safely(resolved, file_path, resolved_workdir, max_file_bytes)
                )
                combined = existing + text
                if len(combined.encode("utf-8")) > max_file_bytes:
                    return f"Error: resulting file exceeds maximum allowed size ({max_file_bytes} bytes)."
                _atomic_write_text(
                    resolved,
                    combined,
                    resolved_workdir,
                    expected_snapshot=expected,
                    raw_path=file_path,
                    max_file_bytes=max_file_bytes,
                )
                return f"Appended to {rel_display} ({len(text)} chars)."

            if len(text.encode("utf-8")) > max_file_bytes:
                return f"Error: content exceeds maximum allowed size ({max_file_bytes} bytes)."

            _atomic_write_text(
                resolved,
                text,
                resolved_workdir,
                expected_snapshot=expected,
                raw_path=file_path,
                max_file_bytes=max_file_bytes,
            )
            action = "Replaced" if existed else "Created"
            return f"{action} {rel_display} ({len(text)} chars)."
        except (PathSecurityError, StaleFileError, IsADirectoryError, NotADirectoryError, ValueError, OSError) as exc:
            msg = str(exc)
            return msg if msg.startswith("Error:") else f"Error: {msg}"

    @tool
    def edit_file(
        file_path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> str:
        """Replace old_text with new_text in a workspace text file.

        Requires non-empty old_text. By default requires exactly one match
        unless replace_all=True is explicitly specified.
        """
        if not old_text:
            return "Error: old_text must not be empty."
        expected = _BOUND_EXPECTED_SNAPSHOT.get()
        try:
            resolved = resolve_workspace_path(resolved_workdir, file_path)
            if expected is not None:
                content = _assert_snapshot_matches(
                    resolved_workdir,
                    file_path,
                    expected,
                    max_file_bytes=max_file_bytes,
                    read_text=True,
                )
                if content is None:
                    return f"Error: {file_path} does not exist."
            else:
                content = _read_text_safely(resolved, file_path, resolved_workdir, max_file_bytes)
            count = content.count(old_text)
            if count == 0:
                return f"Error: old_text not found in {file_path}."
            if count > 1 and not replace_all:
                return (
                    f"Error: old_text found {count} times in {file_path}; "
                    "provide more context for a unique match or set replace_all=True."
                )
            updated = content.replace(old_text, new_text)
            if len(updated.encode("utf-8")) > max_file_bytes:
                return f"Error: updated file exceeds maximum allowed size ({max_file_bytes} bytes)."
            _atomic_write_text(
                resolved,
                updated,
                resolved_workdir,
                expected_snapshot=expected,
                raw_path=file_path,
                max_file_bytes=max_file_bytes,
            )
            rel_display = _to_rel_posix(resolved, resolved_workdir)
            return f"Updated {rel_display} ({count} replacement{'s' if count != 1 else ''})."
        except (PathSecurityError, StaleFileError, FileNotFoundError, IsADirectoryError, ValueError, OSError) as exc:
            msg = str(exc)
            return msg if msg.startswith("Error:") else f"Error: {msg}"

    @tool
    def glob_search(
        pattern: str,
        path: str = "/",
        max_results: int | None = None,
    ) -> str:
        """Search files and folders inside the workspace using a glob pattern."""
        if not pattern or not pattern.strip():
            return "Error: pattern must not be empty."
        effective_max = max_glob_results if max_results is None else max_results
        if isinstance(effective_max, bool) or not isinstance(effective_max, int) or effective_max < 1:
            return "Error: max_results must be a positive integer."

        effective_max = min(effective_max, MAX_GLOB_RESULTS)
        scan_limit = max(effective_max * 10, 2000)
        try:
            search_root = resolve_workspace_path(resolved_workdir, path, allow_root=True)
            if not search_root.exists():
                return f"Error: search path {path} does not exist."
            if not search_root.is_dir():
                return f"Error: search path {path} is not a directory."

            matches: list[str] = []
            scan_capped = False
            for _kind, entry in _iter_safe_workspace_entries(search_root, resolved_workdir, ignored_dirs):
                rel_from_search = entry.relative_to(search_root).as_posix()
                if _glob_matches(rel_from_search, pattern):
                    matches.append(_to_rel_posix(entry, resolved_workdir))
                    if len(matches) >= scan_limit:
                        scan_capped = True
                        break

            if not matches:
                return "No files found."

            sorted_matches = sorted(matches)
            truncated = scan_capped or len(sorted_matches) > effective_max
            visible = sorted_matches[:effective_max]
            if truncated:
                visible.append(
                    f"... (results truncated at {effective_max}; refine pattern or path to see more)"
                )
            return "\n".join(visible)
        except (PathSecurityError, OSError) as exc:
            msg = str(exc)
            return msg if msg.startswith("Error:") else f"Error: {msg}"

    @tool
    def grep_search(
        pattern: str,
        path: str = "/",
        include: str | None = None,
        output_mode: Literal["content", "files_with_matches", "count"] = "content",
    ) -> str:
        """Search text across workspace UTF-8 files using a regular expression."""
        if not pattern:
            return "Error: pattern must not be empty."
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return f"Error: invalid regular expression: {exc}"

        try:
            search_root = resolve_workspace_path(resolved_workdir, path, allow_root=True)
            if not search_root.exists():
                return f"Error: search path {path} does not exist."
            if not search_root.is_dir():
                return f"Error: search path {path} is not a directory."

            results: list[str] = []
            truncated = False

            for kind, entry in _iter_safe_workspace_entries(search_root, resolved_workdir, ignored_dirs):
                if kind != "file":
                    continue
                rel_display = _to_rel_posix(entry, resolved_workdir)
                if include and not (_glob_matches(rel_display, include) or _glob_matches(entry.name, include)):
                    continue
                try:
                    text = _read_text_safely(entry, rel_display, resolved_workdir, max_file_bytes)
                except (ValueError, OSError):
                    continue

                if output_mode == "files_with_matches":
                    if regex.search(text):
                        results.append(rel_display)
                        if len(results) >= max_grep_results:
                            truncated = True
                            break
                elif output_mode == "count":
                    match_count = sum(1 for line in text.splitlines() if regex.search(line))
                    if match_count:
                        results.append(f"{rel_display}:{match_count}")
                        if len(results) >= max_grep_results:
                            truncated = True
                            break
                else:
                    for lineno, line in enumerate(text.splitlines(), start=1):
                        if regex.search(line):
                            results.append(f"{rel_display}:{lineno}:{line}")
                            if len(results) >= max_grep_results:
                                truncated = True
                                break
                    if truncated:
                        break

            if not results:
                return "No matches found."
            if truncated:
                results.append(f"... (results capped at {max_grep_results})")
            return "\n".join(results)
        except (PathSecurityError, OSError) as exc:
            msg = str(exc)
            return msg if msg.startswith("Error:") else f"Error: {msg}"

    return [read_file, write_file, glob_search, grep_search, edit_file]
