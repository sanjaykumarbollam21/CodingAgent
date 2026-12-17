from __future__ import annotations

import ntpath
import os
import re
import stat
import tempfile
from pathlib import Path, PurePosixPath
from typing import Literal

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


def _is_reparse_link(path: Path) -> bool:
    """Return True if path is a symlink or a Windows NTFS junction."""
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction()) if callable(is_junction) else False


def _ensure_link_stays_inside_workdir(link_path: Path, resolved_workdir: Path, raw_path: str) -> None:
    """Verify a symlink/junction target does not point outside resolved_workdir."""
    target = link_path.resolve(strict=False)
    if not target.is_relative_to(resolved_workdir):
        raise PathSecurityError(
            f"Error: {raw_path} resolves through a symlink or junction outside the workspace."
        )
    if link_path.is_symlink():
        raw_target = Path(os.readlink(link_path))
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
        if current.exists() or _is_reparse_link(current):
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
    workdir, and symlinks/junctions pointing outside workdir.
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

    _walk_and_validate_ancestors(rel_candidate, resolved_workdir, raw_path)

    final_resolved = rel_candidate.resolve(strict=False)
    if not final_resolved.is_relative_to(resolved_workdir):
        raise PathSecurityError(f"Error: {raw_path} is outside the workspace.")
    return final_resolved


def _to_rel_posix(path: Path, resolved_workdir: Path) -> str:
    """Return a workspace-relative POSIX path string."""
    rel = path.relative_to(resolved_workdir).as_posix()
    return rel or "."


def _read_text_safely(
    resolved: Path,
    display_path: str,
    resolved_workdir: Path,
    max_file_bytes: int,
) -> str:
    """Validate target type/size/encoding and read UTF-8 text from an open descriptor."""
    if not resolved.exists():
        raise FileNotFoundError(f"Error: {display_path} does not exist.")
    if resolved.is_dir():
        raise IsADirectoryError(f"Error: {display_path} is a directory, not a file.")
    if _is_reparse_link(resolved):
        _ensure_link_stays_inside_workdir(resolved, resolved_workdir, display_path)

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    fd = os.open(resolved, flags)
    try:
        st = os.fstat(fd)
        if stat.S_ISDIR(st.st_mode):
            raise IsADirectoryError(f"Error: {display_path} is a directory, not a file.")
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
        raw = b"".join(chunks)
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


def _atomic_write_text(resolved: Path, text: str, resolved_workdir: Path) -> None:
    """Atomically write UTF-8 text to resolved after revalidating parent/target paths."""
    if not resolved.resolve(strict=False).is_relative_to(resolved_workdir):
        raise PathSecurityError("Error: target path is outside the workspace.")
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
        if _is_reparse_link(resolved):
            _ensure_link_stays_inside_workdir(resolved, resolved_workdir, str(resolved))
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
    """Yield (kind, entry_path) inside search_root without following external symlinks."""
    for root_str, dirnames, filenames in os.walk(search_root, followlinks=False):
        root_path = Path(root_str)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname in ignored_dirs:
                continue
            dpath = root_path / dname
            if _is_reparse_link(dpath):
                target = dpath.resolve(strict=False)
                if not target.is_relative_to(resolved_workdir):
                    continue
            kept_dirs.append(dname)
            yield "dir", dpath
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = root_path / fname
            if _is_reparse_link(fpath):
                target = fpath.resolve(strict=False)
                if not target.is_relative_to(resolved_workdir):
                    continue
            yield "file", fpath


def _glob_matches(rel_posix: str, pattern: str) -> bool:
    """Match a POSIX relative path against a normalized glob pattern."""
    norm_pat = pattern.strip().replace("\\", "/").lstrip("/")
    if not norm_pat:
        return False
    return PurePosixPath(rel_posix).full_match(norm_pat)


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
        try:
            resolved = resolve_workspace_path(resolved_workdir, file_path)
            if resolved.exists() and resolved.is_dir():
                return f"Error: {file_path} is a directory, not a file."
            _ensure_safe_parent_dirs(resolved, resolved_workdir, file_path)
            existed = resolved.exists()
            rel_display = _to_rel_posix(resolved, resolved_workdir)

            if append and existed:
                existing = _read_text_safely(resolved, file_path, resolved_workdir, max_file_bytes)
                combined = existing + text
                if len(combined.encode("utf-8")) > max_file_bytes:
                    return f"Error: resulting file exceeds maximum allowed size ({max_file_bytes} bytes)."
                _atomic_write_text(resolved, combined, resolved_workdir)
                return f"Appended to {rel_display} ({len(text)} chars)."

            if len(text.encode("utf-8")) > max_file_bytes:
                return f"Error: content exceeds maximum allowed size ({max_file_bytes} bytes)."

            _atomic_write_text(resolved, text, resolved_workdir)
            action = "Replaced" if existed else "Created"
            return f"{action} {rel_display} ({len(text)} chars)."
        except (PathSecurityError, IsADirectoryError, NotADirectoryError, ValueError, OSError) as exc:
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
        try:
            resolved = resolve_workspace_path(resolved_workdir, file_path)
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
            _atomic_write_text(resolved, updated, resolved_workdir)
            rel_display = _to_rel_posix(resolved, resolved_workdir)
            return f"Updated {rel_display} ({count} replacement{'s' if count != 1 else ''})."
        except (PathSecurityError, FileNotFoundError, IsADirectoryError, ValueError, OSError) as exc:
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
