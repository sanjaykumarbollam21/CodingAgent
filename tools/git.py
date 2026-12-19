from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain.tools import tool

from agent.approval_preview import default_redact_text
from tools.filesystem import (
    PathSecurityError,
    _ensure_link_stays_inside_workdir,
    _is_reparse_link,
    _to_rel_posix,
    is_protected_dotenv_path,
    resolve_workspace_path,
)
from tools.terminal import (
    _read_stream_bounded,
    _terminate_process_tree,
    build_restricted_env,
)

DEFAULT_GIT_TIMEOUT_SECONDS = 15
MAX_GIT_TIMEOUT_SECONDS = 30
DEFAULT_GIT_MAX_CAPTURE_BYTES = 256 * 1024
MAX_GIT_CONFIG_CAPTURE_BYTES = 256 * 1024
MAX_GIT_METADATA_ENTRIES = 5000
MAX_INCLUDED_CONFIGS = 32
MAX_NEUTRALIZED_FILTERS = 64

_ALLOWED_CMDLINE_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "core.fsmonitor",
        "core.pager",
        "color.ui",
        "core.quotepath",
        "diff.external",
    }
)

DEFAULT_STATUS_MAX_ENTRIES = 200
MAX_STATUS_ENTRIES = 1000
MAX_STATUS_OUTPUT_CHARS = 12000

DEFAULT_DIFF_CONTEXT_LINES = 3
MAX_DIFF_CONTEXT_LINES = 20
DEFAULT_DIFF_MAX_CHARS = 12000
MIN_DIFF_MAX_CHARS = 200
MAX_DIFF_MAX_CHARS = 40000

DEFAULT_LOG_MAX_COUNT = 10
MAX_LOG_MAX_COUNT = 50
MAX_LOG_SUBJECT_CHARS = 200
MAX_LOG_OUTPUT_CHARS = 12000

_GIT_HARDENED_PREFIX: tuple[str, ...] = (
    "--no-pager",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.pager=cat",
    "-c",
    "color.ui=false",
    "-c",
    "core.quotepath=false",
    "-c",
    "diff.external=",
)

_DOTENV_EXCLUDE_PATHSPECS: tuple[str, ...] = (
    ":(exclude,icase).env",
    ":(exclude,icase).env.*",
    ":(exclude,icase)**/.env",
    ":(exclude,icase)**/.env.*",
)

_REF_PATTERN = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._/~^-]{0,127}$")
_SAFE_REUSE_PATH_DELIM = "\x00"


def _apply_redaction(
    text: str,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Apply default credential redaction plus any caller-provided secret redactor."""
    redacted = default_redact_text(text)
    if redact_fn is not None:
        redacted = redact_fn(redacted)
    return redacted


def _bound_text(text: str, max_chars: int, *, notice: str | None = None) -> str:
    """Deterministically cap text output within max_chars."""
    if max_chars < 1:
        return ""
    if len(text) <= max_chars:
        return text
    suffix = notice if notice is not None else f"\n... [output truncated at {max_chars} chars]"
    if len(suffix) >= max_chars:
        return text[:max_chars]
    budget = max_chars - len(suffix)
    return text[:budget].rstrip() + suffix


def _sanitize_inline(text: str, *, max_len: int | None = None) -> str:
    """Collapse newlines/control characters in paths or commit subjects."""
    cleaned = " ".join(text.replace("\r", " ").replace("\n", " ").replace("\t", " ").split())
    cleaned = "".join(ch if (ord(ch) >= 32 and ord(ch) != 127) else "?" for ch in cleaned)
    if max_len is not None and len(cleaned) > max_len:
        if max_len <= 3:
            return cleaned[:max_len]
        return cleaned[: max_len - 3].rstrip() + "..."
    return cleaned


def _validate_int_bound(
    value: Any,
    name: str,
    *,
    min_value: int,
    max_value: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Error [invalid_arguments]: {name} must be an integer.")
    if value < min_value or value > max_value:
        raise ValueError(
            f"Error [invalid_arguments]: {name} must be between {min_value} and {max_value}."
        )
    return value


def _validate_git_ref(raw_ref: Any) -> str:
    """Strictly validate a single Git ref or revision name without accepting options/ranges."""
    if not isinstance(raw_ref, str):
        raise TypeError("Error [invalid_arguments]: ref must be a string.")
    cleaned = raw_ref.strip()
    if not cleaned:
        raise ValueError("Error [invalid_arguments]: ref must not be empty.")
    if "\x00" in cleaned or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in cleaned):
        raise ValueError("Error [invalid_arguments]: ref contains invalid whitespace or control characters.")
    if cleaned.startswith("-"):
        raise ValueError("Error [invalid_arguments]: ref must not start with '-'.")
    if ".." in cleaned or "@{" in cleaned or "//" in cleaned or cleaned.endswith(("/", ".")):
        raise ValueError("Error [invalid_arguments]: malformed Git ref.")
    if not _REF_PATTERN.fullmatch(cleaned):
        raise ValueError("Error [invalid_arguments]: ref contains unsupported characters.")
    return cleaned


def _validate_optional_file_path(
    resolved_workdir: Path,
    file_path: str | None,
) -> str | None:
    """Validate optional file_path within workspace, rejecting traversal and .env* paths."""
    if file_path is None:
        return None
    if not isinstance(file_path, str):
        raise TypeError("Error [invalid_arguments]: file_path must be a string or None.")
    if not file_path.strip():
        raise ValueError("Error [invalid_arguments]: file_path must not be empty.")
    resolved = resolve_workspace_path(resolved_workdir, file_path, allow_root=True)
    if not resolved.exists() and not resolved.is_symlink():
        # Allow inspecting git diff/log for deleted tracked files as long as path safety passed.
        pass
    rel = _to_rel_posix(resolved, resolved_workdir)
    return rel


def _is_protected_git_rel_path(resolved_workdir: Path, rel_path: str) -> bool:
    """Return True if a workspace-relative path targets protected .env / .env.* files."""
    if not rel_path:
        return False
    candidate = (resolved_workdir / rel_path).resolve(strict=False)
    return is_protected_dotenv_path(candidate, resolved_workdir, rel_path)


def _validate_link_inside_workdir(
    candidate: Path,
    resolved_workdir: Path,
    label: str,
    *,
    require_exists: bool = True,
) -> None:
    """Validate that a symlink or NTFS junction does not point outside or break."""
    if not _is_reparse_link(candidate):
        return
    if require_exists and not candidate.exists():
        raise PathSecurityError(
            f"Error [path_security]: {label} is a broken symlink or junction."
        )
    _ensure_link_stays_inside_workdir(candidate, resolved_workdir, label)


def _validate_git_alternates_file(
    alternates_file: Path,
    gitdir: Path,
    resolved_workdir: Path,
) -> None:
    """Validate objects/info/alternates contains only workspace-internal directories."""
    if not (alternates_file.exists() or _is_reparse_link(alternates_file)):
        return
    _validate_link_inside_workdir(alternates_file, resolved_workdir, ".git/objects/info/alternates")
    resolved_alt_file = alternates_file.resolve(strict=False)
    if not resolved_alt_file.is_relative_to(resolved_workdir) or not resolved_alt_file.is_file():
        raise PathSecurityError(
            "Error [path_security]: .git alternates file is invalid or outside the workspace."
        )
    try:
        raw_bytes = resolved_alt_file.read_bytes()
    except OSError as exc:
        raise PathSecurityError(
            f"Error [path_security]: unable to read .git alternates safely: {exc}"
        ) from exc
    if len(raw_bytes) > 64 * 1024 or b"\x00" in raw_bytes:
        raise PathSecurityError("Error [path_security]: malformed .git alternates file.")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PathSecurityError("Error [path_security]: invalid UTF-8 in .git alternates file.") from exc

    objects_dir = gitdir / "objects"
    for line in text.splitlines():
        entry = line.strip()
        if not entry:
            continue
        if len(entry) >= 2 and entry[0] == '"' and entry[-1] == '"':
            entry = entry[1:-1]
        alt_candidate = Path(entry)
        if not alt_candidate.is_absolute():
            alt_candidate = objects_dir / alt_candidate
        _validate_link_inside_workdir(alt_candidate, resolved_workdir, ".git alternate object directory")
        resolved_alt = alt_candidate.resolve(strict=False)
        if not resolved_alt.is_relative_to(resolved_workdir) or not resolved_alt.is_dir():
            raise PathSecurityError(
                "Error [path_security]: .git alternate object directory is missing or outside the workspace."
            )


def _validate_git_metadata_tree(
    gitdir: Path,
    resolved_workdir: Path,
    visited: set[Path] | None = None,
) -> None:
    """Validate internal .git directory links, alternates, and commondir stay inside workspace."""
    if visited is None:
        visited = set()
    resolved_gitdir = gitdir.resolve(strict=False)
    if not resolved_gitdir.is_relative_to(resolved_workdir) or not resolved_gitdir.is_dir():
        raise PathSecurityError(
            "Error [path_security]: .git metadata directory is invalid or outside the workspace."
        )
    if resolved_gitdir in visited:
        return
    visited.add(resolved_gitdir)

    stack: list[Path] = [resolved_gitdir]
    seen_count = 0
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    seen_count += 1
                    if seen_count > MAX_GIT_METADATA_ENTRIES:
                        raise PathSecurityError(
                            "Error [path_security]: .git metadata tree exceeds safe inspection bounds."
                        )
                    entry_path = Path(entry.path)
                    _validate_link_inside_workdir(
                        entry_path,
                        resolved_workdir,
                        f".git/{entry.name}",
                    )
                    if entry.is_dir(follow_symlinks=True):
                        sub_resolved = entry_path.resolve(strict=False)
                        if not sub_resolved.is_relative_to(resolved_workdir):
                            raise PathSecurityError(
                                "Error [path_security]: .git subdirectory resolves outside the workspace."
                            )
                        # Skip descending into loose 2-hex object fanout shards (objects/00..ff)
                        # so legitimate large repositories do not trip metadata entry bounds.
                        if (
                            current.name == "objects"
                            and len(entry.name) == 2
                            and all(ch in "0123456789abcdefABCDEF" for ch in entry.name)
                        ):
                            continue
                        if sub_resolved not in visited:
                            visited.add(sub_resolved)
                            stack.append(sub_resolved)
        except OSError as exc:
            raise PathSecurityError(
                f"Error [path_security]: unable to inspect .git metadata safely: {exc}"
            ) from exc

    _validate_git_alternates_file(
        resolved_gitdir / "objects" / "info" / "alternates",
        resolved_gitdir,
        resolved_workdir,
    )

    commondir_file = resolved_gitdir / "commondir"
    if commondir_file.exists() or _is_reparse_link(commondir_file):
        _validate_link_inside_workdir(commondir_file, resolved_workdir, ".git/commondir")
        resolved_common_file = commondir_file.resolve(strict=False)
        if not resolved_common_file.is_relative_to(resolved_workdir) or not resolved_common_file.is_file():
            raise PathSecurityError(
                "Error [path_security]: .git/commondir is invalid or outside the workspace."
            )
        try:
            common_bytes = resolved_common_file.read_bytes()
        except OSError as exc:
            raise PathSecurityError(
                f"Error [path_security]: unable to read .git/commondir safely: {exc}"
            ) from exc
        if len(common_bytes) > 4096 or b"\x00" in common_bytes:
            raise PathSecurityError("Error [path_security]: malformed .git/commondir file.")
        try:
            common_raw = common_bytes.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise PathSecurityError("Error [path_security]: invalid UTF-8 in .git/commondir.") from exc
        if not common_raw:
            raise PathSecurityError("Error [path_security]: empty .git/commondir target.")
        common_path = Path(common_raw)
        if not common_path.is_absolute():
            common_path = resolved_gitdir / common_path
        _validate_link_inside_workdir(common_path, resolved_workdir, ".git/commondir target")
        resolved_common = common_path.resolve(strict=False)
        if not resolved_common.is_relative_to(resolved_workdir) or not resolved_common.is_dir():
            raise PathSecurityError(
                "Error [path_security]: .git commondir target points outside the workspace."
            )
        _validate_git_metadata_tree(resolved_common, resolved_workdir, visited)


def _validate_git_link_file(dot_git: Path, resolved_workdir: Path) -> Path:
    """Validate a .git gitdir file stays strictly inside resolved_workdir and return resolved gitdir."""
    try:
        raw_bytes = dot_git.read_bytes()
    except OSError as exc:
        raise PathSecurityError(
            f"Error [path_security]: unable to read .git metadata safely: {exc}"
        ) from exc

    if len(raw_bytes) > 4096 or b"\x00" in raw_bytes:
        raise PathSecurityError("Error [path_security]: malformed .git metadata file.")
    try:
        text = raw_bytes.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise PathSecurityError("Error [path_security]: invalid UTF-8 in .git metadata file.") from exc

    match = re.match(r"^gitdir:\s*(.+)$", text, re.IGNORECASE)
    if not match:
        raise PathSecurityError("Error [path_security]: malformed .git gitdir pointer.")

    raw_target = match.group(1).strip()
    if not raw_target or "\x00" in raw_target:
        raise PathSecurityError("Error [path_security]: invalid .git gitdir target.")

    target_candidate = Path(raw_target)
    if not target_candidate.is_absolute():
        target_candidate = resolved_workdir / target_candidate

    _validate_link_inside_workdir(target_candidate, resolved_workdir, ".git gitdir target")

    resolved_gitdir = target_candidate.resolve(strict=False)
    if not resolved_gitdir.is_relative_to(resolved_workdir):
        raise PathSecurityError(
            "Error [path_security]: .git gitdir target points outside the workspace."
        )
    if not resolved_gitdir.is_dir():
        raise PathSecurityError(
            "Error [path_security]: .git gitdir target directory does not exist inside workspace."
        )
    return resolved_gitdir


def _validate_workspace_git_boundary(resolved_workdir: Path) -> Path | None:
    """Validate .git inside resolved_workdir cannot escape workspace and return resolved gitdir if present."""
    dot_git = resolved_workdir / ".git"
    has_reparse = _is_reparse_link(dot_git)
    if has_reparse:
        _validate_link_inside_workdir(dot_git, resolved_workdir, ".git")
    elif not dot_git.exists():
        return None

    gitdir: Path | None = None
    if dot_git.is_file():
        gitdir = _validate_git_link_file(dot_git, resolved_workdir)
    elif dot_git.is_dir():
        gitdir = dot_git.resolve(strict=False)
        if not gitdir.is_relative_to(resolved_workdir):
            raise PathSecurityError(
                "Error [path_security]: .git directory resolves outside the workspace."
            )
    else:
        raise PathSecurityError("Error [path_security]: unsupported .git entry type.")

    _validate_git_metadata_tree(gitdir, resolved_workdir)
    return gitdir


def _build_git_env(resolved_workdir: Path) -> dict[str, str]:
    """Build restricted environment preventing prompts, system/global configs, locks, and parent traversal."""
    env = build_restricted_env()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = "nul" if os.name == "nt" else "/dev/null"
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_PAGER"] = "cat"
    if resolved_workdir != resolved_workdir.parent:
        env["GIT_CEILING_DIRECTORIES"] = str(resolved_workdir.parent)
    return env


def _run_git_bytes(
    resolved_workdir: Path,
    args: list[str],
    *,
    extra_config_args: tuple[str, ...] | list[str] = (),
    timeout_seconds: int = DEFAULT_GIT_TIMEOUT_SECONDS,
    max_capture_bytes: int = DEFAULT_GIT_MAX_CAPTURE_BYTES,
) -> tuple[int, bytes, bytes, bool]:
    """Execute read-only hardened git command strictly inside resolved_workdir."""
    git_exe = shutil.which("git")
    if not git_exe:
        raise FileNotFoundError("Error [not_found]: Git executable not found on PATH.")

    _validate_workspace_git_boundary(resolved_workdir)

    eff_timeout = max(1, min(timeout_seconds, MAX_GIT_TIMEOUT_SECONDS))
    cmd = [git_exe, *_GIT_HARDENED_PREFIX, *extra_config_args, *args]
    env = _build_git_env(resolved_workdir)
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0

    proc: subprocess.Popen[bytes] = subprocess.Popen(
        cmd,
        cwd=str(resolved_workdir),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        creationflags=creationflags,
    )

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    stdout_trunc = [False]
    stderr_trunc = [False]

    t_out = threading.Thread(
        target=_read_stream_bounded,
        args=(proc.stdout, max_capture_bytes, stdout_chunks, stdout_trunc),
        daemon=True,
    )
    t_err = threading.Thread(
        target=_read_stream_bounded,
        args=(proc.stderr, max_capture_bytes, stderr_chunks, stderr_trunc),
        daemon=True,
    )
    t_out.start()
    t_err.start()

    try:
        rc = proc.wait(timeout=eff_timeout)
    except subprocess.TimeoutExpired as exc:
        _terminate_process_tree(proc)
        t_out.join(timeout=2)
        t_err.join(timeout=2)
        raise TimeoutError(
            f"Error [timeout]: Git command timed out after {eff_timeout}s and was terminated."
        ) from exc

    t_out.join(timeout=2)
    t_err.join(timeout=2)
    return rc, b"".join(stdout_chunks), b"".join(stderr_chunks), stdout_trunc[0]


def _decode_git(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace").replace("\r\n", "\n")


def _parse_git_config_origin_z(
    raw_bytes: bytes,
    resolved_workdir: Path,
) -> list[tuple[Path | None, str, str]]:
    """Parse `git config --show-origin --list -z` into validated (origin_path, key, value) tuples."""
    if not raw_bytes:
        return []
    if not raw_bytes.endswith(b"\x00"):
        raise PathSecurityError(
            "Error [path_security]: malformed or truncated Git config output."
        )
    raw_tokens = raw_bytes.split(b"\x00")[:-1]
    if len(raw_tokens) % 2 != 0:
        raise PathSecurityError(
            "Error [path_security]: missing or misaligned Git config origin metadata."
        )

    entries: list[tuple[Path | None, str, str]] = []
    for idx in range(0, len(raw_tokens), 2):
        origin_tok = raw_tokens[idx].decode("utf-8", errors="replace")
        rec_tok = raw_tokens[idx + 1].decode("utf-8", errors="replace")
        if "\n" in rec_tok:
            key, val = rec_tok.split("\n", 1)
        else:
            key, val = rec_tok, ""

        if origin_tok == "command line:":
            if key.casefold() not in _ALLOWED_CMDLINE_CONFIG_KEYS:
                raise PathSecurityError(
                    "Error [path_security]: unexpected command-line Git config entry."
                )
            entries.append((None, key, val))
            continue

        if not origin_tok.startswith("file:"):
            raise PathSecurityError(
                "Error [path_security]: unsupported or missing Git config origin."
            )
        origin_raw = origin_tok[len("file:") :]
        if not origin_raw or "\x00" in origin_raw:
            raise PathSecurityError(
                "Error [path_security]: invalid Git config origin path."
            )
        origin_candidate = Path(origin_raw)
        if not origin_candidate.is_absolute():
            origin_candidate = resolved_workdir / origin_candidate
        _validate_link_inside_workdir(
            origin_candidate,
            resolved_workdir,
            "Git config origin",
            require_exists=True,
        )
        resolved_origin = origin_candidate.resolve(strict=False)
        if not resolved_origin.is_relative_to(resolved_workdir) or not resolved_origin.is_file():
            raise PathSecurityError(
                "Error [path_security]: Git config origin resolves outside the workspace or is unreadable."
            )
        entries.append((resolved_origin, key, val))
    return entries


def _validate_and_collect_include_targets(
    entries: list[tuple[Path | None, str, str]],
    resolved_workdir: Path,
) -> list[Path]:
    """Validate [include] / [includeIf] targets relative to their true originating config file."""
    targets: list[Path] = []
    for resolved_origin, key, raw_val in entries:
        lower_key = key.casefold()
        if lower_key != "include.path" and not (
            lower_key.startswith("includeif.") and lower_key.endswith(".path")
        ):
            continue
        if resolved_origin is None:
            raise PathSecurityError(
                "Error [path_security]: include directive missing originating config file."
            )
        cleaned = raw_val.strip()
        if (
            not cleaned
            or "\x00" in cleaned
            or cleaned.startswith(("~/", "~\\"))
            or cleaned == "~"
        ):
            raise PathSecurityError(
                "Error [path_security]: unsafe Git config include target."
            )
        inc_path = Path(cleaned)
        if not inc_path.is_absolute():
            inc_path = resolved_origin.parent / inc_path
        _validate_link_inside_workdir(
            inc_path,
            resolved_workdir,
            "Git config include",
            require_exists=True,
        )
        resolved_inc = inc_path.resolve(strict=False)
        if not resolved_inc.is_relative_to(resolved_workdir) or not resolved_inc.is_file():
            raise PathSecurityError(
                "Error [path_security]: Git config include is missing, inaccessible, or outside the workspace."
            )
        targets.append(resolved_inc)
    return targets


def _inspect_and_neutralize_repo_filters(
    resolved_workdir: Path,
    gitdir: Path | None,
    *,
    timeout_seconds: int = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> tuple[str, ...]:
    """Discover all repo/worktree/included filter definitions safely and neutralize them via -c."""
    if gitdir is None:
        raise PathSecurityError(
            "Error [path_security]: unable to locate validated workspace .git metadata."
        )

    # First read without includes so every root config origin and first-level include
    # is validated against its true originating file BEFORE Git opens any included file.
    rc0, out0, err0, trunc0 = _run_git_bytes(
        resolved_workdir,
        ["config", "--no-includes", "--show-origin", "--list", "-z"],
        timeout_seconds=timeout_seconds,
        max_capture_bytes=MAX_GIT_CONFIG_CAPTURE_BYTES,
    )
    if rc0 != 0 or trunc0:
        detail = _sanitize_inline(_decode_git(err0), max_len=160)
        raise PathSecurityError(
            "Error [path_security]: unable to inspect repository Git configuration safely"
            + (f" ({detail})." if detail else ".")
        )
    base_entries = _parse_git_config_origin_z(out0, resolved_workdir)
    validated_origins: set[Path] = {origin for origin, _k, _v in base_entries if origin is not None}
    pending_includes: list[Path] = _validate_and_collect_include_targets(
        base_entries, resolved_workdir
    )
    visited_includes: set[Path] = set()

    # Recursively inspect and validate every chained [include] / [includeIf] file via
    # `--file <validated_file> --no-includes` BEFORE running `--includes` globally.
    while pending_includes:
        inc_file = pending_includes.pop(0)
        if inc_file in visited_includes:
            continue
        if len(visited_includes) >= MAX_INCLUDED_CONFIGS:
            raise PathSecurityError(
                "Error [path_security]: too many Git config include files in repository."
            )
        visited_includes.add(inc_file)
        validated_origins.add(inc_file)

        rc_inc, out_inc, err_inc, trunc_inc = _run_git_bytes(
            resolved_workdir,
            ["config", "--file", str(inc_file), "--no-includes", "--show-origin", "--list", "-z"],
            timeout_seconds=timeout_seconds,
            max_capture_bytes=MAX_GIT_CONFIG_CAPTURE_BYTES,
        )
        if rc_inc != 0 or trunc_inc:
            detail = _sanitize_inline(_decode_git(err_inc), max_len=160)
            raise PathSecurityError(
                "Error [path_security]: unable to inspect included Git configuration file safely"
                + (f" ({detail})." if detail else ".")
            )
        inc_entries = _parse_git_config_origin_z(out_inc, resolved_workdir)
        for origin, _k, _v in inc_entries:
            if origin is not None and origin != inc_file:
                raise PathSecurityError(
                    "Error [path_security]: unexpected Git config origin mismatch."
                )
        pending_includes.extend(
            _validate_and_collect_include_targets(inc_entries, resolved_workdir)
        )

    # All transitive include targets are verified inside resolved_workdir; now inspect
    # effective local + worktree + included entries with `--show-origin` cross-check.
    rc1, out1, err1, trunc1 = _run_git_bytes(
        resolved_workdir,
        ["config", "--includes", "--show-origin", "--list", "-z"],
        timeout_seconds=timeout_seconds,
        max_capture_bytes=MAX_GIT_CONFIG_CAPTURE_BYTES,
    )
    if rc1 != 0 or trunc1:
        detail = _sanitize_inline(_decode_git(err1), max_len=160)
        raise PathSecurityError(
            "Error [path_security]: unable to inspect included Git configuration safely"
            + (f" ({detail})." if detail else ".")
        )
    all_entries = _parse_git_config_origin_z(out1, resolved_workdir)
    for origin, _k, _v in all_entries:
        if origin is not None and origin not in validated_origins:
            raise PathSecurityError(
                "Error [path_security]: unvalidated Git config origin encountered."
            )
    _validate_and_collect_include_targets(all_entries, resolved_workdir)

    filter_names: set[str] = set()
    for _origin, key, _val in all_entries:
        if key[:7].casefold() != "filter.":
            continue
        rest = key[7:]
        if "." not in rest:
            raise PathSecurityError(
                "Error [path_security]: unsupported Git filter configuration key."
            )
        fname, var_name = rest.rsplit(".", 1)
        if var_name.casefold() in {"clean", "smudge", "process", "required"}:
            if (
                not fname
                or "=" in fname
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in fname)
            ):
                raise PathSecurityError(
                    "Error [path_security]: unsafe Git filter name cannot be safely neutralized."
                )
            filter_names.add(fname)
            if len(filter_names) > MAX_NEUTRALIZED_FILTERS:
                raise PathSecurityError(
                    "Error [path_security]: too many Git filters configured in repository."
                )

    overrides: list[str] = []
    for fname in sorted(filter_names):
        overrides.extend(
            [
                "-c",
                f"filter.{fname}.clean=",
                "-c",
                f"filter.{fname}.smudge=",
                "-c",
                f"filter.{fname}.process=",
                "-c",
                f"filter.{fname}.required=false",
            ]
        )
    return tuple(overrides)


def _prepare_workspace_repo(
    resolved_workdir: Path,
    *,
    timeout_seconds: int = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> tuple[bool, str | None, tuple[str, ...]]:
    """Verify repo confinement inside workspace and return filter-neutralization overrides."""
    gitdir = _validate_workspace_git_boundary(resolved_workdir)
    config_overrides: tuple[str, ...] = ()
    if gitdir is not None:
        # Validate all transitive [include]/[includeIf] targets and discover filters BEFORE
        # running any Git command (such as `rev-parse`) that implicitly reads includes.
        config_overrides = _inspect_and_neutralize_repo_filters(
            resolved_workdir,
            gitdir,
            timeout_seconds=timeout_seconds,
        )

    rc, out_b, err_b, _ = _run_git_bytes(
        resolved_workdir,
        ["rev-parse", "--show-toplevel"],
        extra_config_args=config_overrides,
        timeout_seconds=timeout_seconds,
        max_capture_bytes=16 * 1024,
    )
    err_text = _decode_git(err_b).strip()
    if rc != 0:
        lowered = err_text.lower()
        if "not a git repository" in lowered:
            return False, "Not a Git repository (within the workspace boundary).", ()
        return False, None, ()

    top_str = _decode_git(out_b).strip()
    if not top_str:
        return False, "Not a Git repository (within the workspace boundary).", ()

    top_path = Path(top_str).resolve(strict=False)
    same_root = (
        str(top_path).casefold() == str(resolved_workdir).casefold()
        if os.name == "nt"
        else top_path == resolved_workdir
    )
    if not same_root:
        raise PathSecurityError(
            "Error [path_security]: Git repository root is outside the active workspace."
        )
    if gitdir is None:
        raise PathSecurityError(
            "Error [path_security]: unable to locate validated workspace .git metadata."
        )
    return True, None, config_overrides


def _is_unborn_head_error(stderr_text: str) -> bool:
    lowered = stderr_text.lower()
    return (
        "does not have any commits yet" in lowered
        or "ambiguous argument 'head'" in lowered
        or "bad revision 'head'" in lowered
        or "needed a single revision" in lowered
    )


def _parse_diff_header_paths(header_line: str) -> tuple[str, str]:
    """Extract a/ and b/ paths cleanly from a 'diff --git ...' header line."""
    body = header_line[len("diff --git "):].strip()
    if body.startswith('"') and body.endswith('"'):
        q_match = re.match(r'^"a/(.+?)"\s+"b/(.+?)"$', body)
        if q_match:
            return q_match.group(1), q_match.group(2)
    if body.startswith("a/") and len(body) >= 5:
        mid = (len(body) - 1) // 2
        if body[mid:].startswith(" b/") and body[2:mid] == body[mid + 3 :]:
            same = body[2:mid]
            return same, same
    match = re.match(r'^"?a/(.+?)"?\s+"?b/(.+?)"?$', body)
    if match:
        return match.group(1), match.group(2)
    return "", ""


def _diff_block_touches_dotenv(block: list[str], resolved_workdir: Path) -> bool:
    """Return True if a diff block header or file-path metadata references .env*."""
    if not block:
        return False
    if block[0].startswith("diff --git "):
        pa, pb = _parse_diff_header_paths(block[0])
        if _is_protected_git_rel_path(resolved_workdir, pa) or _is_protected_git_rel_path(resolved_workdir, pb):
            return True
    for line in block[1:8]:
        if line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            candidate = line.split(" ", 2)[2].strip().strip('"')
            if _is_protected_git_rel_path(resolved_workdir, candidate):
                return True
        elif line.startswith(("--- a/", "+++ b/", "--- \"a/", "+++ \"b/")):
            candidate = line[6:].strip().rstrip('"') if line.startswith(("--- a/", "+++ b/")) else line[7:].strip().rstrip('"')
            if _is_protected_git_rel_path(resolved_workdir, candidate):
                return True
        elif line.startswith("@@"):
            break
    return False


def _filter_dotenv_diff_sections(diff_text: str, resolved_workdir: Path) -> str:
    """Filter any diff section touching .env / .env.* out of raw Git diff output."""
    if not diff_text.strip():
        return ""
    lines = diff_text.splitlines()
    kept_blocks: list[list[str]] = []
    current_block: list[str] = []

    for line in lines:
        if line.startswith("diff --git "):
            if current_block and not _diff_block_touches_dotenv(current_block, resolved_workdir):
                kept_blocks.append(current_block)
            current_block = [line]
        else:
            current_block.append(line)

    if current_block and not _diff_block_touches_dotenv(current_block, resolved_workdir):
        kept_blocks.append(current_block)

    return "\n".join("\n".join(block) for block in kept_blocks)


def _parse_porcelain_v2_status(
    raw_bytes: bytes,
    resolved_workdir: Path,
) -> tuple[str, str, list[str], list[str], list[str], list[str]]:
    """Parse NUL-delimited `git status --porcelain=v2 --branch -z` output."""
    tokens = [tok.decode("utf-8", errors="replace") for tok in raw_bytes.split(b"\x00")]
    branch = "(unknown)"
    tracking_info = ""
    staged: list[str] = []
    unstaged: list[str] = []
    untracked: list[str] = []
    unmerged: list[str] = []

    idx = 0
    n = len(tokens)
    while idx < n:
        rec = tokens[idx]
        idx += 1
        if not rec:
            continue

        if rec.startswith("# branch.head "):
            branch = _sanitize_inline(rec[len("# branch.head "):].strip(), max_len=128) or "(unknown)"
        elif rec.startswith("# branch.ab "):
            ab = _sanitize_inline(rec[len("# branch.ab "):].strip(), max_len=64)
            if ab:
                tracking_info = ab
        elif rec.startswith("1 "):
            # 1 <XY> <sub> <mH> <mI> <mW> <hH> <hI> <path>
            parts = rec.split(" ", 8)
            if len(parts) < 9:
                continue
            xy = parts[1]
            path = parts[8]
            if _is_protected_git_rel_path(resolved_workdir, path):
                continue
            safe_path = _sanitize_inline(path, max_len=240)
            if xy[0] != ".":
                staged.append(f"[{xy[0]}] {safe_path}")
            if len(xy) > 1 and xy[1] != ".":
                unstaged.append(f"[{xy[1]}] {safe_path}")
        elif rec.startswith("2 "):
            # 2 <XY> <sub> <mH> <mI> <mW> <hH> <hI> <X><score> <path>\0<origPath>
            parts = rec.split(" ", 9)
            if idx >= n:
                continue
            orig_path = tokens[idx]
            idx += 1
            if len(parts) < 10:
                continue
            xy = parts[1]
            path = parts[9]
            if _is_protected_git_rel_path(resolved_workdir, path) or _is_protected_git_rel_path(
                resolved_workdir, orig_path
            ):
                continue
            safe_path = _sanitize_inline(path, max_len=200)
            safe_orig = _sanitize_inline(orig_path, max_len=200)
            label = f"{safe_orig} -> {safe_path}" if safe_orig else safe_path
            if xy[0] != ".":
                staged.append(f"[{xy[0]}] {label}")
            if len(xy) > 1 and xy[1] != ".":
                unstaged.append(f"[{xy[1]}] {label}")
        elif rec.startswith("u "):
            # u <XY> <sub> <m1> <m2> <m3> <mW> <h1> <h2> <h3> <path>
            parts = rec.split(" ", 10)
            if len(parts) < 11:
                continue
            xy = parts[1]
            path = parts[10]
            if _is_protected_git_rel_path(resolved_workdir, path):
                continue
            unmerged.append(f"[{xy}] {_sanitize_inline(path, max_len=240)}")
        elif rec.startswith("? "):
            path = rec[2:]
            if _is_protected_git_rel_path(resolved_workdir, path):
                continue
            untracked.append(_sanitize_inline(path, max_len=240))

    return branch, tracking_info, staged, unstaged, untracked, unmerged


@dataclass(frozen=True)
class WorkspaceGitChange:
    """Deduplicated read-only Git working-tree change record."""

    path: str
    orig_path: str | None = None
    statuses: tuple[str, ...] = ()
    staged: bool = False
    unstaged: bool = False
    untracked: bool = False
    unmerged: bool = False


def collect_workspace_git_changes(
    workdir: Path,
    *,
    max_capture_bytes: int = DEFAULT_GIT_MAX_CAPTURE_BYTES,
    timeout_seconds: int = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> tuple[bool, str | None, list[WorkspaceGitChange], bool]:
    """Collect deduplicated Git working-tree changes using existing safe Git helpers.

    Returns (is_repo, error_or_non_repo_message, changes, stream_truncated).
    """
    resolved_workdir = workdir.resolve()
    eff_capture_bytes = max(1024, min(int(max_capture_bytes), DEFAULT_GIT_MAX_CAPTURE_BYTES))
    is_repo, non_repo_msg, config_overrides = _prepare_workspace_repo(
        resolved_workdir,
        timeout_seconds=timeout_seconds,
    )
    if not is_repo:
        return False, non_repo_msg or "Not a Git repository.", [], False

    rc, out_b, err_b, stream_truncated = _run_git_bytes(
        resolved_workdir,
        [
            "status",
            "--porcelain=v2",
            "--branch",
            "-z",
            "--untracked-files=all",
            "--",
            ".",
            *_DOTENV_EXCLUDE_PATHSPECS,
        ],
        extra_config_args=config_overrides,
        timeout_seconds=timeout_seconds,
        max_capture_bytes=eff_capture_bytes,
    )
    if rc != 0:
        err_clean = _sanitize_inline(_decode_git(err_b), max_len=240)
        return (
            True,
            f"Error [command_failed]: git status failed ({err_clean or f'exit code {rc}'}).",
            [],
            False,
        )

    if stream_truncated and out_b and not out_b.endswith(b"\x00"):
        out_b = out_b.rsplit(b"\x00", 1)[0] + b"\x00" if b"\x00" in out_b else b""

    _branch, _ab, staged, unstaged, untracked, unmerged = _parse_porcelain_v2_status(
        out_b,
        resolved_workdir,
    )

    merged: dict[str, dict[str, Any]] = {}

    def _add_entry(raw_item: str, bucket: str) -> None:
        code = ""
        body = raw_item
        if bucket != "untracked" and raw_item.startswith("["):
            end_br = raw_item.find("]")
            if end_br > 1:
                code = raw_item[1:end_br].strip()
                body = raw_item[end_br + 1 :].strip()
        orig_path: str | None = None
        path = body
        if " -> " in body:
            orig_part, new_part = body.split(" -> ", 1)
            orig_path = orig_part.strip() or None
            path = new_part.strip()
        if not path:
            return
        key = path.casefold() if os.name == "nt" else path
        rec = merged.get(key)
        if rec is None:
            rec = {
                "path": path,
                "orig_path": orig_path,
                "statuses": [],
                "staged": False,
                "unstaged": False,
                "untracked": False,
                "unmerged": False,
            }
            merged[key] = rec
        elif orig_path and not rec["orig_path"]:
            rec["orig_path"] = orig_path

        rec[bucket] = True
        status_label = f"{bucket}:{code}" if code else bucket
        if status_label not in rec["statuses"]:
            rec["statuses"].append(status_label)

    for item in staged:
        _add_entry(item, "staged")
    for item in unstaged:
        _add_entry(item, "unstaged")
    for item in untracked:
        _add_entry(item, "untracked")
    for item in unmerged:
        _add_entry(item, "unmerged")

    changes = [
        WorkspaceGitChange(
            path=rec["path"],
            orig_path=rec["orig_path"],
            statuses=tuple(rec["statuses"]),
            staged=rec["staged"],
            unstaged=rec["unstaged"],
            untracked=rec["untracked"],
            unmerged=rec["unmerged"],
        )
        for rec in merged.values()
    ]
    return True, None, changes, stream_truncated


def create_git_tools(
    workdir: Path,
    *,
    redact_fn: Callable[[str], str] | None = None,
    timeout_seconds: int = DEFAULT_GIT_TIMEOUT_SECONDS,
    max_capture_bytes: int = DEFAULT_GIT_MAX_CAPTURE_BYTES,
) -> list[Any]:
    """Create strictly read-only, workspace-confined Git inspection tools."""
    resolved_workdir = workdir.resolve()
    eff_capture_bytes = max(1024, min(int(max_capture_bytes), DEFAULT_GIT_MAX_CAPTURE_BYTES))

    def _safe_error(exc: BaseException, fallback_category: str = "command_failed") -> str:
        msg = str(exc).strip()
        if msg.startswith("Error ["):
            return _apply_redaction(msg, redact_fn)
        if msg.startswith("Error:"):
            return _apply_redaction(f"Error [{fallback_category}]: {msg[len('Error:'):].strip()}", redact_fn)
        return _apply_redaction(f"Error [{fallback_category}]: {msg or type(exc).__name__}", redact_fn)

    @tool
    def git_status(max_entries: int = DEFAULT_STATUS_MAX_ENTRIES) -> str:
        """Inspect Git branch, clean/dirty state, and changed files inside the active workspace."""
        try:
            eff_max = _validate_int_bound(
                max_entries,
                "max_entries",
                min_value=1,
                max_value=MAX_STATUS_ENTRIES,
            )
            is_repo, non_repo_msg, config_overrides = _prepare_workspace_repo(
                resolved_workdir,
                timeout_seconds=timeout_seconds,
            )
            if not is_repo:
                return non_repo_msg or "Error [command_failed]: Git status failed."

            rc, out_b, err_b, stream_truncated = _run_git_bytes(
                resolved_workdir,
                [
                    "status",
                    "--porcelain=v2",
                    "--branch",
                    "-z",
                    "--untracked-files=all",
                    "--",
                    ".",
                    *_DOTENV_EXCLUDE_PATHSPECS,
                ],
                extra_config_args=config_overrides,
                timeout_seconds=timeout_seconds,
                max_capture_bytes=eff_capture_bytes,
            )
            if rc != 0:
                err_clean = _sanitize_inline(_decode_git(err_b), max_len=240)
                return _apply_redaction(
                    f"Error [command_failed]: git status failed ({err_clean or f'exit code {rc}'}).",
                    redact_fn,
                )

            if stream_truncated and out_b and not out_b.endswith(b"\x00"):
                out_b = out_b.rsplit(b"\x00", 1)[0] + b"\x00" if b"\x00" in out_b else b""

            branch, ab, staged, unstaged, untracked, unmerged = _parse_porcelain_v2_status(
                out_b,
                resolved_workdir,
            )
            total_changes = len(staged) + len(unstaged) + len(untracked) + len(unmerged)
            branch_line = f"Branch: {branch}" + (f" ({ab})" if ab else "")
            if total_changes == 0:
                if stream_truncated:
                    return _apply_redaction(
                        (
                            f"{branch_line}\n"
                            f"State: incomplete (raw git status output truncated at {eff_capture_bytes} bytes; "
                            "full status is unavailable)"
                        ),
                        redact_fn,
                    )
                return _apply_redaction(f"{branch_line}\nState: clean (no changes)", redact_fn)

            if stream_truncated:
                state_line = (
                    f"State: dirty (incomplete — raw git status output truncated at {eff_capture_bytes} bytes; "
                    f"counts are lower bounds: staged>={len(staged)}, unstaged>={len(unstaged)}, "
                    f"untracked>={len(untracked)}, unmerged>={len(unmerged)})"
                )
            else:
                state_line = (
                    f"State: dirty (staged={len(staged)}, unstaged={len(unstaged)}, "
                    f"untracked={len(untracked)}, unmerged={len(unmerged)})"
                )

            lines: list[str] = [branch_line, state_line]

            remaining = eff_max
            omitted = 0

            def _append_group(title: str, items: list[str]) -> None:
                nonlocal remaining, omitted
                if not items:
                    return
                if remaining <= 0:
                    omitted += len(items)
                    return
                count_label = f">={len(items)}" if stream_truncated else str(len(items))
                lines.append(f"{title} ({count_label}):")
                take = items[:remaining]
                omitted += len(items) - len(take)
                remaining -= len(take)
                for item in take:
                    lines.append(f"  {item}")

            _append_group("Staged", staged)
            _append_group("Unstaged", unstaged)
            _append_group("Untracked", untracked)
            _append_group("Unmerged", unmerged)

            if omitted > 0:
                lines.append(f"... ({omitted} additional parsed change(s) omitted; max_entries={eff_max})")
            if stream_truncated:
                lines.append(
                    f"... [warning: raw git status output truncated at {eff_capture_bytes} bytes; "
                    "additional changes may exist and counts are incomplete]"
                )

            return _bound_text(_apply_redaction("\n".join(lines), redact_fn), MAX_STATUS_OUTPUT_CHARS)
        except FileNotFoundError as exc:
            return _safe_error(exc, "not_found")
        except PathSecurityError as exc:
            return _safe_error(exc, "path_security")
        except TimeoutError as exc:
            return _safe_error(exc, "timeout")
        except (TypeError, ValueError, OSError) as exc:
            return _safe_error(exc, "invalid_arguments" if isinstance(exc, ValueError) else "command_failed")

    @tool
    def git_diff(
        file_path: str | None = None,
        staged: bool = False,
        ref: str | None = None,
        context_lines: int = DEFAULT_DIFF_CONTEXT_LINES,
        max_chars: int = DEFAULT_DIFF_MAX_CHARS,
    ) -> str:
        """Inspect bounded staged, unstaged, or ref-compared diffs inside the active workspace."""
        try:
            if not isinstance(staged, bool):
                return "Error [invalid_arguments]: staged must be a boolean."
            eff_ctx = _validate_int_bound(
                context_lines,
                "context_lines",
                min_value=0,
                max_value=MAX_DIFF_CONTEXT_LINES,
            )
            eff_max_chars = _validate_int_bound(
                max_chars,
                "max_chars",
                min_value=MIN_DIFF_MAX_CHARS,
                max_value=MAX_DIFF_MAX_CHARS,
            )
            rel_path = _validate_optional_file_path(resolved_workdir, file_path)
            valid_ref = _validate_git_ref(ref) if ref is not None else None

            is_repo, non_repo_msg, config_overrides = _prepare_workspace_repo(
                resolved_workdir,
                timeout_seconds=timeout_seconds,
            )
            if not is_repo:
                return non_repo_msg or "Error [command_failed]: Git diff failed."

            cmd_args: list[str] = [
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--no-color",
                f"--unified={eff_ctx}",
            ]
            if staged:
                cmd_args.append("--staged")
            if valid_ref is not None:
                cmd_args.append(valid_ref)

            target_spec = f":(literal){rel_path}" if rel_path is not None else "."
            cmd_args.extend(["--", target_spec, *_DOTENV_EXCLUDE_PATHSPECS])

            # Capture slightly above eff_max_chars in UTF-8 bytes to allow bounded redaction cleanly.
            capture_limit = min(DEFAULT_GIT_MAX_CAPTURE_BYTES, max(eff_max_chars * 4, 32 * 1024))
            rc, out_b, err_b, stream_truncated = _run_git_bytes(
                resolved_workdir,
                cmd_args,
                extra_config_args=config_overrides,
                timeout_seconds=timeout_seconds,
                max_capture_bytes=capture_limit,
            )
            if rc != 0:
                err_text = _decode_git(err_b).strip()
                if valid_ref and _is_unborn_head_error(err_text):
                    return "Repository has no commits yet (unborn HEAD); use staged=True or omit ref."
                if valid_ref and ("unknown revision" in err_text.lower() or "bad revision" in err_text.lower()):
                    return f"Error [not_found]: unknown Git ref '{valid_ref}'."
                err_clean = _sanitize_inline(err_text, max_len=240)
                return _apply_redaction(
                    f"Error [command_failed]: git diff failed ({err_clean or f'exit code {rc}'}).",
                    redact_fn,
                )

            raw_diff = _decode_git(out_b)
            filtered_diff = _filter_dotenv_diff_sections(raw_diff, resolved_workdir).strip()
            if not filtered_diff:
                if stream_truncated:
                    return (
                        "Diff output exceeded the capture limit before any viewable changes were retained."
                    )
                return "No differences found."

            redacted = _apply_redaction(filtered_diff, redact_fn)
            notice = f"\n... [diff truncated at {eff_max_chars} chars]"
            if len(redacted) > eff_max_chars:
                return _bound_text(redacted, eff_max_chars, notice=notice)
            if stream_truncated:
                return _bound_text(f"{redacted}{notice}", eff_max_chars, notice=notice)
            return redacted
        except FileNotFoundError as exc:
            return _safe_error(exc, "not_found")
        except PathSecurityError as exc:
            return _safe_error(exc, "path_security")
        except TimeoutError as exc:
            return _safe_error(exc, "timeout")
        except (TypeError, ValueError, OSError) as exc:
            return _safe_error(exc, "invalid_arguments" if isinstance(exc, ValueError) else "command_failed")

    @tool
    def git_log(
        max_count: int = DEFAULT_LOG_MAX_COUNT,
        file_path: str | None = None,
    ) -> str:
        """Inspect bounded recent Git commit history inside the active workspace."""
        try:
            eff_count = _validate_int_bound(
                max_count,
                "max_count",
                min_value=1,
                max_value=MAX_LOG_MAX_COUNT,
            )
            rel_path = _validate_optional_file_path(resolved_workdir, file_path)

            is_repo, non_repo_msg, config_overrides = _prepare_workspace_repo(
                resolved_workdir,
                timeout_seconds=timeout_seconds,
            )
            if not is_repo:
                return non_repo_msg or "Error [command_failed]: Git log failed."

            cmd_args: list[str] = [
                "log",
                f"--max-count={eff_count}",
                "--date=short",
                "--pretty=format:%h%x1f%ad%x1f%an%x1f%s%x00",
            ]
            if rel_path is not None:
                cmd_args.extend(["--", f":(literal){rel_path}", *_DOTENV_EXCLUDE_PATHSPECS])

            rc, out_b, err_b, _ = _run_git_bytes(
                resolved_workdir,
                cmd_args,
                extra_config_args=config_overrides,
                timeout_seconds=timeout_seconds,
            )
            if rc != 0:
                err_text = _decode_git(err_b).strip()
                if _is_unborn_head_error(err_text):
                    return "Repository has no commits yet."
                err_clean = _sanitize_inline(err_text, max_len=240)
                return _apply_redaction(
                    f"Error [command_failed]: git log failed ({err_clean or f'exit code {rc}'}).",
                    redact_fn,
                )

            raw_records = [rec for rec in out_b.split(b"\x00") if rec]
            if not raw_records:
                return "No commits found."

            lines: list[str] = []
            for rec_b in raw_records:
                rec = rec_b.decode("utf-8", errors="replace").lstrip("\r\n")
                parts = rec.split("\x1f", 3)
                if len(parts) < 4:
                    continue
                short_hash = _sanitize_inline(parts[0], max_len=32)
                commit_date = _sanitize_inline(parts[1], max_len=32)
                author = _sanitize_inline(parts[2], max_len=80)
                subject = _sanitize_inline(parts[3], max_len=MAX_LOG_SUBJECT_CHARS)
                lines.append(f"{short_hash} {commit_date} [{author}] {subject}")

            if not lines:
                return "No commits found."

            return _bound_text(_apply_redaction("\n".join(lines), redact_fn), MAX_LOG_OUTPUT_CHARS)
        except FileNotFoundError as exc:
            return _safe_error(exc, "not_found")
        except PathSecurityError as exc:
            return _safe_error(exc, "path_security")
        except TimeoutError as exc:
            return _safe_error(exc, "timeout")
        except (TypeError, ValueError, OSError) as exc:
            return _safe_error(exc, "invalid_arguments" if isinstance(exc, ValueError) else "command_failed")

    return [git_status, git_diff, git_log]
