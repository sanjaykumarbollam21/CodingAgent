from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from langchain.tools import tool

from tools.filesystem import PathSecurityError, resolve_workspace_path

DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_MAX_TIMEOUT_SECONDS = 120
DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024

_SAFE_ENV_KEYS: tuple[str, ...] = (
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "PATH",
    "TEMP",
    "TMP",
    "OS",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "LANG",
    "LC_ALL",
)

_WINDOWS_SHELL_BUILTINS: frozenset[str] = frozenset(
    {
        "assoc",
        "break",
        "call",
        "cd",
        "chdir",
        "cls",
        "color",
        "copy",
        "date",
        "del",
        "dir",
        "echo",
        "erase",
        "exit",
        "for",
        "ftype",
        "if",
        "md",
        "mkdir",
        "mklink",
        "move",
        "path",
        "pause",
        "popd",
        "prompt",
        "pushd",
        "rd",
        "rem",
        "ren",
        "rename",
        "rmdir",
        "set",
        "setlocal",
        "start",
        "time",
        "title",
        "type",
        "ver",
        "verify",
        "vol",
    }
)

_SHELL_OPERATORS: tuple[str, ...] = ("&&", "||", "|", ";", ">", "<", "&", "^", "%", "$(")


def build_restricted_env(source_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a minimal subprocess environment without application secrets."""
    env_src = source_env if source_env is not None else dict(os.environ)
    restricted: dict[str, str] = {}
    for key in _SAFE_ENV_KEYS:
        val = env_src.get(key)
        if val:
            restricted[key] = val

    py_bin_dir = str(Path(sys.executable).resolve().parent)
    existing_path = restricted.get("PATH", "")
    path_parts = [p for p in existing_path.split(os.pathsep) if p]
    if py_bin_dir not in path_parts:
        restricted["PATH"] = os.pathsep.join([py_bin_dir, *path_parts])

    restricted["PYTHONUTF8"] = "1"
    restricted["PYTHONIOENCODING"] = "utf-8"
    return restricted


def _apply_redaction(
    text: str,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Apply optional secret redaction before returning terminal output."""
    return redact_fn(text) if redact_fn is not None else text


def _normalize_commands(commands: str | list[str]) -> tuple[str, bool]:
    """Normalize str or list[str] command input into a single command string."""
    if isinstance(commands, str):
        return commands.strip(), False
    if isinstance(commands, list):
        parts = [str(c).strip() for c in commands if str(c).strip()]
        if not parts:
            return "", False
        joiner = " && " if len(parts) > 1 else ""
        return joiner.join(parts), len(parts) > 1
    return "", False


def _resolve_shell_executable() -> list[str]:
    """Return an explicit shell executable and safe non-interactive arguments."""
    if os.name == "nt":
        comspec = os.environ.get("COMSPEC") or shutil.which("cmd.exe") or r"C:\Windows\System32\cmd.exe"
        return [comspec, "/d", "/s", "/c"]
    sh = shutil.which("sh") or "/bin/sh"
    return [sh, "-c"]


def _has_unquoted_shell_operator(command_str: str) -> bool:
    """Detect shell operators that appear outside single or double quotes."""
    in_single = False
    in_double = False
    i = 0
    n = len(command_str)
    while i < n:
        ch = command_str[i]
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            for op in _SHELL_OPERATORS:
                if command_str.startswith(op, i):
                    return True
        i += 1
    return False


def _has_unbalanced_quotes(command_str: str) -> bool:
    """Return True if single or double quotes are unclosed outside matching quotes."""
    in_single = False
    in_double = False
    for ch in command_str:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
    return in_single or in_double


def _build_popen_args(command_str: str, force_shell: bool) -> tuple[str | list[str], str]:
    """Build Popen command argument and display executable name without shell=True."""
    needs_shell = force_shell or _has_unquoted_shell_operator(command_str)
    if not needs_shell:
        try:
            tokens = shlex.split(command_str, posix=(os.name != "nt"))
        except ValueError:
            tokens = []
        if tokens:
            first_raw = tokens[0].strip('"').strip("'")
            first_lower = first_raw.lower()
            if os.name == "nt" and first_lower in _WINDOWS_SHELL_BUILTINS:
                needs_shell = True
            else:
                if os.name == "nt":
                    tokens = [t.strip('"') if t.startswith('"') and t.endswith('"') else t for t in tokens]
                return tokens, tokens[0]

    shell_prefix = _resolve_shell_executable()
    if os.name == "nt":
        # Pass a single command-line string so list2cmdline does not escape inner quotes as \".
        comspec = shell_prefix[0]
        return f'"{comspec}" /d /s /c "{command_str}"', comspec
    return [*shell_prefix, command_str], shell_prefix[0]


def _read_stream_bounded(
    stream: IO[bytes] | None,
    max_bytes: int,
    out_chunks: list[bytes],
    truncated_flag: list[bool],
) -> None:
    """Read bytes from stream into out_chunks up to max_bytes, draining excess safely."""
    if stream is None:
        return
    collected = 0
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            if collected < max_bytes:
                remaining = max_bytes - collected
                if len(chunk) <= remaining:
                    out_chunks.append(chunk)
                    collected += len(chunk)
                else:
                    out_chunks.append(chunk[:remaining])
                    collected += remaining
                    truncated_flag[0] = True
            else:
                truncated_flag[0] = True
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _terminate_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate a timed-out process and its child tree safely."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        taskkill = shutil.which("taskkill")
        if taskkill:
            try:
                subprocess.run(
                    [taskkill, "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _decode_stream(chunks: list[bytes], truncated: bool, max_output_bytes: int) -> str:
    """Safely decode captured stream bytes with replacement for invalid UTF-8."""
    text = b"".join(chunks).decode("utf-8", errors="replace").replace("\r\n", "\n").rstrip("\n")
    if not text and not truncated:
        return "(empty)"
    if truncated:
        notice = f"[truncated at {max_output_bytes} bytes]"
        return f"{text}\n{notice}" if text else notice
    return text


def run_terminal_command(
    workdir: Path,
    commands: str | list[str],
    *,
    working_dir: str | None = None,
    timeout_seconds: int | None = None,
    default_timeout: int = DEFAULT_TIMEOUT_SECONDS,
    max_timeout: int = DEFAULT_MAX_TIMEOUT_SECONDS,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Execute a command inside workdir with timeout, env filtering, and output limits."""
    resolved_workdir = workdir.resolve()
    command_str, multi_command = _normalize_commands(commands)
    if not command_str:
        return _apply_redaction("Status: error\nExit code: N/A\nError: commands must not be empty.", redact_fn)
    if "\x00" in command_str:
        return _apply_redaction("Status: error\nExit code: N/A\nError: commands contain invalid NUL byte.", redact_fn)
    if "\n" in command_str or "\r" in command_str:
        return _apply_redaction(
            "Status: error\nExit code: N/A\nError: commands must not contain newline or carriage-return characters.",
            redact_fn,
        )
    if os.name == "nt" and _has_unbalanced_quotes(command_str):
        return _apply_redaction(
            "Status: error\nExit code: N/A\nError: commands contain unbalanced quotes that could alter shell parsing.",
            redact_fn,
        )

    effective_timeout = default_timeout if timeout_seconds is None else timeout_seconds
    if effective_timeout <= 0:
        return _apply_redaction("Status: error\nExit code: N/A\nError: timeout_seconds must be positive.", redact_fn)
    effective_timeout = min(effective_timeout, max_timeout)

    target_cwd = resolved_workdir
    if working_dir is not None and working_dir.strip():
        try:
            target_cwd = resolve_workspace_path(resolved_workdir, working_dir, allow_root=True)
        except PathSecurityError as exc:
            return _apply_redaction(f"Status: error\nExit code: N/A\n{exc}", redact_fn)
        if not target_cwd.exists():
            return _apply_redaction(
                f"Status: error\nExit code: N/A\nError: working directory {working_dir} does not exist.",
                redact_fn,
            )
        if not target_cwd.is_dir():
            return _apply_redaction(
                f"Status: error\nExit code: N/A\nError: working directory {working_dir} is not a directory.",
                redact_fn,
            )

    popen_args, exe_name = _build_popen_args(command_str, force_shell=multi_command)
    env = build_restricted_env()
    rel_cwd = target_cwd.relative_to(resolved_workdir).as_posix() or "."

    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0

    try:
        proc: subprocess.Popen[bytes] = subprocess.Popen(
            popen_args,
            cwd=str(target_cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            creationflags=creationflags,
        )
    except FileNotFoundError:
        return _apply_redaction(
            f"Status: launch_error\n"
            f"Exit code: N/A\n"
            f"Working directory: {rel_cwd}\n"
            f"Error: executable not found: {exe_name}",
            redact_fn,
        )
    except OSError as exc:
        return _apply_redaction(
            f"Status: launch_error\n"
            f"Exit code: N/A\n"
            f"Working directory: {rel_cwd}\n"
            f"Error: failed to start process: {exc}",
            redact_fn,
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
        exit_code: int | None = proc.wait(timeout=effective_timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_tree(proc)
        exit_code = proc.poll()

    t_out.join(timeout=2)
    t_err.join(timeout=2)

    stdout_text = _decode_stream(stdout_chunks, stdout_truncated[0], max_output_bytes)
    stderr_text = _decode_stream(stderr_chunks, stderr_truncated[0], max_output_bytes)

    if timed_out:
        status = "timeout"
        exit_str = str(exit_code) if exit_code is not None else "N/A"
        return _apply_redaction(
            f"Status: {status}\n"
            f"Exit code: {exit_str}\n"
            f"Working directory: {rel_cwd}\n"
            f"Error: command timed out after {effective_timeout}s and was terminated.\n"
            f"Stdout:\n{stdout_text}\n"
            f"Stderr:\n{stderr_text}",
            redact_fn,
        )

    status = "success" if exit_code == 0 else "failed"
    return _apply_redaction(
        f"Status: {status}\n"
        f"Exit code: {exit_code}\n"
        f"Working directory: {rel_cwd}\n"
        f"Stdout:\n{stdout_text}\n"
        f"Stderr:\n{stderr_text}",
        redact_fn,
    )


def create_terminal_tool(
    workdir: Path,
    *,
    default_timeout: int = DEFAULT_TIMEOUT_SECONDS,
    max_timeout: int = DEFAULT_MAX_TIMEOUT_SECONDS,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    redact_fn: Callable[[str], str] | None = None,
):
    """Create a workspace-rooted terminal execution tool preserving the 'terminal' name."""
    resolved_workdir = workdir.resolve()

    @tool("terminal")
    def terminal(
        commands: str | list[str],
        working_dir: str | None = None,
        timeout_seconds: int | None = None,
    ) -> str:
        """Run shell or executable commands inside the project workspace.

        Note: This executes locally on the host OS (not a security sandbox).
        Requires human approval before execution.
        """
        return run_terminal_command(
            resolved_workdir,
            commands,
            working_dir=working_dir,
            timeout_seconds=timeout_seconds,
            default_timeout=default_timeout,
            max_timeout=max_timeout,
            max_output_bytes=max_output_bytes,
            redact_fn=redact_fn,
        )

    return terminal
