from __future__ import annotations

import hashlib
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent.providers import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_PROVIDER,
    ProviderId,
    normalize_provider,
    resolve_provider_and_model,
    validate_provider_api_key,
)

DEFAULT_MODEL = DEFAULT_GEMINI_MODEL
MAX_THREAD_ID_CHARS = 128
_THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


def _is_protected_dotenv_component(name: str) -> bool:
    cleaned = name.strip().rstrip(". ").casefold()
    return cleaned == ".env" or cleaned.startswith(".env.")


def _unsafe_system_dirs() -> tuple[Path, ...]:
    if os.name != "nt":
        return (Path("/"), Path("/etc"), Path("/usr"), Path("/bin"), Path("/sbin"), Path("/proc"), Path("/sys"))
    candidates: list[Path] = []
    for env_key in ("SYSTEMROOT", "WINDIR"):
        raw = (os.environ.get(env_key) or "").strip()
        if raw:
            try:
                sys_root = Path(raw).resolve(strict=False)
                candidates.append(sys_root)
                candidates.append(sys_root / "System32")
            except OSError:
                pass
    if not candidates:
        sys_drive = (os.environ.get("SystemDrive") or "C:").strip() or "C:"
        if not sys_drive.endswith(":"):
            sys_drive = "C:"
        fallback_root = Path(f"{sys_drive}\\Windows").resolve(strict=False)
        candidates.append(fallback_root)
        candidates.append(fallback_root / "System32")
    return tuple(candidates)


def compute_workspace_id(workdir: Path | str) -> str:
    """Derive a stable, non-disclosing SHA-256 workspace identity from the canonical path."""
    resolved = Path(workdir).resolve()
    normalized = str(resolved).casefold() if os.name == "nt" else str(resolved)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"ws-{digest[:16]}"


def _is_reparse_link(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction()) if callable(is_junction) else False


def validate_workspace_path(raw_workdir: str | Path) -> Path:
    """Validate and canonically resolve an explicitly requested workspace directory."""
    if isinstance(raw_workdir, Path):
        raw_text = str(raw_workdir)
    elif isinstance(raw_workdir, str):
        raw_text = raw_workdir
    else:
        raise TypeError("Workspace path must be a non-empty string or Path.")

    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("Workspace path must not be empty.")
    if "\x00" in cleaned:
        raise ValueError("Workspace path contains an invalid NUL byte.")

    candidate = Path(cleaned).expanduser()
    if any(_is_protected_dotenv_component(part) for part in candidate.parts):
        raise ValueError(f"Refusing to use protected .env path as workspace: '{cleaned}'.")

    try:
        is_reparse = _is_reparse_link(candidate)
        lstat_res = candidate.lstat() if is_reparse or candidate.exists() else None
    except OSError as exc:
        raise ValueError(f"Workspace path '{cleaned}' is not accessible: {exc}") from exc

    if is_reparse and not candidate.exists():
        raise ValueError(f"Workspace path '{cleaned}' is a broken symlink.")
    if lstat_res is None or not candidate.exists():
        raise ValueError(f"Workspace directory does not exist: '{cleaned}'.")
    if not candidate.is_dir():
        raise ValueError(f"Workspace path is not a directory: '{cleaned}'.")

    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Workspace path '{cleaned}' could not be resolved: {exc}") from exc

    if not resolved.is_dir():
        raise ValueError(f"Resolved workspace path is not a directory: '{resolved}'.")

    # Refuse filesystem/drive roots (e.g. 'C:\\' or '/') and protected .env* paths.
    if resolved == resolved.parent:
        raise ValueError(f"Refusing to use filesystem root as workspace: '{resolved}'.")
    if any(_is_protected_dotenv_component(part) for part in resolved.parts):
        raise ValueError(f"Refusing to use protected .env path as workspace: '{resolved}'.")

    for sys_dir in _unsafe_system_dirs():
        try:
            if resolved == sys_dir or (sys_dir != sys_dir.parent and resolved.is_relative_to(sys_dir)):
                raise ValueError(f"Refusing to use system directory as workspace: '{resolved}'.")
        except ValueError as exc:
            if "Refusing to use system directory" in str(exc):
                raise

    # Verify directory is readable/listable before starting the agent.
    try:
        with os.scandir(resolved) as it:
            next(it, None)
    except OSError as exc:
        raise ValueError(f"Workspace directory is not accessible ('{resolved}'): {exc}") from exc

    return resolved


def validate_thread_id(raw_thread_id: Any) -> str:
    """Validate an explicit thread identifier without silently accepting blank or malformed IDs."""
    if not isinstance(raw_thread_id, str):
        raise TypeError("Thread ID must be a non-empty string.")
    if raw_thread_id != raw_thread_id.strip():
        cleaned = raw_thread_id.strip()
        if not cleaned:
            raise ValueError("Thread ID must not be blank.")
        raise ValueError("Thread ID must not have leading or trailing whitespace.")
    cleaned = raw_thread_id
    if not cleaned:
        raise ValueError("Thread ID must not be empty.")
    if len(cleaned) > MAX_THREAD_ID_CHARS:
        raise ValueError(f"Thread ID exceeds maximum length of {MAX_THREAD_ID_CHARS} characters.")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in cleaned):
        raise ValueError("Thread ID must not contain whitespace or control characters.")
    if ".." in cleaned:
        raise ValueError("Thread ID must not contain '..'.")
    if not _THREAD_ID_PATTERN.fullmatch(cleaned):
        raise ValueError(
            "Thread ID contains unsupported characters. Use letters, digits, '.', '_', ':', '/', or '-' starting with a letter or digit."
        )
    return cleaned


def generate_default_thread_id() -> str:
    """Generate a safe, collision-resistant default thread ID for a new session."""
    return f"session-{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime configuration without exposing secret values in repr/logs."""

    base_dir: Path
    workdir: Path
    provider: ProviderId = DEFAULT_PROVIDER
    model_name: str = DEFAULT_MODEL
    google_api_key: str = field(repr=False, default="")
    openrouter_api_key: str = field(repr=False, default="")
    openai_api_key: str = field(repr=False, default="")
    anthropic_api_key: str = field(repr=False, default="")
    tavily_api_key: str = field(repr=False, default="")
    assemblyai_api_key: str = field(repr=False, default="")

    @property
    def has_tavily(self) -> bool:
        return bool(self.tavily_api_key)

    @property
    def has_assemblyai(self) -> bool:
        return bool(self.assemblyai_api_key)

    def api_key_for_provider(self, provider: str | None = None) -> str:
        canonical = normalize_provider(provider if provider is not None else self.provider)
        key_map: dict[ProviderId, str] = {
            "gemini": self.google_api_key,
            "openrouter": self.openrouter_api_key,
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
        }
        return key_map[canonical]

    def configured_secrets(self) -> tuple[str, ...]:
        return tuple(
            secret
            for secret in (
                self.google_api_key,
                self.openrouter_api_key,
                self.openai_api_key,
                self.anthropic_api_key,
                self.tavily_api_key,
                self.assemblyai_api_key,
            )
            if secret
        )


def load_config(
    base_dir: Path | None = None,
    *,
    load_env_file: bool = True,
    workdir: str | Path | None = None,
    validate_explicit_workdir: bool = False,
    provider: str | None = None,
    model_name: str | None = None,
) -> AppConfig:
    """Load and validate environment configuration from .env and process env."""
    resolved_base = (base_dir or Path(__file__).resolve().parent).resolve()
    env_path = resolved_base / ".env"

    if load_env_file and env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=False)

    resolved_provider, resolved_model = resolve_provider_and_model(
        provider if provider is not None else os.getenv("SKYRE_PROVIDER"),
        model_name if model_name is not None else os.getenv("SKYRE_MODEL"),
    )

    google_api_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
    openrouter_api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    openai_api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    anthropic_api_key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()

    key_by_provider: dict[ProviderId, str] = {
        "gemini": google_api_key,
        "openrouter": openrouter_api_key,
        "openai": openai_api_key,
        "anthropic": anthropic_api_key,
    }
    validate_provider_api_key(resolved_provider, key_by_provider[resolved_provider])

    # Prefer standard TAVILY_API_KEY while preserving backward compatibility with tavilyAPI.
    tavily_api_key = (
        os.getenv("TAVILY_API_KEY") or os.getenv("tavilyAPI") or ""
    ).strip()
    assemblyai_api_key = (os.getenv("ASSEMBLYAI_API_KEY") or "").strip()

    if workdir is not None:
        resolved_workdir = (
            validate_workspace_path(workdir)
            if validate_explicit_workdir
            else Path(workdir).resolve()
        )
    else:
        resolved_workdir = (resolved_base / "my_project").resolve()

    return AppConfig(
        base_dir=resolved_base,
        workdir=resolved_workdir,
        provider=resolved_provider,
        model_name=resolved_model,
        google_api_key=google_api_key,
        openrouter_api_key=openrouter_api_key,
        openai_api_key=openai_api_key,
        anthropic_api_key=anthropic_api_key,
        tavily_api_key=tavily_api_key,
        assemblyai_api_key=assemblyai_api_key,
    )
