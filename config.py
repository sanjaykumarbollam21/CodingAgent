from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MODEL = "google_genai:gemini-3.5-flash-lite"


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime configuration without exposing secret values in repr/logs."""

    base_dir: Path
    workdir: Path
    model_name: str = DEFAULT_MODEL
    google_api_key: str = field(repr=False, default="")
    tavily_api_key: str = field(repr=False, default="")
    assemblyai_api_key: str = field(repr=False, default="")

    @property
    def has_tavily(self) -> bool:
        return bool(self.tavily_api_key)

    @property
    def has_assemblyai(self) -> bool:
        return bool(self.assemblyai_api_key)


def load_config(
    base_dir: Path | None = None,
    *,
    load_env_file: bool = True,
    workdir: Path | None = None,
) -> AppConfig:
    """Load and validate environment configuration from .env and process env."""
    resolved_base = (base_dir or Path(__file__).resolve().parent).resolve()
    env_path = resolved_base / ".env"

    if load_env_file and env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=False)

    google_api_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
    if not google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Set GOOGLE_API_KEY in .env or your "
            "environment (see .env.example)."
        )

    # Prefer standard TAVILY_API_KEY while preserving backward compatibility with tavilyAPI.
    tavily_api_key = (
        os.getenv("TAVILY_API_KEY") or os.getenv("tavilyAPI") or ""
    ).strip()
    assemblyai_api_key = (os.getenv("ASSEMBLYAI_API_KEY") or "").strip()

    resolved_workdir = (workdir or (resolved_base / "my_project")).resolve()

    return AppConfig(
        base_dir=resolved_base,
        workdir=resolved_workdir,
        google_api_key=google_api_key,
        tavily_api_key=tavily_api_key,
        assemblyai_api_key=assemblyai_api_key,
    )
