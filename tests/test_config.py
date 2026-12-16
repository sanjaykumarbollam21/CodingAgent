from __future__ import annotations

from pathlib import Path

import pytest

from config import load_config


def test_load_config_requires_google_api_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("tavilyAPI", raising=False)
    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        load_config(tmp_path, load_env_file=False)


def test_load_config_rejects_blank_google_api_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "   ")

    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        load_config(tmp_path, load_env_file=False)


def test_load_config_optional_keys_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-secret")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("tavilyAPI", raising=False)
    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)

    cfg = load_config(tmp_path, load_env_file=False)

    assert cfg.google_api_key == "fake-google-secret"
    assert cfg.tavily_api_key == ""
    assert cfg.assemblyai_api_key == ""
    assert cfg.has_tavily is False
    assert cfg.has_assemblyai is False
    assert cfg.workdir == (tmp_path / "my_project").resolve()


def test_load_config_supports_tavily_standard_and_legacy_fallback(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-secret")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("tavilyAPI", "legacy-tavily-secret")

    cfg_legacy = load_config(tmp_path, load_env_file=False)
    assert cfg_legacy.tavily_api_key == "legacy-tavily-secret"
    assert cfg_legacy.has_tavily is True

    monkeypatch.setenv("TAVILY_API_KEY", "standard-tavily-secret")
    cfg_standard = load_config(tmp_path, load_env_file=False)
    assert cfg_standard.tavily_api_key == "standard-tavily-secret"


def test_load_config_loads_env_file_and_does_not_print_secrets(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("tavilyAPI", raising=False)
    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)

    google_secret = "SECRET_GOOGLE_VALUE_123"
    tavily_secret = "SECRET_TAVILY_VALUE_456"
    aai_secret = "SECRET_AAI_VALUE_789"

    (tmp_path / ".env").write_text(
        f"GOOGLE_API_KEY={google_secret}\n"
        f"TAVILY_API_KEY={tavily_secret}\n"
        f"ASSEMBLYAI_API_KEY={aai_secret}\n",
        encoding="utf-8",
    )

    cfg = load_config(tmp_path, load_env_file=True)
    captured = capsys.readouterr()
    rendered = f"{cfg!r} {cfg}"

    assert google_secret not in captured.out
    assert tavily_secret not in captured.out
    assert aai_secret not in captured.out
    assert google_secret not in rendered
    assert tavily_secret not in rendered
    assert aai_secret not in rendered
    assert cfg.has_tavily is True
    assert cfg.has_assemblyai is True
