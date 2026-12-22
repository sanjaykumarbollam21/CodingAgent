from __future__ import annotations

from pathlib import Path

import pytest

from config import (
    compute_workspace_id,
    generate_default_thread_id,
    load_config,
    validate_thread_id,
    validate_workspace_path,
)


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


def test_validate_workspace_path_accepts_canonical_and_rejects_unsafe_paths(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "sample_repo"
    sub = repo / "nested"
    sub.mkdir(parents=True)

    # Relative dot-dot segments resolve to canonical absolute path
    non_canonical = sub / ".." / "nested"
    resolved = validate_workspace_path(str(non_canonical))
    assert resolved == sub.resolve()
    assert resolved.is_absolute()

    # Empty, NUL, missing, regular file, root, and protected .env* paths are rejected
    regular_file = repo / "file.txt"
    regular_file.write_text("hi\n", encoding="utf-8")
    dotenv_dir = repo / ".env.local"
    dotenv_dir.mkdir()

    for bad_type in (123, None):
        with pytest.raises(TypeError):
            validate_workspace_path(bad_type)  # type: ignore[arg-type]

    for bad in (
        "",
        "   ",
        f"{repo}\x00bad",
        str(tmp_path / "does_not_exist"),
        str(regular_file),
        str(Path(repo.anchor)),
        str(dotenv_dir),
    ):
        with pytest.raises(ValueError):
            validate_workspace_path(bad)

    # Dangling symlink rejected if platform permits symlink creation
    broken_link = tmp_path / "broken_ws_link"
    try:
        broken_link.symlink_to(tmp_path / "missing_target", target_is_directory=True)
    except OSError:
        pass
    else:
        with pytest.raises(ValueError, match="broken symlink"):
            validate_workspace_path(broken_link)

    # Inaccessible directory rejected cleanly
    import config as cfg_mod

    monkeypatch.setattr(
        cfg_mod.os,
        "scandir",
        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("denied")),
    )
    with pytest.raises(ValueError, match="not accessible"):
        validate_workspace_path(repo)


def test_load_config_explicit_workdir_validation_rejects_missing_without_fallback(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-secret")
    missing = tmp_path / "missing_repo"
    with pytest.raises(ValueError, match="does not exist"):
        load_config(
            tmp_path,
            load_env_file=False,
            workdir=missing,
            validate_explicit_workdir=True,
        )
    assert not (tmp_path / "my_project").exists()
    assert not missing.exists()


def test_validate_thread_id_and_generate_default_thread_id() -> None:
    for good in ("1", "feature-auth", "bug_42/part:1.0"):
        assert validate_thread_id(good) == good

    for bad_type in (123, None):
        with pytest.raises(TypeError):
            validate_workspace_path(bad_type)  # type: ignore[arg-type]

    for bad in (
        "",
        "   ",
        " lead",
        "trail ",
        "has space",
        "bad\nline",
        "-leading-dash",
        "../escape",
        "[red]markup[/red]",
        "a" * 129,
    ):
        with pytest.raises(ValueError):
            validate_thread_id(bad)

    for bad_type in (123, None):
        with pytest.raises(TypeError):
            validate_thread_id(bad_type)

    t1 = generate_default_thread_id()
    t2 = generate_default_thread_id()
    assert t1 != t2
    assert validate_thread_id(t1) == t1
    assert validate_thread_id(t2) == t2


def test_validate_workspace_path_dotenv_symlink_allowed_dotdirs_and_windows_fallback(
    tmp_path: Path, monkeypatch
) -> None:
    import os

    real_dir = tmp_path / "legit_target"
    real_dir.mkdir()

    # Allowed dot-prefixed directories must still be accepted.
    for allowed_name in (".environment", ".envrc", ".env_dir"):
        allowed_dir = tmp_path / allowed_name
        allowed_dir.mkdir()
        assert validate_workspace_path(allowed_dir) == allowed_dir.resolve()

    # Symlinks named .env or .env.* resolving to an ordinary directory must be rejected.
    for dotenv_link_name in (".env", ".env.staging"):
        dotenv_link = tmp_path / dotenv_link_name
        try:
            dotenv_link.symlink_to(real_dir, target_is_directory=True)
        except OSError:
            pass
        else:
            with pytest.raises(ValueError, match="protected .env"):
                validate_workspace_path(dotenv_link)

    # Windows system-directory fallback remains active even when SYSTEMROOT/WINDIR are missing.
    if os.name == "nt":
        win_dir = Path("C:\\Windows")
        if win_dir.is_dir():
            monkeypatch.delenv("SYSTEMROOT", raising=False)
            monkeypatch.delenv("WINDIR", raising=False)
            with pytest.raises(ValueError, match="system directory"):
                validate_workspace_path(win_dir)

    # compute_workspace_id is deterministic, SHA-256 prefixed, and hides raw path.
    ws_id_1 = compute_workspace_id(real_dir)
    ws_id_2 = compute_workspace_id(str(real_dir))
    assert ws_id_1 == ws_id_2
    assert ws_id_1.startswith("ws-") and len(ws_id_1) == 19
    assert str(real_dir) not in ws_id_1
    assert real_dir.name not in ws_id_1


def test_load_config_byok_conditional_provider_validation(tmp_path: Path, monkeypatch) -> None:
    for key in (
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "SKYRE_PROVIDER",
        "SKYRE_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)

    # 1. Default Gemini requires only GOOGLE_API_KEY; external provider keys remain optional
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyGeminiOnlyKey1234567890")
    cfg_gemini = load_config(tmp_path, load_env_file=False)
    assert cfg_gemini.provider == "gemini"
    assert cfg_gemini.model_name == "google_genai:gemini-3.5-flash-lite"
    assert cfg_gemini.api_key_for_provider() == "AIzaSyGeminiOnlyKey1234567890"
    assert "AIzaSyGeminiOnlyKey1234567890" not in repr(cfg_gemini)

    # 2. Selecting external providers works without GOOGLE_API_KEY
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test-1234567890")
    cfg_openai = load_config(tmp_path, load_env_file=False, provider="openai")
    assert cfg_openai.provider == "openai"
    assert cfg_openai.api_key_for_provider() == "sk-openai-test-1234567890"
    assert "sk-openai-test-1234567890" not in repr(cfg_openai)

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-1234567890")
    cfg_or = load_config(tmp_path, load_env_file=False, provider="openrouter", model_name="meta-llama/llama-3.3-70b")
    assert cfg_or.provider == "openrouter"
    assert cfg_or.model_name == "meta-llama/llama-3.3-70b"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-1234567890")
    cfg_ant = load_config(tmp_path, load_env_file=False, provider="anthropic")
    assert cfg_ant.provider == "anthropic"

    # 3. Missing key for selected external provider raises clear ValueError
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY is missing"):
        load_config(tmp_path, load_env_file=False, provider="openai")

    with pytest.raises(ValueError, match="Unsupported provider"):
        load_config(tmp_path, load_env_file=False, provider="unknown_llm")


def test_conftest_allows_collection_without_google_api_key_and_preserves_existing() -> None:
    import os
    import subprocess
    import sys

    root_dir = Path(__file__).resolve().parent.parent

    # 1. Without GOOGLE_API_KEY (and without .env loading), importing tests.conftest
    #    supplies a placeholder key so importing skyre succeeds without real credentials.
    env_no_key = os.environ.copy()
    env_no_key.pop("GOOGLE_API_KEY", None)
    env_no_key.pop("SKYRE_PROVIDER", None)
    env_no_key.pop("SKYRE_MODEL", None)
    proc_import = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, dotenv; "
                "dotenv.load_dotenv = lambda *_a, **_kw: False; "
                "import tests.conftest; "
                "assert os.environ.get('GOOGLE_API_KEY') == 'test-ci-placeholder-google-api-key'; "
                "import skyre; "
                "assert skyre.CONFIG.provider == 'gemini'"
            ),
        ],
        cwd=str(root_dir),
        env=env_no_key,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_import.returncode == 0, proc_import.stderr

    # 2. Existing GOOGLE_API_KEY is preserved by tests.conftest
    env_with_key = env_no_key.copy()
    env_with_key["GOOGLE_API_KEY"] = "existing-user-key"
    proc_keep = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, tests.conftest; "
                "assert os.environ.get('GOOGLE_API_KEY') == 'existing-user-key'"
            ),
        ],
        cwd=str(root_dir),
        env=env_with_key,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc_keep.returncode == 0, proc_keep.stderr

    # 3. Collection of the three skyre-importing test modules succeeds without GOOGLE_API_KEY
    proc_collect = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "tests/test_api.py",
            "tests/test_e2e_workflows.py",
            "tests/test_multi_file_changes.py",
        ],
        cwd=str(root_dir),
        env=env_no_key,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_collect.returncode == 0, proc_collect.stdout + proc_collect.stderr
