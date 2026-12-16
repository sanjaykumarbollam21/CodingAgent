from __future__ import annotations

from pathlib import Path

from setup_workspace import STARTER_FILES, initialize_workspace


def test_initialize_workspace_creates_directory_and_starter_files(tmp_path: Path) -> None:
    workdir = tmp_path / "new_workspace"
    assert not workdir.exists()

    created = initialize_workspace(workdir)

    assert workdir.is_dir()
    assert len(created) == len(STARTER_FILES)
    for rel_path, expected_content in STARTER_FILES.items():
        target = workdir / rel_path
        assert target.is_file()
        assert target.read_text(encoding="utf-8") == expected_content
    assert not (workdir / "MEMORY.md").exists()


def test_initialize_workspace_does_not_overwrite_existing_files(tmp_path: Path) -> None:
    workdir = tmp_path / "my_project"
    initialize_workspace(workdir)

    custom_add = "a = 2\nb = 3\nprint('Sum:', a + b)\n"
    custom_hello = 'print("Custom hello")\n'
    custom_calc = "def add(a, b):\n    return int(a) + int(b)\n"
    custom_claude = "# Project rules\n- Use Python 3.\n- Always write tests.\n"

    (workdir / "add.py").write_text(custom_add, encoding="utf-8")
    (workdir / "hello.py").write_text(custom_hello, encoding="utf-8")
    (workdir / "utils" / "calculator.py").write_text(custom_calc, encoding="utf-8")
    (workdir / "CLAUDE.md").write_text(custom_claude, encoding="utf-8")

    created = initialize_workspace(workdir)

    assert created == []
    assert (workdir / "add.py").read_text(encoding="utf-8") == custom_add
    assert (workdir / "hello.py").read_text(encoding="utf-8") == custom_hello
    assert (workdir / "utils" / "calculator.py").read_text(encoding="utf-8") == custom_calc
    assert (workdir / "CLAUDE.md").read_text(encoding="utf-8") == custom_claude


def test_initialize_workspace_creates_only_missing_starter_files(tmp_path: Path) -> None:
    workdir = tmp_path / "my_project"
    workdir.mkdir()
    (workdir / "hello.py").write_text("# modified by user\n", encoding="utf-8")

    created = initialize_workspace(workdir)

    created_names = {p.relative_to(workdir).as_posix() for p in created}
    assert created_names == {"add.py", "utils/calculator.py", "CLAUDE.md"}
    assert (workdir / "hello.py").read_text(encoding="utf-8") == "# modified by user\n"


def test_claude_md_preserved_when_coding_agent_restarts(tmp_path: Path, monkeypatch) -> None:
    workdir = tmp_path / "my_project"
    initialize_workspace(workdir)
    custom_rules = "# Project rules\n- Custom rule preserved across restarts.\n"
    (workdir / "CLAUDE.md").write_text(custom_rules, encoding="utf-8")

    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("tavilyAPI", raising=False)
    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)

    # Verify initialize_workspace + prompt reading preserve CLAUDE.md
    initialize_workspace(workdir)
    assert (workdir / "CLAUDE.md").read_text(encoding="utf-8") == custom_rules


def test_coding_agent_startup_preserves_files_and_handles_missing_optional_keys(
    tmp_path: Path, monkeypatch
) -> None:
    import importlib
    from unittest.mock import MagicMock

    import config as cfg_mod
    import langchain.chat_models as lcm

    workdir = tmp_path / "my_project"
    initialize_workspace(workdir)
    modified_add = "a = 2\nb = 3\nprint('Sum:', a + b)\n"
    modified_claude = "# Project rules\n- Keep custom rule.\n"
    (workdir / "add.py").write_text(modified_add, encoding="utf-8")
    (workdir / "CLAUDE.md").write_text(modified_claude, encoding="utf-8")

    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=workdir,
        google_api_key="test-google-key",
        tavily_api_key="",
        assemblyai_api_key="",
    )
    monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: fake_cfg)
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: MagicMock())

    orig_cwd = Path.cwd()
    try:
        import CodingAgent

        importlib.reload(CodingAgent)
        assert (workdir / "add.py").read_text(encoding="utf-8") == modified_add
        assert (workdir / "CLAUDE.md").read_text(encoding="utf-8") == modified_claude
        assert CodingAgent.web_search is None
        assert "tavily_search" not in [t.name for t in CodingAgent.TOOLS]
        assert CodingAgent.aai.settings.api_key == ""
    finally:
        import os

        os.chdir(orig_cwd)
