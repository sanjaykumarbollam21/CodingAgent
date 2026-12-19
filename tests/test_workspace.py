from __future__ import annotations

from pathlib import Path

import pytest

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

    import langchain.chat_models as lcm

    import config as cfg_mod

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


def _setup_workspace_agent(
    tmp_path: Path,
    monkeypatch,
    side_effect,
    *,
    default_workdir: Path | None = None,
):
    import importlib
    from unittest.mock import MagicMock

    import langchain.chat_models as lcm

    import config as cfg_mod

    wd = default_workdir or (tmp_path / "my_project")
    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=wd,
        google_api_key="AIzaSyFakeWorkspaceSecretKey123456",
        tavily_api_key="",
        assemblyai_api_key="",
    )
    monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: fake_cfg)

    fake_model = MagicMock()
    bound_model = MagicMock()
    bound_model.invoke.side_effect = side_effect
    fake_model.bind_tools.return_value = bound_model
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)

    import CodingAgent

    importlib.reload(CodingAgent)
    CodingAgent.CURRENT_LANGUAGE = "en"
    CodingAgent.PERMISSION_STORE.clear()
    CodingAgent.RUNTIME_TRACE_STORE.clear()
    return CodingAgent, bound_model


def test_import_does_not_change_cwd_and_explicit_empty_dir_stays_clean(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    agent, _ = _setup_workspace_agent(tmp_path, monkeypatch, [])
    # Importing/reloading CodingAgent must not mutate the caller's process CWD.
    assert Path.cwd() == orig_cwd

    empty_repo = tmp_path / "empty_existing_repo"
    empty_repo.mkdir()
    resolved = agent.configure_workspace(empty_repo)
    assert resolved == empty_repo.resolve()
    assert agent.WORKDIR == empty_repo.resolve()
    assert Path.cwd() == orig_cwd
    # No starter files created in an explicitly selected directory.
    assert list(empty_repo.iterdir()) == []

    overview = agent.project_overview.invoke({"path": "/"})
    assert "0 file(s)" in overview
    assert agent.glob_search.invoke({"pattern": "**/*"}) == "No files found."


def test_explicit_nonempty_repo_binds_all_tools_hitl_clear_and_security(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import sys

    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.types import Command

    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")

    repo = tmp_path / "real_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "mod.py").write_text(
        "def greet(name: str) -> str:\n    return f'hi {name}'\n",
        encoding="utf-8",
    )
    (repo / "CLAUDE.md").write_text("# Repo Rules\n- Keep existing style.\n", encoding="utf-8")
    (repo / ".env").write_text("DB_PASS=supersecret999\n", encoding="utf-8")
    (repo / ".env.local").write_text("API_TOKEN=localtok999\n", encoding="utf-8")

    # External symlink inside repo must still be rejected
    ext_link = repo / "ext_link.txt"
    try:
        ext_link.symlink_to(outside_file)
        has_symlink = True
    except OSError:
        has_symlink = False

    seen_prompts: list[str] = []

    def fake_model_invoke(messages):
        seen_prompts.append(str(messages[0].content))
        idx = len(seen_prompts)
        if idx == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "edit_file",
                        "args": {
                            "file_path": "pkg/mod.py",
                            "old_text": "return f'hi {name}'",
                            "new_text": "return f'hello {name}'",
                        },
                        "id": "edit_repo_1",
                    }
                ],
            )
        return AIMessage(content="Updated pkg/mod.py.")

    agent, _ = _setup_workspace_agent(tmp_path, monkeypatch, fake_model_invoke)
    agent.configure_workspace(repo)

    # Starter files must NEVER be injected into an existing user repository.
    for starter in ("hello.py", "add.py", "utils/calculator.py"):
        assert not (repo / starter).exists()
    assert "- Keep existing style." in (repo / "CLAUDE.md").read_text(encoding="utf-8")

    # Filesystem, analysis, and terminal tools are all bound to `repo`.
    assert "greet" in agent.read_file.invoke({"file_path": "pkg/mod.py"})
    assert "pkg/mod.py" in agent.glob_search.invoke({"pattern": "**/*.py"})
    assert "greet" in agent.grep_search.invoke({"pattern": "def greet"})
    assert "def greet" in agent.python_outline.invoke({"file_path": "pkg/mod.py"})
    ov = agent.project_overview.invoke({"path": "/"})
    assert "pkg/" in ov and "mod.py" in ov and ".env" not in ov

    term_out = agent.shell.invoke(
        {"commands": f'"{sys.executable}" -c "import os; print(os.getcwd())"'}
    )
    assert str(repo.resolve()) in term_out

    # .env*, traversal, and symlink protections remain active in explicit workspace.
    assert "Error" in agent.read_file.invoke({"file_path": ".env"})
    assert "Error" in agent.read_file.invoke({"file_path": ".env.local"})
    assert "Error" in agent.read_file.invoke({"file_path": "../outside_secret.txt"})
    if has_symlink:
        assert "Error" in agent.read_file.invoke({"file_path": "ext_link.txt"})

    # HITL approval preview, stale-file protection, and edit work cleanly in explicit repo.
    cfg_main = agent.build_run_config(thread_id="repo-main")
    agent.build_run_config(thread_id="repo-other")
    paused = agent.claude_code.invoke({"messages": [HumanMessage(content="update greet")]}, cfg_main)
    assert "__interrupt__" in paused
    intr = paused["__interrupt__"][0].value
    assert "hello {name}" in intr[0]["preview"]
    assert "Keep existing style." in seen_prompts[0]

    resumed = agent.claude_code.invoke(Command(resume=["yes"]), cfg_main)
    assert resumed["messages"][-1].content == "Updated pkg/mod.py."
    assert "hello {name}" in (repo / "pkg" / "mod.py").read_text(encoding="utf-8")

    # `/clear` on repo-main affects only repo-main, not repo-other.
    agent.PERMISSION_STORE.allow(
        "repo-other",
        agent.permission_key({"name": "write_file", "args": {"file_path": "x.txt", "text": "1"}}),
    )
    agent.clear_conversation("repo-main")
    assert agent.get_thread_trace(cfg_main) == []
    assert len(agent.PERMISSION_STORE.allowed_for("repo-other")) == 1


def test_workspace_switch_isolates_checkpoints_approvals_and_traces(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.types import Command

    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()
    (repo_a / "only_a.txt").write_text("alpha\n", encoding="utf-8")
    (repo_b / "only_b.txt").write_text("beta\n", encoding="utf-8")

    agent, _ = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"file_path": "created_a.txt", "text": "a1"},
                        "id": "wa_1",
                    }
                ],
            ),
            AIMessage(content="A done"),
            AIMessage(content="B done"),
        ],
    )

    agent.configure_workspace(repo_a)
    cfg = agent.build_run_config(thread_id="shared-name")
    paused = agent.claude_code.invoke({"messages": [HumanMessage(content="write a")]}, cfg)
    assert "__interrupt__" in paused
    agent.claude_code.invoke(Command(resume=["always"]), cfg)
    assert len(agent.PERMISSION_STORE.allowed_for("shared-name")) == 1
    assert len(agent.get_thread_trace(cfg)) > 0

    # Switching to repo_b must fail closed on repo_a's config and isolate same thread name in repo_b.
    agent.configure_workspace(repo_b)
    assert agent.WORKDIR == repo_b.resolve()
    assert agent.PERMISSION_STORE.allowed_for("shared-name") == set()
    with pytest.raises(agent.WorkspaceIsolationError):
        agent.get_thread_trace(cfg)

    cfg_b = agent.build_run_config(thread_id="shared-name")
    assert agent.get_thread_trace(cfg_b) == []
    assert "beta" in agent.read_file.invoke({"file_path": "only_b.txt"})
    assert "Error" in agent.read_file.invoke({"file_path": "only_a.txt"})
    assert [p.name for p in repo_b.iterdir()] == ["only_b.txt"]

    # Running same thread name in repo_b starts cleanly with no prior approvals or checkpoints.
    res_b = agent.claude_code.invoke({"messages": [HumanMessage(content="hello b")]}, cfg_b)
    assert len(res_b["messages"]) == 2


def test_cli_arguments_parsing_and_subprocess_validation(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    import subprocess
    import sys

    from langchain_core.messages import AIMessage

    repo = tmp_path / "cli_repo"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")

    agent, bound_model = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [AIMessage(content="unused")],
    )

    # parse_cli_args defaults and explicit values
    wd_none, tid_default = agent.parse_cli_args([])
    assert wd_none is None
    assert tid_default.startswith("session-")

    wd_parsed, tid_parsed = agent.parse_cli_args(["--workdir", str(repo), "--thread", "my-thread_1"])
    assert wd_parsed == repo.resolve()
    assert tid_parsed == "my-thread_1"

    # Invalid --workdir / --thread rejected cleanly
    for bad_argv in (
        ["--workdir", str(tmp_path / "missing_ws")],
        ["--workdir", "   "],
        ["--thread", "   "],
        ["--thread", "bad thread"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            agent.parse_cli_args(bad_argv)
        assert exc_info.value.code == 2
        capsys.readouterr()

    # main() binds --workdir + --thread and preserves zero starter files
    inputs = iter(["/status", "/exit"])
    monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))
    capsys.readouterr()
    rc = agent.main(["--workdir", str(repo), "--thread", "cli-explicit-1"])
    assert rc == 0
    out = capsys.readouterr().out
    unwrapped = "".join(line.strip("│ ") for line in out.splitlines())
    assert agent.WORKDIR == repo.resolve()
    assert str(repo.resolve()) in unwrapped
    assert "cli-explicit-1" in out
    assert bound_model.invoke.call_count == 0
    assert [p.name for p in repo.iterdir()] == ["app.py"]

    # Subprocess --help works even without GOOGLE_API_KEY and invalid --workdir fails before agent startup.
    coding_agent_py = Path(__file__).resolve().parent.parent / "CodingAgent.py"
    clean_env = {"PATH": "", "SYSTEMROOT": r"C:\Windows", "COMSPEC": r"C:\Windows\System32\cmd.exe"}
    help_proc = subprocess.run(
        [sys.executable, str(coding_agent_py), "--help"],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--workdir" in help_proc.stdout and "--thread" in help_proc.stdout

    bad_proc = subprocess.run(
        [sys.executable, str(coding_agent_py), "--workdir", str(tmp_path / "nope")],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert bad_proc.returncode == 2
    assert "does not exist" in bad_proc.stderr

    # Verify in-process agent.main() also rejects invalid --workdir without falling back to my_project.
    import shutil

    if (tmp_path / "my_project").exists():
        shutil.rmtree(tmp_path / "my_project")
    with pytest.raises(SystemExit) as bad_main_exc:
        agent.main(["--workdir", str(tmp_path / "nope")])
    assert bad_main_exc.value.code == 2
    assert not (tmp_path / "my_project").exists()


def test_build_run_config_validates_thread_ids_and_includes_workspace_id(
    tmp_path: Path,
    monkeypatch,
) -> None:
    agent, _ = _setup_workspace_agent(tmp_path, monkeypatch, [])
    repo = tmp_path / "cfg_repo"
    repo.mkdir()
    agent.configure_workspace(repo)

    cfg = agent.build_run_config(thread_id="valid-thread_1", recursion_limit=42)
    assert cfg["configurable"]["thread_id"] == "valid-thread_1"
    assert cfg["configurable"]["workspace_id"] == agent.WORKSPACE_ID
    assert cfg["recursion_limit"] == 42

    for bad_tid in ("", "   ", " bad", "bad id", "../escape", "-dash", "x" * 129, "a\nb"):
        with pytest.raises(ValueError):
            agent.build_run_config(thread_id=bad_tid)


def test_stale_graph_hitl_resume_and_cross_workspace_config_fail_closed(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.types import Command

    repo_a = tmp_path / "ws_alpha"
    repo_b = tmp_path / "ws_beta"
    repo_a.mkdir()
    repo_b.mkdir()
    (repo_b / "target.txt").write_text("original_b", encoding="utf-8")

    agent, bound_model = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"file_path": "target.txt", "text": "from_alpha"},
                        "id": "wa_hitl_1",
                    }
                ],
            ),
            AIMessage(content="Should not reach"),
        ],
    )

    agent.configure_workspace(repo_a)
    old_graph = agent.claude_code
    old_checkpointer = agent.checkpointer
    cfg_a = agent.build_run_config(thread_id="shared-tid")
    paused = old_graph.invoke({"messages": [HumanMessage(content="write target")]}, cfg_a)
    assert "__interrupt__" in paused
    assert bound_model.invoke.call_count == 1

    # Switch active workspace to repo_b while HITL interrupt is still pending in repo_a.
    agent.configure_workspace(repo_b)
    assert agent.WORKSPACE_ID != cfg_a["configurable"]["workspace_id"]

    # 1. Stale graph cannot invoke, resume HITL, read state, or update state.
    with pytest.raises(agent.WorkspaceIsolationError):
        old_graph.invoke(Command(resume=["yes"]), cfg_a)
    with pytest.raises(agent.WorkspaceIsolationError):
        old_graph.invoke({"messages": [HumanMessage(content="new")]}, cfg_a)
    with pytest.raises(agent.WorkspaceIsolationError):
        old_graph.get_state(cfg_a)
    with pytest.raises(agent.WorkspaceIsolationError):
        old_graph.update_state(cfg_a, {"denied_call_ids": []})
    with pytest.raises(agent.WorkspaceIsolationError):
        old_checkpointer.get_tuple(cfg_a)

    # 2. Even calling the NEW graph with Workspace A's config fails closed before any node runs.
    with pytest.raises(agent.WorkspaceIsolationError):
        agent.claude_code.invoke(Command(resume=["yes"]), cfg_a)
    with pytest.raises(agent.WorkspaceIsolationError):
        agent.get_thread_trace(cfg_a)
    with pytest.raises(agent.WorkspaceIsolationError):
        agent.get_thread_diagnostics(cfg_a)

    # 3. Even bypassing WorkspaceBoundGraph directly with old_graph._graph fails closed in nodes/saver.
    with pytest.raises(agent.WorkspaceIsolationError):
        old_graph._graph.invoke(Command(resume=["yes"]), cfg_a)

    # Verify repo_b's target.txt was never modified and no extra LLM call occurred.
    assert (repo_b / "target.txt").read_text(encoding="utf-8") == "original_b"
    assert bound_model.invoke.call_count == 1


def test_workspace_scoped_saver_permission_and_trace_stores_partition_same_thread_id(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage

    from agent.permissions import ThreadPermissionStore, permission_key
    from agent.tracing import ThreadRuntimeTraceStore

    agent, _ = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [AIMessage(content="ok a"), AIMessage(content="ok b")],
    )

    # 1. Verify WorkspaceScopedSaver partitions storage keys and delete_thread by workspace_id.
    repo_a = tmp_path / "part_a"
    repo_b = tmp_path / "part_b"
    repo_a.mkdir()
    repo_b.mkdir()

    agent.configure_workspace(repo_a)
    ws_a_id = agent.WORKSPACE_ID
    cfg_a = agent.build_run_config(thread_id="same-thread")
    res_a = agent.claude_code.invoke({"messages": [HumanMessage(content="turn a")]}, cfg_a)
    assert len(res_a["messages"]) == 2
    assert any(
        row[0].startswith(f"{ws_a_id}:same-thread")
        for row in agent.checkpointer.conn.execute("SELECT DISTINCT thread_id FROM checkpoints")
    )

    # Switching to repo_b keeps same thread_id cleanly isolated under ws_b_id.
    agent.configure_workspace(repo_b)
    ws_b_id = agent.WORKSPACE_ID
    assert ws_b_id != ws_a_id
    cfg_b = agent.build_run_config(thread_id="same-thread")
    assert cfg_b["configurable"]["workspace_id"] == ws_b_id
    assert agent.get_thread_trace(cfg_b) == []
    res_b = agent.claude_code.invoke({"messages": [HumanMessage(content="turn b")]}, cfg_b)
    assert len(res_b["messages"]) == 2
    assert any(
        row[0].startswith(f"{ws_b_id}:same-thread")
        for row in agent.checkpointer.conn.execute("SELECT DISTINCT thread_id FROM checkpoints")
    )

    # 2. Verify ThreadPermissionStore and ThreadRuntimeTraceStore isolate identical thread IDs
    # across workspaces WITHOUT relying on full-store clear().
    perm = ThreadPermissionStore()
    k1 = permission_key({"name": "write_file", "args": {"file_path": "f.txt", "text": "1"}})
    perm.allow("same-thread", k1, workspace_id=ws_a_id)
    assert perm.is_allowed("same-thread", k1, workspace_id=ws_a_id) is True
    assert perm.is_allowed("same-thread", k1, workspace_id=ws_b_id) is False
    perm.clear_thread("same-thread", workspace_id=ws_b_id)
    assert perm.is_allowed("same-thread", k1, workspace_id=ws_a_id) is True

    rt = ThreadRuntimeTraceStore()
    rt.record(
        "same-thread",
        turn_anchor="0:h1",
        event_type="turn_runtime_error",
        outcome="error",
        summary="err in ws_a",
        workspace_id=ws_a_id,
    )
    assert len(rt.get_events("same-thread", workspace_id=ws_a_id)) == 1
    assert len(rt.get_events("same-thread", workspace_id=ws_b_id)) == 0
    rt.clear_thread("same-thread", workspace_id=ws_b_id)
    assert len(rt.get_events("same-thread", workspace_id=ws_a_id)) == 1
