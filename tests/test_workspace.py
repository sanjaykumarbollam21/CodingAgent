from __future__ import annotations

from pathlib import Path
from typing import Any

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
        import skyre

        importlib.reload(skyre)
        assert (workdir / "add.py").read_text(encoding="utf-8") == modified_add
        assert (workdir / "CLAUDE.md").read_text(encoding="utf-8") == modified_claude
        assert skyre.web_search is None
        assert "tavily_search" not in [t.name for t in skyre.TOOLS]
        assert skyre.aai.settings.api_key == ""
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

    import skyre

    importlib.reload(skyre)
    skyre.CURRENT_LANGUAGE = "en"
    skyre.PERMISSION_STORE.clear()
    skyre.RUNTIME_TRACE_STORE.clear()
    return skyre, bound_model


def test_import_does_not_change_cwd_and_explicit_empty_dir_stays_clean(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    agent, _ = _setup_workspace_agent(tmp_path, monkeypatch, [])
    # Importing/reloading skyre must not mutate the caller's process CWD.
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
    coding_agent_py = Path(__file__).resolve().parent.parent / "skyre.py"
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


def test_runtime_context_tracks_active_objects_and_workspace_switches(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from langchain_core.messages import AIMessage

    repo_a = tmp_path / "ctx_repo_a"
    repo_b = tmp_path / "ctx_repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    agent, _ = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [AIMessage(content="ok")],
    )

    ctx_default = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_default is not None
    assert ctx_default.config is agent.CONFIG
    assert ctx_default.workdir == agent.WORKDIR
    assert ctx_default.workspace_id == agent.WORKSPACE_ID
    assert ctx_default.model is agent.model
    assert isinstance(ctx_default.tools, tuple)
    assert ctx_default.tools == tuple(agent.TOOLS)
    assert ctx_default.known_tool_names == agent.KNOWN_TOOL_NAMES
    assert ctx_default.tool_node is agent.TOOL_NODE
    assert ctx_default.claude_md == agent.CLAUDE_MD
    assert ctx_default.memory_md == agent.MEMORY_MD
    assert ctx_default.permission_store is agent.PERMISSION_STORE
    assert ctx_default.runtime_trace_store is agent.RUNTIME_TRACE_STORE
    assert ctx_default.checkpointer is agent.checkpointer
    assert ctx_default.graph is agent.claude_code

    agent.configure_workspace(repo_a)
    ctx_a = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_a is not None
    assert ctx_a is not ctx_default
    assert ctx_a.workdir == repo_a.resolve()
    assert ctx_a.workspace_id == agent.WORKSPACE_ID
    assert ctx_a.graph is agent.claude_code
    assert ctx_a.checkpointer is agent.checkpointer
    assert ctx_a.claude_md == repo_a.resolve() / "CLAUDE.md"
    assert ctx_a.memory_md == repo_a.resolve() / "MEMORY.md"

    agent.configure_workspace(repo_b)
    ctx_b = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_b is not None
    assert ctx_b.workdir == repo_b.resolve()
    assert ctx_b.workspace_id == agent.WORKSPACE_ID
    assert ctx_b.workspace_id != ctx_a.workspace_id
    assert ctx_b.graph is agent.claude_code
    assert ctx_b.checkpointer is agent.checkpointer
    assert ctx_b.tools == tuple(agent.TOOLS)


def test_resolve_runtime_context_validation_states(tmp_path: Path, monkeypatch) -> None:
    from langchain_core.messages import AIMessage

    from agent.persistence import WorkspaceIsolationError

    repo_a = tmp_path / "resolve_repo_a"
    repo_b = tmp_path / "resolve_repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    agent, _ = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [AIMessage(content="ok")],
    )

    agent.configure_workspace(repo_a)
    ctx_a = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_a is not None

    # 1. Implicit resolution with initialized active runtime
    assert agent._resolve_runtime_context() is ctx_a

    # 2. Explicit resolution with current context
    assert agent._resolve_runtime_context(ctx_a) is ctx_a

    # 3 & 4. Uninitialized implicit and explicit resolution
    monkeypatch.setattr(agent, "CURRENT_RUNTIME_CONTEXT", None)
    with pytest.raises(RuntimeError, match="not initialized"):
        agent._resolve_runtime_context()
    with pytest.raises(WorkspaceIsolationError, match="no active runtime is initialized"):
        agent._resolve_runtime_context(ctx_a)
    monkeypatch.setattr(agent, "CURRENT_RUNTIME_CONTEXT", ctx_a)

    # 5. Stale context after switching to a different workspace
    agent.configure_workspace(repo_b)
    ctx_b = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_b is not None
    with pytest.raises(WorkspaceIsolationError, match="Stale runtime context"):
        agent._resolve_runtime_context(ctx_a)

    # 6. Stale context after reconfiguring the same workspace
    agent.configure_workspace(repo_b)
    ctx_b_reconfigured = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_b_reconfigured is not None
    assert ctx_b_reconfigured is not ctx_b
    with pytest.raises(WorkspaceIsolationError, match="Stale runtime context"):
        agent._resolve_runtime_context(ctx_b)
    assert agent._resolve_runtime_context(ctx_b_reconfigured) is ctx_b_reconfigured


def test_readonly_thread_operations_consume_runtime_context_and_enforce_isolation(
    tmp_path: Path, monkeypatch
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage

    from agent.persistence import WorkspaceIsolationError

    repo_a = tmp_path / "ro_repo_a"
    repo_b = tmp_path / "ro_repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    agent, _ = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [AIMessage(content="done")],
    )

    agent.configure_workspace(repo_a)
    ctx_a = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_a is not None
    cfg_a = agent.build_run_config(thread_id="ro-ctx-thread")

    res = agent.claude_code.invoke({"messages": [HumanMessage(content="hello")]}, cfg_a)
    assert isinstance(res, dict)

    # Implicit and explicit context on read-only operations
    assert agent.get_thread_plan(cfg_a) is None
    assert agent.get_thread_plan(cfg_a, runtime_context=ctx_a) is None
    assert agent._load_turn_change_state(cfg_a).changes == ()
    assert agent._load_turn_change_state(cfg_a, runtime_context=ctx_a).changes == ()
    assert "No files were modified" in agent.get_thread_changes(cfg_a)
    assert "No files were modified" in agent.get_thread_changes(cfg_a, runtime_context=ctx_a)
    assert isinstance(agent.get_thread_trace(cfg_a), list)
    assert isinstance(agent.get_thread_trace(cfg_a, runtime_context=ctx_a), list)
    assert "No reportable execution activity" in agent.get_thread_report(cfg_a)
    assert "No reportable execution activity" in agent.get_thread_report(
        cfg_a, runtime_context=ctx_a
    )

    # Switch to repo_b: stale ctx_a and cross-workspace cfg_a must both fail closed
    agent.configure_workspace(repo_b)
    ctx_b = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_b is not None
    cfg_b = agent.build_run_config(thread_id="ro-ctx-thread-b")

    for fn in (
        agent.get_thread_plan,
        agent._load_turn_change_state,
        agent.get_thread_changes,
        agent.get_thread_trace,
        agent.get_thread_report,
    ):
        with pytest.raises(WorkspaceIsolationError):
            fn(cfg_b, runtime_context=ctx_a)
        with pytest.raises(WorkspaceIsolationError):
            fn(cfg_a, runtime_context=ctx_b)
        with pytest.raises(WorkspaceIsolationError):
            fn(cfg_a)


def test_second_slice_runtime_context_integration_and_isolation(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage

    from agent.persistence import WorkspaceIsolationError

    repo_a = tmp_path / "slice2_repo_a"
    repo_b = tmp_path / "slice2_repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    agent, _ = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [AIMessage(content="ok a"), AIMessage(content="ok b")],
    )

    # build_run_config() backward compatibility before runtime initialization
    monkeypatch.setattr(agent, "CURRENT_RUNTIME_CONTEXT", None)
    monkeypatch.setattr(agent, "WORKSPACE_ID", "")
    uninit_cfg = agent.build_run_config(thread_id="pre-init", recursion_limit=17)
    assert uninit_cfg == {"configurable": {"thread_id": "pre-init"}, "recursion_limit": 17}

    # Initialize repo_a
    agent.configure_workspace(repo_a)
    ctx_a = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_a is not None

    # Implicit and explicit build_run_config()
    cfg_a_imp = agent.build_run_config(thread_id="s2-thread-a")
    cfg_a_exp = agent.build_run_config(thread_id="s2-thread-a", runtime_context=ctx_a)
    assert cfg_a_imp == cfg_a_exp
    assert cfg_a_imp["configurable"]["workspace_id"] == ctx_a.workspace_id

    # Seed thread state, permission store, and runtime trace in repo_a
    res_a = agent.claude_code.invoke({"messages": [HumanMessage(content="hi a")]}, cfg_a_imp)
    assert isinstance(res_a, dict)
    ctx_a.permission_store.allow("s2-thread-a", ("read_file", "{}"), workspace_id=ctx_a.workspace_id)
    ctx_a.runtime_trace_store.record(
        "s2-thread-a",
        turn_anchor="a1",
        event_type="turn_runtime_error",
        outcome="error",
        summary="diag event a",
        workspace_id=ctx_a.workspace_id,
    )

    # Implicit and explicit get_thread_diagnostics() & show_status()
    diag_imp = agent.get_thread_diagnostics(cfg_a_imp)
    diag_exp = agent.get_thread_diagnostics(cfg_a_imp, runtime_context=ctx_a)
    assert diag_imp.thread.has_checkpoint is True
    assert diag_exp.thread.has_checkpoint is True
    assert diag_imp.thread.always_approval_count == 1
    assert diag_exp.thread.always_approval_count == 1

    agent.show_status(thread_id="s2-thread-a", tts_enabled=False, recursion_limit=25)
    agent.show_status(
        thread_id="s2-thread-a",
        tts_enabled=True,
        recursion_limit=25,
        runtime_context=ctx_a,
    )
    status_out = capsys.readouterr().out
    assert "Status" in status_out

    # Uninitialized behavior for get_thread_diagnostics, show_status, clear_conversation, and explicit build_run_config
    saved_ctx = agent.CURRENT_RUNTIME_CONTEXT
    monkeypatch.setattr(agent, "CURRENT_RUNTIME_CONTEXT", None)
    with pytest.raises(WorkspaceIsolationError):
        agent.build_run_config(thread_id="s2-thread-a", runtime_context=ctx_a)
    with pytest.raises(RuntimeError, match="not initialized"):
        agent.get_thread_diagnostics(cfg_a_imp)
    with pytest.raises(WorkspaceIsolationError):
        agent.get_thread_diagnostics(cfg_a_imp, runtime_context=ctx_a)
    with pytest.raises(RuntimeError, match="not initialized"):
        agent.show_status(thread_id="s2-thread-a", tts_enabled=False, recursion_limit=25)
    with pytest.raises(WorkspaceIsolationError):
        agent.show_status(
            thread_id="s2-thread-a",
            tts_enabled=False,
            recursion_limit=25,
            runtime_context=ctx_a,
        )
    with pytest.raises(RuntimeError, match="not initialized"):
        agent.clear_conversation("s2-thread-a")
    with pytest.raises(WorkspaceIsolationError):
        agent.clear_conversation("s2-thread-a", runtime_context=ctx_a)
    monkeypatch.setattr(agent, "CURRENT_RUNTIME_CONTEXT", saved_ctx)

    # Switch to repo_b: stale ctx_a and cross-workspace cfg_a_imp must fail closed
    agent.configure_workspace(repo_b)
    ctx_b = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_b is not None
    cfg_b = agent.build_run_config(thread_id="s2-thread-b")
    res_b = agent.claude_code.invoke({"messages": [HumanMessage(content="hi b")]}, cfg_b)
    assert isinstance(res_b, dict)

    with pytest.raises(WorkspaceIsolationError):
        agent.build_run_config(thread_id="s2-thread-b", runtime_context=ctx_a)
    with pytest.raises(WorkspaceIsolationError):
        agent.get_thread_diagnostics(cfg_b, runtime_context=ctx_a)
    with pytest.raises(WorkspaceIsolationError):
        agent.get_thread_diagnostics(cfg_a_imp, runtime_context=ctx_b)
    with pytest.raises(WorkspaceIsolationError):
        agent.get_thread_diagnostics(cfg_a_imp)
    with pytest.raises(WorkspaceIsolationError):
        agent.show_status(
            thread_id="s2-thread-b",
            tts_enabled=False,
            recursion_limit=25,
            runtime_context=ctx_a,
        )

    # clear_conversation() with stale ctx_a must fail before any cleanup in repo_b
    ctx_b.permission_store.allow("s2-thread-b", ("read_file", "{}"), workspace_id=ctx_b.workspace_id)
    with pytest.raises(WorkspaceIsolationError):
        agent.clear_conversation("s2-thread-b", runtime_context=ctx_a)
    assert agent.get_thread_diagnostics(cfg_b).thread.has_checkpoint is True
    assert ctx_b.permission_store.allowed_for("s2-thread-b", workspace_id=ctx_b.workspace_id)

    # Reconfiguring the same workspace repo_b invalidates ctx_b
    agent.configure_workspace(repo_b)
    ctx_b2 = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_b2 is not None and ctx_b2 is not ctx_b
    with pytest.raises(WorkspaceIsolationError):
        agent.build_run_config(thread_id="s2-thread-b", runtime_context=ctx_b)
    with pytest.raises(WorkspaceIsolationError):
        agent.get_thread_diagnostics(cfg_b, runtime_context=ctx_b)
    with pytest.raises(WorkspaceIsolationError):
        agent.show_status(
            thread_id="s2-thread-b",
            tts_enabled=False,
            recursion_limit=25,
            runtime_context=ctx_b,
        )
    with pytest.raises(WorkspaceIsolationError):
        agent.clear_conversation("s2-thread-b", runtime_context=ctx_b)

    # clear_conversation() with valid explicit ctx_b2 cleans repo_b thread without touching repo_a
    ctx_b2.runtime_trace_store.record(
        "s2-thread-b",
        turn_anchor="b1",
        event_type="turn_runtime_error",
        outcome="error",
        summary="diag event b",
        workspace_id=ctx_b2.workspace_id,
    )
    assert ctx_b2.runtime_trace_store.get_events("s2-thread-b", workspace_id=ctx_b2.workspace_id)
    agent.clear_conversation("s2-thread-b", runtime_context=ctx_b2)
    diag_b_after = agent.get_thread_diagnostics(cfg_b, runtime_context=ctx_b2)
    assert diag_b_after.thread.has_checkpoint is False
    assert diag_b_after.thread.always_approval_count == 0
    assert not ctx_b2.permission_store.allowed_for("s2-thread-b", workspace_id=ctx_b2.workspace_id)
    assert not ctx_b2.runtime_trace_store.get_events("s2-thread-b", workspace_id=ctx_b2.workspace_id)

    # Switch back to repo_a and verify repo_a's checkpointed thread state was preserved
    agent.configure_workspace(repo_a)
    ctx_a2 = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_a2 is not None
    diag_a_after = agent.get_thread_diagnostics(cfg_a_imp, runtime_context=ctx_a2)
    assert diag_a_after.thread.has_checkpoint is True
    assert diag_a_after.thread.message_count == 2


def test_turn_execution_and_recovery_consume_runtime_context(
    tmp_path: Path, monkeypatch
) -> None:
    import time

    from langchain_core.messages import AIMessage

    from agent.persistence import WorkspaceIsolationError

    repo = tmp_path / "turn_ctx_repo"
    repo.mkdir()
    (repo / "sample.txt").write_text("hello", encoding="utf-8")

    agent, fake_model = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [
            AIMessage(content="first implicit"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_w1",
                        "name": "write_file",
                        "args": {"file_path": "out.txt", "text": "ok"},
                    }
                ],
            ),
            AIMessage(content="resumed explicit"),
        ],
    )
    agent.configure_workspace(repo)
    ctx = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None
    cfg = agent.build_run_config(thread_id="turn-ctx-1")

    # 1. Implicit normal turn
    res1, shown1 = agent._run_agent_turn("hi implicit", cfg, 0)
    assert res1 is not None
    assert shown1 >= 2
    assert agent._checkpoint_message_count(cfg, 99) == shown1
    assert agent._checkpoint_turn_anchor(cfg, runtime_context=ctx) != "no-human"

    # 2. Explicit turn with HITL interrupt + _resume_interrupts
    monkeypatch.setattr(agent, "ask_permission", lambda _calls: ["yes"])
    res2, shown2 = agent._run_agent_turn("write out.txt", cfg, shown1, runtime_context=ctx)
    assert res2 is not None
    assert shown2 > shown1
    assert (repo / "out.txt").read_text(encoding="utf-8") == "ok"

    # 3. Exception and KeyboardInterrupt trace recording scoped to ctx.workspace_id
    orig_model_invoke = fake_model.invoke

    def _raise_runtime(*_a, **_kw):
        raise RuntimeError("boom")

    def _raise_ki(*_a, **_kw):
        raise KeyboardInterrupt()

    monkeypatch.setattr(fake_model, "invoke", _raise_runtime)
    res_err, shown_err = agent._run_agent_turn("trigger err", cfg, shown2, runtime_context=ctx)
    assert res_err is None
    assert shown_err == agent._checkpoint_message_count(cfg, shown2, runtime_context=ctx)

    monkeypatch.setattr(fake_model, "invoke", _raise_ki)
    res_ki, _ = agent._run_agent_turn("trigger ki", cfg, shown_err, runtime_context=ctx)
    assert res_ki is None

    agent._record_runtime_trace_exception(
        ValueError("direct"),
        cfg,
        stage="invoke",
        started_at=time.perf_counter(),
        runtime_context=ctx,
    )
    rt_events = ctx.runtime_trace_store.get_events("turn-ctx-1", workspace_id=ctx.workspace_id)
    assert len(rt_events) >= 3

    # 4. Checkpoint fallback on ordinary read failure vs WorkspaceIsolationError propagation
    orig_get_tuple = ctx.checkpointer.get_tuple
    monkeypatch.setattr(
        ctx.checkpointer,
        "get_tuple",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("transient")),
    )
    assert agent._checkpoint_message_count(cfg, 77, runtime_context=ctx) == 77
    assert agent._checkpoint_turn_anchor(cfg, runtime_context=ctx) == "no-human"

    monkeypatch.setattr(
        ctx.checkpointer,
        "get_tuple",
        lambda *_a, **_kw: (_ for _ in ()).throw(WorkspaceIsolationError("iso")),
    )
    with pytest.raises(WorkspaceIsolationError):
        agent._checkpoint_message_count(cfg, 77, runtime_context=ctx)
    with pytest.raises(WorkspaceIsolationError):
        agent._checkpoint_turn_anchor(cfg, runtime_context=ctx)
    monkeypatch.setattr(ctx.checkpointer, "get_tuple", orig_get_tuple)
    monkeypatch.setattr(fake_model, "invoke", orig_model_invoke)

    # 5. Startup recovery path with explicit runtime_context
    cfg_rec = agent.build_run_config(thread_id="turn-ctx-rec", runtime_context=ctx)
    fake_model.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_rec",
                    "name": "write_file",
                    "args": {"file_path": "rec.txt", "text": "recovered"},
                }
            ],
        ),
        AIMessage(content="recovered done"),
    ]
    paused = ctx.graph.invoke(
        {"messages": [{"role": "user", "content": "pause"}]},
        cfg_rec,
    )
    assert "__interrupt__" in paused
    monkeypatch.setattr(agent, "ask_permission", lambda _calls: ["yes"])
    recovered_shown = agent._inspect_and_recover_session(
        cfg_rec,
        "turn-ctx-rec",
        runtime_context=ctx,
    )
    assert recovered_shown >= 2
    assert (repo / "rec.txt").read_text(encoding="utf-8") == "recovered"


def test_turn_execution_and_recovery_reject_stale_uninitialized_and_cross_workspace(
    tmp_path: Path, monkeypatch
) -> None:
    import time

    from langchain_core.messages import AIMessage

    from agent.persistence import WorkspaceIsolationError

    repo_a = tmp_path / "turn_iso_a"
    repo_b = tmp_path / "turn_iso_b"
    repo_a.mkdir()
    repo_b.mkdir()

    agent, _ = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [AIMessage(content="ok")],
    )

    agent.configure_workspace(repo_a)
    ctx_a = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_a is not None
    cfg_a = agent.build_run_config(thread_id="iso-turn-a")

    # Uninitialized runtime checks for all 6 functions
    monkeypatch.setattr(agent, "CURRENT_RUNTIME_CONTEXT", None)
    for fn, args in (
        (agent._checkpoint_message_count, (cfg_a, 5)),
        (agent._checkpoint_turn_anchor, (cfg_a,)),
        (agent._inspect_and_recover_session, (cfg_a, "iso-turn-a")),
        (agent._run_agent_turn, ("hi", cfg_a, 0)),
        (agent._resume_interrupts, ({"messages": []}, cfg_a, 0)),
    ):
        with pytest.raises(RuntimeError, match="not initialized"):
            fn(*args)
        with pytest.raises(WorkspaceIsolationError):
            fn(*args, runtime_context=ctx_a)

    with pytest.raises(RuntimeError, match="not initialized"):
        agent._record_runtime_trace_exception(
            RuntimeError("x"),
            cfg_a,
            stage="invoke",
            started_at=time.perf_counter(),
        )
    with pytest.raises(WorkspaceIsolationError):
        agent._record_runtime_trace_exception(
            RuntimeError("x"),
            cfg_a,
            stage="invoke",
            started_at=time.perf_counter(),
            runtime_context=ctx_a,
        )
    monkeypatch.setattr(agent, "CURRENT_RUNTIME_CONTEXT", ctx_a)

    # Switch to repo_b: stale ctx_a must fail before any graph invocation or trace mutation
    agent.configure_workspace(repo_b)
    ctx_b = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_b is not None
    cfg_b = agent.build_run_config(thread_id="iso-turn-b")

    called_graph = False

    def _spy_fail(*_a, **_kw):
        nonlocal called_graph
        called_graph = True
        raise AssertionError("stale context should fail before graph call")

    monkeypatch.setattr(ctx_a.graph, "invoke", _spy_fail)
    monkeypatch.setattr(ctx_a.graph, "get_state", _spy_fail)
    monkeypatch.setattr(ctx_b.graph, "invoke", _spy_fail)
    monkeypatch.setattr(ctx_b.graph, "get_state", _spy_fail)

    with pytest.raises(WorkspaceIsolationError):
        agent._run_agent_turn("hi", cfg_b, 0, runtime_context=ctx_a)
    with pytest.raises(WorkspaceIsolationError):
        agent._resume_interrupts({"__interrupt__": []}, cfg_b, 0, runtime_context=ctx_a)
    with pytest.raises(WorkspaceIsolationError):
        agent._inspect_and_recover_session(cfg_b, "iso-turn-b", runtime_context=ctx_a)
    with pytest.raises(WorkspaceIsolationError):
        agent._checkpoint_message_count(cfg_b, 0, runtime_context=ctx_a)
    with pytest.raises(WorkspaceIsolationError):
        agent._checkpoint_turn_anchor(cfg_b, runtime_context=ctx_a)
    with pytest.raises(WorkspaceIsolationError):
        agent._record_runtime_trace_exception(
            RuntimeError("stale"),
            cfg_b,
            stage="invoke",
            started_at=time.perf_counter(),
            runtime_context=ctx_a,
        )

    # Cross-workspace RunnableConfig with active ctx_b must fail closed before graph call
    with pytest.raises(WorkspaceIsolationError):
        agent._run_agent_turn("hi", cfg_a, 0, runtime_context=ctx_b)
    with pytest.raises(WorkspaceIsolationError):
        agent._resume_interrupts({"__interrupt__": []}, cfg_a, 0, runtime_context=ctx_b)
    with pytest.raises(WorkspaceIsolationError):
        agent._inspect_and_recover_session(cfg_a, "iso-turn-a", runtime_context=ctx_b)

    assert called_graph is False
    assert ctx_a.runtime_trace_store.get_events("iso-turn-b", workspace_id=ctx_a.workspace_id) == ()
    assert ctx_b.runtime_trace_store.get_events("iso-turn-b", workspace_id=ctx_b.workspace_id) == ()

    # Same-workspace reconfiguration invalidates ctx_b
    agent.configure_workspace(repo_b)
    ctx_b2 = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_b2 is not None and ctx_b2 is not ctx_b
    with pytest.raises(WorkspaceIsolationError):
        agent._run_agent_turn("hi", cfg_b, 0, runtime_context=ctx_b)
    with pytest.raises(WorkspaceIsolationError):
        agent._inspect_and_recover_session(cfg_b, "iso-turn-b", runtime_context=ctx_b)


def test_rollback_file_runtime_context_and_isolation(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from langchain_core.messages import AIMessage

    from agent.persistence import WorkspaceIsolationError

    repo_a = tmp_path / "rb_repo_a"
    repo_b = tmp_path / "rb_repo_b"
    repo_a.mkdir()
    repo_b.mkdir()
    (repo_a / "a.py").write_text("x = 1\n", encoding="utf-8")
    (repo_b / "b.py").write_text("y = 1\n", encoding="utf-8")

    agent, _ = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "rb_c1",
                        "name": "edit_file",
                        "args": {"file_path": "a.py", "old_text": "x = 1", "new_text": "x = 2"},
                    }
                ],
            ),
            AIMessage(content="edited a.py"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "rb_c2",
                        "name": "edit_file",
                        "args": {"file_path": "b.py", "old_text": "y = 1", "new_text": "y = 2"},
                    }
                ],
            ),
            AIMessage(content="edited b.py"),
        ],
    )

    # Implicit listing and explicit rollback in repo_a
    agent.configure_workspace(repo_a)
    ctx_a = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_a is not None
    cfg_a = agent.build_run_config(thread_id="rb-ctx-a")
    monkeypatch.setattr(agent, "ask_permission", lambda _calls: ["yes"])
    res_a, _ = agent._run_agent_turn("edit a.py", cfg_a, 0)
    assert res_a is not None
    assert (repo_a / "a.py").read_text(encoding="utf-8") == "x = 2\n"

    agent.rollback_file(cfg_a, "")
    assert "a.py" in capsys.readouterr().out

    monkeypatch.setattr(agent, "_confirm_yes_no", lambda *_a, **_kw: True)
    agent.rollback_file(cfg_a, "a.py", runtime_context=ctx_a)
    assert (repo_a / "a.py").read_text(encoding="utf-8") == "x = 1\n"
    assert "[rolled_back] a.py" in agent.get_thread_changes(cfg_a, runtime_context=ctx_a)

    # Edit b.py in repo_b
    agent.configure_workspace(repo_b)
    ctx_b = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_b is not None
    cfg_b = agent.build_run_config(thread_id="rb-ctx-b")
    res_b, _ = agent._run_agent_turn("edit b.py", cfg_b, 0, runtime_context=ctx_b)
    assert res_b is not None
    assert (repo_b / "b.py").read_text(encoding="utf-8") == "y = 2\n"

    # Rejected stale/cross-workspace calls must not prompt, mutate disk, or invoke graph
    confirm_called = False
    graph_called = False

    def _fail_confirm(*_a, **_kw):
        nonlocal confirm_called
        confirm_called = True
        return True

    def _fail_graph(*_a, **_kw):
        nonlocal graph_called
        graph_called = True
        raise AssertionError("rejected rollback_file should not touch graph")

    monkeypatch.setattr(agent, "_confirm_yes_no", _fail_confirm)
    monkeypatch.setattr(ctx_a.graph, "get_state", _fail_graph)
    monkeypatch.setattr(ctx_a.graph, "update_state", _fail_graph)
    monkeypatch.setattr(ctx_b.graph, "get_state", _fail_graph)
    monkeypatch.setattr(ctx_b.graph, "update_state", _fail_graph)

    with pytest.raises(WorkspaceIsolationError):
        agent.rollback_file(cfg_b, "b.py", runtime_context=ctx_a)
    with pytest.raises(WorkspaceIsolationError):
        agent.rollback_file(cfg_a, "a.py", runtime_context=ctx_b)
    with pytest.raises(WorkspaceIsolationError):
        agent.rollback_file(cfg_a, "a.py")

    # Same-workspace reconfiguration invalidates ctx_b
    agent.configure_workspace(repo_b)
    ctx_b2 = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_b2 is not None and ctx_b2 is not ctx_b
    with pytest.raises(WorkspaceIsolationError):
        agent.rollback_file(cfg_b, "b.py", runtime_context=ctx_b)

    assert confirm_called is False
    assert graph_called is False
    assert (repo_b / "b.py").read_text(encoding="utf-8") == "y = 2\n"
    assert (repo_a / "a.py").read_text(encoding="utf-8") == "x = 1\n"


def test_non_interactive_turn_resume_pending_and_rollback_services(
    tmp_path: Path, monkeypatch
) -> None:
    from langchain_core.messages import AIMessage

    repo = tmp_path / "svc_repo"
    repo.mkdir()
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "b.py").write_text("y = 1\n", encoding="utf-8")

    agent, _ = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [
            AIMessage(content="hello from service"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "svc_c1",
                        "name": "edit_file",
                        "args": {"file_path": "a.py", "old_text": "x = 1", "new_text": "x = 2"},
                    },
                    {
                        "id": "svc_c2",
                        "name": "edit_file",
                        "args": {"file_path": "b.py", "old_text": "y = 1", "new_text": "y = 2"},
                    },
                ],
            ),
            AIMessage(content="should not be called after partial denial"),
        ],
    )
    agent.configure_workspace(repo)
    ctx = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None
    cfg = agent.build_run_config(thread_id="svc-t1")

    # Ensure non-interactive services never prompt on terminal input
    monkeypatch.setattr(
        agent.console,
        "input",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("service should not read console.input")),
    )

    # 1. Normal completion
    res1 = agent.run_turn_service("say hi", cfg, runtime_context=ctx)
    assert res1.status == "completed"
    assert res1.pending_approvals == ()
    assert res1.message_count >= 2
    assert res1.error is None

    # 2. Interrupted turn + pending inspection
    res2 = agent.run_turn_service("edit both files", cfg, runtime_context=ctx)
    assert res2.status == "interrupted"
    assert len(res2.pending_approvals) == 2
    pending = agent.get_pending_approvals_service(cfg, runtime_context=ctx)
    assert len(pending) == 2
    assert {p.get("id") for p in pending} == {"svc_c1", "svc_c2"}

    # Explicit resume intent validation
    with pytest.raises(ValueError, match="Approval decisions are required"):
        agent.resume_turn_service(cfg, runtime_context=ctx)
    with pytest.raises(ValueError, match="Cannot supply approval decisions"):
        agent.resume_turn_service(
            cfg,
            decisions={"svc_c1": "yes"},
            resume_interrupted_tools=True,
            runtime_context=ctx,
        )

    # 3. Mixed multi-call resume: approve svc_c1, deny svc_c2
    res3 = agent.resume_turn_service(
        cfg,
        decisions={"svc_c1": "yes", "svc_c2": "no"},
        runtime_context=ctx,
    )
    assert res3.status == "completed"
    assert (repo / "a.py").read_text(encoding="utf-8") == "x = 2\n"
    assert (repo / "b.py").read_text(encoding="utf-8") == "y = 1\n"
    assert agent.get_pending_approvals_service(cfg, runtime_context=ctx) == ()

    # 4. Rollback preview & execution (normal + PersistenceError warning)
    plan = agent.preview_rollback_service(cfg, "a.py", runtime_context=ctx)
    assert plan.allowed is True
    assert plan.action == "restore"
    assert (repo / "a.py").read_text(encoding="utf-8") == "x = 2\n"

    rb_ok = agent.execute_rollback_service(cfg, "a.py", runtime_context=ctx)
    assert rb_ok.ok is True
    assert rb_ok.checkpoint_updated is True
    assert (repo / "a.py").read_text(encoding="utf-8") == "x = 1\n"

    # Re-edit and test PersistenceError warning in execute_rollback_service
    (repo / "b.py").write_text("y = 1\n", encoding="utf-8")
    fake_ai_2 = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "svc_c3",
                "name": "edit_file",
                "args": {"file_path": "b.py", "old_text": "y = 1", "new_text": "y = 3"},
            }
        ],
    )
    agent, _ = _setup_workspace_agent(tmp_path, monkeypatch, [fake_ai_2, AIMessage(content="done")])
    agent.configure_workspace(repo)
    ctx2 = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx2 is not None
    cfg2 = agent.build_run_config(thread_id="svc-t2")
    int_res = agent.run_turn_service("edit b", cfg2, runtime_context=ctx2)
    assert int_res.status == "interrupted"
    done_res = agent.resume_turn_service(cfg2, decisions={"svc_c3": "yes"}, runtime_context=ctx2)
    assert done_res.status == "completed"
    assert (repo / "b.py").read_text(encoding="utf-8") == "y = 3\n"

    monkeypatch.setattr(
        ctx2.graph,
        "update_state",
        lambda *_a, **_kw: (_ for _ in ()).throw(agent.PersistenceError("ckpt fail")),
    )
    rb_warn = agent.execute_rollback_service(cfg2, "b.py", runtime_context=ctx2)
    assert rb_warn.ok is True
    assert rb_warn.checkpoint_updated is False
    assert rb_warn.warning is not None and "ckpt fail" in rb_warn.warning
    assert (repo / "b.py").read_text(encoding="utf-8") == "y = 1\n"


def test_non_interactive_services_reject_stale_and_cross_workspace(
    tmp_path: Path, monkeypatch
) -> None:
    from langchain_core.messages import AIMessage

    from agent.persistence import WorkspaceIsolationError

    repo_a = tmp_path / "svc_iso_a"
    repo_b = tmp_path / "svc_iso_b"
    repo_a.mkdir()
    repo_b.mkdir()

    agent, _ = _setup_workspace_agent(tmp_path, monkeypatch, [AIMessage(content="ok")])
    agent.configure_workspace(repo_a)
    ctx_a = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_a is not None
    cfg_a = agent.build_run_config(thread_id="svc-iso-a")

    agent.configure_workspace(repo_b)
    ctx_b = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_b is not None
    cfg_b = agent.build_run_config(thread_id="svc-iso-b")

    graph_touched = False

    def _fail_graph(*_a, **_kw):
        nonlocal graph_touched
        graph_touched = True
        raise AssertionError("stale/cross-workspace call should not touch graph")

    for target_ctx in (ctx_a, ctx_b):
        monkeypatch.setattr(target_ctx.graph, "invoke", _fail_graph)
        monkeypatch.setattr(target_ctx.graph, "get_state", _fail_graph)
        monkeypatch.setattr(target_ctx.graph, "update_state", _fail_graph)

    for bad_cfg, bad_ctx in ((cfg_b, ctx_a), (cfg_a, ctx_b), (cfg_a, None)):
        with pytest.raises(WorkspaceIsolationError):
            agent.run_turn_service("hi", bad_cfg, runtime_context=bad_ctx)
        with pytest.raises(WorkspaceIsolationError):
            agent.resume_turn_service(bad_cfg, decisions={"c": "yes"}, runtime_context=bad_ctx)
        with pytest.raises(WorkspaceIsolationError):
            agent.get_pending_approvals_service(bad_cfg, runtime_context=bad_ctx)
        with pytest.raises(WorkspaceIsolationError):
            agent.preview_rollback_service(bad_cfg, "a.py", runtime_context=bad_ctx)
        with pytest.raises(WorkspaceIsolationError):
            agent.execute_rollback_service(bad_cfg, "a.py", runtime_context=bad_ctx)

    assert graph_touched is False


def test_non_interactive_services_error_interrupt_and_invalid_response_paths(
    tmp_path: Path, monkeypatch
) -> None:
    from langchain_core.messages import AIMessage

    repo = tmp_path / "svc_err_repo"
    repo.mkdir()
    agent, _ = _setup_workspace_agent(tmp_path, monkeypatch, [AIMessage(content="ok")])
    agent.configure_workspace(repo)
    ctx = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None

    # 1. run_turn_service: ordinary RuntimeError, PersistenceError, and KeyboardInterrupt
    cfg_run = agent.build_run_config(thread_id="svc-err-run")
    monkeypatch.setattr(
        ctx.graph,
        "invoke",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    res_rt = agent.run_turn_service("hi", cfg_run, runtime_context=ctx, fallback_count=3)
    assert res_rt.status == "error"
    assert res_rt.error_category == "runtime_error"
    assert res_rt.message_count == 3

    monkeypatch.setattr(
        ctx.graph,
        "invoke",
        lambda *_a, **_kw: (_ for _ in ()).throw(agent.PersistenceError("db fail")),
    )
    res_pe = agent.run_turn_service("hi", cfg_run, runtime_context=ctx, fallback_count=4)
    assert res_pe.status == "error"
    assert res_pe.error_category == "persistence_error"
    assert res_pe.message_count == 4

    monkeypatch.setattr(
        ctx.graph,
        "invoke",
        lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    res_ki = agent.run_turn_service("hi", cfg_run, runtime_context=ctx, fallback_count=5)
    assert res_ki.status == "error"
    assert res_ki.error_category == "user_interrupt"
    assert res_ki.message_count == 5

    run_events = ctx.runtime_trace_store.get_events("svc-err-run", workspace_id=ctx.workspace_id)
    assert len(run_events) == 3

    # 2. resume_turn_service: ordinary exception & KeyboardInterrupt + record_exception_trace toggle
    from types import SimpleNamespace

    monkeypatch.setattr(
        ctx.graph,
        "get_state",
        lambda *_a, **_kw: SimpleNamespace(
            tasks=(SimpleNamespace(interrupts=(SimpleNamespace(value=[{"tool": "write_file", "args": {}}]),)),),
            next=(),
        ),
    )
    cfg_res_no_trace = agent.build_run_config(thread_id="svc-err-res-notrace")
    monkeypatch.setattr(
        ctx.graph,
        "invoke",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("resume boom")),
    )
    res_no_trace = agent.resume_turn_service(
        cfg_res_no_trace,
        decisions={"c1": "yes"},
        runtime_context=ctx,
        fallback_count=2,
        record_exception_trace=False,
    )
    assert res_no_trace.status == "error"
    assert res_no_trace.error_category == "runtime_error"
    assert ctx.runtime_trace_store.get_events("svc-err-res-notrace", workspace_id=ctx.workspace_id) == ()

    monkeypatch.setattr(
        ctx.graph,
        "invoke",
        lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    res_ki_no_trace = agent.resume_turn_service(
        cfg_res_no_trace,
        decisions={"c1": "yes"},
        runtime_context=ctx,
        record_exception_trace=False,
    )
    assert res_ki_no_trace.status == "error"
    assert res_ki_no_trace.error_category == "user_interrupt"
    assert ctx.runtime_trace_store.get_events("svc-err-res-notrace", workspace_id=ctx.workspace_id) == ()

    cfg_res_trace = agent.build_run_config(thread_id="svc-err-res-trace")
    res_with_trace = agent.resume_turn_service(
        cfg_res_trace,
        decisions={"c1": "yes"},
        runtime_context=ctx,
        record_exception_trace=True,
    )
    assert res_with_trace.status == "error"
    assert res_with_trace.error_category == "user_interrupt"
    assert len(ctx.runtime_trace_store.get_events("svc-err-res-trace", workspace_id=ctx.workspace_id)) == 1

    # 3. Invalid graph responses (missing messages, unexpected type, empty/malformed interrupt)
    cfg_inv = agent.build_run_config(thread_id="svc-err-invalid")
    for bad_payload in ({"other": 1}, "not-a-dict"):
        monkeypatch.setattr(ctx.graph, "invoke", lambda *_a, _p=bad_payload, **_kw: _p)
        bad_res = agent.run_turn_service("hi", cfg_inv, runtime_context=ctx)
        assert bad_res.status == "error"
        assert bad_res.error_category == "invalid_response"

    for bad_intr in ({"__interrupt__": []}, {"__interrupt__": ["malformed"]}):
        monkeypatch.setattr(ctx.graph, "invoke", lambda *_a, _p=bad_intr, **_kw: _p)
        intr_res = agent.resume_turn_service(cfg_inv, decisions={"c1": "yes"}, runtime_context=ctx)
        assert intr_res.status == "error"
        assert intr_res.error_category == "empty_interrupt"


def test_startup_recovery_compatibility_for_pending_tools_and_errors(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage

    repo = tmp_path / "svc_rec_repo"
    repo.mkdir()
    agent, fake_model = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "rec_w1",
                        "name": "write_file",
                        "args": {"file_path": "rec_a.txt", "text": "alpha"},
                    }
                ],
            ),
            AIMessage(content="pending approval recovered"),
        ],
    )
    agent.configure_workspace(repo)
    ctx = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None

    # 1. Pending approval recovery
    cfg_pend = agent.build_run_config(thread_id="rec-pend-1")
    paused = agent.run_turn_service("create rec_a.txt", cfg_pend, runtime_context=ctx)
    assert paused.status == "interrupted"
    monkeypatch.setattr(agent, "ask_permission", lambda _calls: ["yes"])
    shown_pend = agent._inspect_and_recover_session(cfg_pend, "rec-pend-1", runtime_context=ctx)
    assert shown_pend >= 2
    assert (repo / "rec_a.txt").read_text(encoding="utf-8") == "alpha"

    # 2. Interrupted tool execution recovery ('tools' in snapshot.next)
    cfg_tools = agent.build_run_config(thread_id="rec-tools-1")
    ctx.graph.update_state(
        cfg_tools,
        {
            "messages": [
                HumanMessage(content="create rec_b.txt"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "rec_w2",
                            "name": "write_file",
                            "args": {"file_path": "rec_b.txt", "text": "beta"},
                        }
                    ],
                ),
            ]
        },
        as_node="human_review",
    )
    fake_model.invoke.side_effect = [AIMessage(content="tools recovered")]
    monkeypatch.setattr(agent, "_confirm_yes_no", lambda *_a, **_kw: True)
    shown_tools = agent._inspect_and_recover_session(cfg_tools, "rec-tools-1", runtime_context=ctx)
    assert shown_tools >= 2
    assert (repo / "rec_b.txt").read_text(encoding="utf-8") == "beta"

    # 3. Recovery error handling (RuntimeError during interrupted-tool resume)
    cfg_err = agent.build_run_config(thread_id="rec-err-1")
    ctx.graph.update_state(
        cfg_err,
        {
            "messages": [
                HumanMessage(content="run tool"),
                AIMessage(
                    content="",
                    tool_calls=[{"id": "rec_w3", "name": "terminal", "args": {"commands": "echo hi"}}],
                ),
            ]
        },
        as_node="human_review",
    )
    monkeypatch.setattr(
        ctx.graph,
        "invoke",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("resume failed")),
    )
    shown_err = agent._inspect_and_recover_session(cfg_err, "rec-err-1", runtime_context=ctx)
    assert isinstance(shown_err, int)
    assert "Resume error:" in capsys.readouterr().out


def test_concurrency_serialization_independent_threads_and_duplicate_resumes(
    tmp_path: Path, monkeypatch
) -> None:
    import threading

    from langchain_core.messages import AIMessage, HumanMessage

    repo = tmp_path / "conc_repo"
    repo.mkdir()
    (repo / "f.py").write_text("x = 1\n", encoding="utf-8")

    agent, fake_model = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [
            AIMessage(content="ok 1"),
            AIMessage(content="ok 2"),
            AIMessage(content="ok 3"),
            AIMessage(content="ok 4"),
        ],
    )
    agent.configure_workspace(repo)
    ctx = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None

    # 1. Concurrent same-thread turns serialize without overlapping invoke()
    active_same = 0
    max_same = 0
    same_entered = threading.Event()
    same_release = threading.Event()
    count_lock = threading.Lock()
    orig_invoke = ctx.graph.invoke

    def _controlled_invoke(inp, config, *args, **kwargs):
        nonlocal active_same, max_same
        with count_lock:
            active_same += 1
            max_same = max(max_same, active_same)
            first_call = active_same == 1 and not same_entered.is_set()
            if first_call:
                same_entered.set()
        if first_call:
            assert same_release.wait(timeout=5.0)
        try:
            return orig_invoke(inp, config, *args, **kwargs)
        finally:
            with count_lock:
                active_same -= 1

    monkeypatch.setattr(ctx.graph, "invoke", _controlled_invoke)
    cfg_same = agent.build_run_config(thread_id="conc-same")
    same_results: list[Any] = []

    def _run_same(prompt: str) -> None:
        same_results.append(agent.run_turn_service(prompt, cfg_same, runtime_context=ctx))

    t1 = threading.Thread(target=_run_same, args=("turn 1",))
    t2 = threading.Thread(target=_run_same, args=("turn 2",))
    t1.start()
    assert same_entered.wait(timeout=5.0)
    t2.start()
    same_release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert max_same == 1
    assert len(same_results) == 2
    assert all(r.status == "completed" for r in same_results)
    assert not agent._THREAD_LOCK_REGISTRY._entries

    # 2. Independent thread IDs execute concurrently (Barrier(2) proves overlap)
    barrier = threading.Barrier(2, timeout=5.0)

    def _barrier_invoke(inp, config, *args, **kwargs):
        barrier.wait()
        return orig_invoke(inp, config, *args, **kwargs)

    monkeypatch.setattr(ctx.graph, "invoke", _barrier_invoke)
    cfg_ind_a = agent.build_run_config(thread_id="conc-ind-a")
    cfg_ind_b = agent.build_run_config(thread_id="conc-ind-b")
    ind_results: list[Any] = []

    def _run_ind(cfg) -> None:
        ind_results.append(agent.run_turn_service("parallel", cfg, runtime_context=ctx))

    ta = threading.Thread(target=_run_ind, args=(cfg_ind_a,))
    tb = threading.Thread(target=_run_ind, args=(cfg_ind_b,))
    ta.start()
    tb.start()
    ta.join(timeout=5.0)
    tb.join(timeout=5.0)
    assert len(ind_results) == 2
    assert all(r.status == "completed" for r in ind_results)

    # 3. Duplicate approval resumes are rejected without invoking the graph twice
    monkeypatch.setattr(ctx.graph, "invoke", orig_invoke)
    fake_model.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "dup_c1",
                    "name": "edit_file",
                    "args": {"file_path": "f.py", "old_text": "x = 1", "new_text": "x = 2"},
                }
            ],
        ),
        AIMessage(content="approved done"),
    ]
    cfg_dup = agent.build_run_config(thread_id="conc-dup-app")
    paused = agent.run_turn_service("edit f.py", cfg_dup, runtime_context=ctx)
    assert paused.status == "interrupted"

    resume_entered = threading.Event()
    resume_release = threading.Event()
    resume_invoke_calls = 0

    def _gated_resume_invoke(inp, config, *args, **kwargs):
        nonlocal resume_invoke_calls
        resume_invoke_calls += 1
        resume_entered.set()
        assert resume_release.wait(timeout=5.0)
        return orig_invoke(inp, config, *args, **kwargs)

    monkeypatch.setattr(ctx.graph, "invoke", _gated_resume_invoke)
    dup_results: list[Any] = []

    def _do_resume() -> None:
        dup_results.append(
            agent.resume_turn_service(cfg_dup, decisions={"dup_c1": "yes"}, runtime_context=ctx)
        )

    r1 = threading.Thread(target=_do_resume)
    r2 = threading.Thread(target=_do_resume)
    r1.start()
    assert resume_entered.wait(timeout=5.0)
    r2.start()
    resume_release.set()
    r1.join(timeout=5.0)
    r2.join(timeout=5.0)
    assert resume_invoke_calls == 1
    assert sorted(r.status for r in dup_results) == ["completed", "error"]
    err_res = next(r for r in dup_results if r.status == "error")
    assert err_res.error_category == "no_pending_interrupt"

    # 4. Duplicate interrupted-tool resumes are rejected
    monkeypatch.setattr(ctx.graph, "invoke", orig_invoke)
    cfg_dup_tools = agent.build_run_config(thread_id="conc-dup-tools")
    ctx.graph.update_state(
        cfg_dup_tools,
        {
            "messages": [
                HumanMessage(content="write g.txt"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "dup_t1",
                            "name": "write_file",
                            "args": {"file_path": "g.txt", "text": "g"},
                        }
                    ],
                ),
            ]
        },
        as_node="human_review",
    )
    fake_model.invoke.side_effect = [AIMessage(content="tools done")]
    tool_calls_count = 0
    tool_entered = threading.Event()
    tool_release = threading.Event()

    def _gated_tool_invoke(inp, config, *args, **kwargs):
        nonlocal tool_calls_count
        tool_calls_count += 1
        tool_entered.set()
        assert tool_release.wait(timeout=5.0)
        return orig_invoke(inp, config, *args, **kwargs)

    monkeypatch.setattr(ctx.graph, "invoke", _gated_tool_invoke)
    dup_tool_results: list[Any] = []

    def _do_tool_resume() -> None:
        dup_tool_results.append(
            agent.resume_turn_service(
                cfg_dup_tools,
                resume_interrupted_tools=True,
                runtime_context=ctx,
            )
        )

    rt1 = threading.Thread(target=_do_tool_resume)
    rt2 = threading.Thread(target=_do_tool_resume)
    rt1.start()
    assert tool_entered.wait(timeout=5.0)
    rt2.start()
    tool_release.set()
    rt1.join(timeout=5.0)
    rt2.join(timeout=5.0)
    assert tool_calls_count == 1
    assert sorted(r.status for r in dup_tool_results) == ["completed", "error"]
    err_tool = next(r for r in dup_tool_results if r.status == "error")
    assert err_tool.error_category == "no_interrupted_tools"
    assert not agent._THREAD_LOCK_REGISTRY._entries


def test_rollback_clear_exception_and_keyboard_interrupt_lock_safety(
    tmp_path: Path, monkeypatch
) -> None:
    import threading

    from langchain_core.messages import AIMessage

    repo = tmp_path / "lock_safety_repo"
    repo.mkdir()
    (repo / "a.py").write_text("v = 1\n", encoding="utf-8")

    agent, fake_model = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [
            AIMessage(content="ok 1"),
            AIMessage(content="ok 2"),
            AIMessage(content="ok 3"),
            AIMessage(content="ok 4"),
        ],
    )
    agent.configure_workspace(repo)
    ctx = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None

    # 5 & 6. Rollback and clear_conversation serialize against active execution
    fake_model.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "ls_1",
                    "name": "edit_file",
                    "args": {"file_path": "a.py", "old_text": "v = 1", "new_text": "v = 2"},
                }
            ],
        ),
        AIMessage(content="edited"),
        AIMessage(content="second turn"),
    ]
    cfg = agent.build_run_config(thread_id="lock-safe-1")
    assert agent.run_turn_service("edit a", cfg, runtime_context=ctx).status == "interrupted"
    assert agent.resume_turn_service(cfg, decisions={"ls_1": "yes"}, runtime_context=ctx).status == "completed"

    orig_invoke = ctx.graph.invoke
    turn_entered = threading.Event()
    turn_release = threading.Event()
    events: list[str] = []

    def _slow_turn(inp, config, *args, **kwargs):
        events.append("turn_start")
        turn_entered.set()
        assert turn_release.wait(timeout=5.0)
        res = orig_invoke(inp, config, *args, **kwargs)
        events.append("turn_end")
        return res

    monkeypatch.setattr(ctx.graph, "invoke", _slow_turn)
    t_turn = threading.Thread(target=lambda: agent.run_turn_service("t2", cfg, runtime_context=ctx))
    t_turn.start()
    assert turn_entered.wait(timeout=5.0)

    def _do_rb() -> None:
        agent.execute_rollback_service(cfg, "a.py", runtime_context=ctx)
        events.append("rb_done")

    def _do_clear() -> None:
        agent.clear_conversation("lock-safe-1", runtime_context=ctx)
        events.append("clear_done")

    t_rb = threading.Thread(target=_do_rb)
    t_clr = threading.Thread(target=_do_clear)
    t_rb.start()
    t_clr.start()
    turn_release.set()
    t_turn.join(timeout=5.0)
    t_rb.join(timeout=5.0)
    t_clr.join(timeout=5.0)
    assert events.index("turn_end") < events.index("rb_done")
    assert events.index("turn_end") < events.index("clear_done")
    assert not agent._THREAD_LOCK_REGISTRY._entries

    # 7. Exceptions release locks and restore ref counts
    monkeypatch.setattr(
        ctx.graph,
        "invoke",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    err_res = agent.run_turn_service("boom", cfg, runtime_context=ctx)
    assert err_res.status == "error"
    assert not agent._THREAD_LOCK_REGISTRY._entries

    # 8. KeyboardInterrupt during lock acquisition does not release an unacquired lock
    registry = agent._ThreadExecutionLockRegistry()

    class _FakeLock:
        def __init__(self) -> None:
            self.release_calls = 0

        def acquire(self) -> bool:
            raise KeyboardInterrupt()

        def release(self) -> None:
            self.release_calls += 1

    fake_lock = _FakeLock()
    key = ("ws-ki", "tid-ki")
    registry._entries[key] = agent._ThreadLockEntry(lock=fake_lock, ref_count=0)  # type: ignore[arg-type]
    with pytest.raises(KeyboardInterrupt), registry.acquire("ws-ki", "tid-ki"):
        pass
    assert fake_lock.release_calls == 0
    assert key not in registry._entries


def test_runtime_lifecycle_gate_reconfig_waits_and_fails_closed_for_waiters(
    tmp_path: Path, monkeypatch
) -> None:
    import threading

    from langchain_core.messages import AIMessage

    from agent.persistence import WorkspaceIsolationError

    repo_a = tmp_path / "gate_repo_a"
    repo_b = tmp_path / "gate_repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    agent, _ = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [AIMessage(content="ok a"), AIMessage(content="ok b")],
    )
    agent.configure_workspace(repo_a)
    ctx_a = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_a is not None
    cfg_a = agent.build_run_config(thread_id="gate-t1")

    # 9 & 10. Workspace reconfiguration waits for active service op, and waiting caller fails closed
    op_entered = threading.Event()
    op_release = threading.Event()
    order: list[str] = []
    orig_invoke = ctx_a.graph.invoke

    def _blocking_invoke(inp, config, *args, **kwargs):
        order.append("op1_start")
        op_entered.set()
        assert op_release.wait(timeout=5.0)
        res = orig_invoke(inp, config, *args, **kwargs)
        order.append("op1_end")
        return res

    monkeypatch.setattr(ctx_a.graph, "invoke", _blocking_invoke)
    op1_res: list[Any] = []
    waiter_exc: list[BaseException] = []

    import time

    t_op1 = threading.Thread(
        target=lambda: op1_res.append(agent.run_turn_service("first", cfg_a, runtime_context=ctx_a))
    )
    t_reconfig: threading.Thread | None = None
    t_waiter: threading.Thread | None = None

    def _reconfig() -> None:
        agent.configure_workspace(repo_b)
        order.append("reconfig_done")

    def _waiting_op() -> None:
        try:
            agent.run_turn_service("stale waiter", cfg_a, runtime_context=ctx_a)
        except BaseException as exc:  # noqa: BLE001
            waiter_exc.append(exc)

    try:
        t_op1.start()
        assert op_entered.wait(timeout=5.0)

        # Start reconfiguration (writer waits for op1 to exit shared()), then a waiting reader
        t_reconfig = threading.Thread(target=_reconfig)
        t_reconfig.start()

        # Wait until writer is registered as waiting before launching waiter
        wait_stop = threading.Event()
        wait_deadline = time.monotonic() + 5.0
        while agent._RUNTIME_LIFECYCLE_GATE._waiting_writers == 0:
            if time.monotonic() >= wait_deadline:
                raise AssertionError("Timed out waiting for lifecycle writer to register")
            wait_stop.wait(0.005)
        t_waiter = threading.Thread(target=_waiting_op)
        t_waiter.start()
    finally:
        op_release.set()
        threads = (("t_op1", t_op1), ("t_reconfig", t_reconfig), ("t_waiter", t_waiter))
        for _label, thr in threads:
            if thr is not None and thr.is_alive():
                thr.join(timeout=5.0)
        for label, thr in threads:
            if thr is not None:
                assert not thr.is_alive(), f"Worker thread '{label}' did not terminate within timeout"

    assert op1_res[0].status == "completed"
    assert order == ["op1_start", "op1_end", "reconfig_done"]
    assert len(waiter_exc) == 1 and isinstance(waiter_exc[0], WorkspaceIsolationError)
    assert agent._RUNTIME_LIFECYCLE_GATE._active_ops == 0

    # 11. Read-only checkpoint operations protected against concurrent runtime replacement
    ctx_b = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_b is not None
    cfg_b = agent.build_run_config(thread_id="gate-ro")
    ro_entered = threading.Event()
    ro_release = threading.Event()
    ro_order: list[str] = []
    orig_get_state = ctx_b.graph.get_state

    def _slow_get_state(config, *args, **kwargs):
        ro_order.append("ro_start")
        ro_entered.set()
        assert ro_release.wait(timeout=5.0)
        res = orig_get_state(config, *args, **kwargs)
        ro_order.append("ro_end")
        return res

    monkeypatch.setattr(ctx_b.graph, "get_state", _slow_get_state)
    t_ro = threading.Thread(
        target=lambda: agent.get_pending_approvals_service(cfg_b, runtime_context=ctx_b)
    )
    t_ro.start()
    assert ro_entered.wait(timeout=5.0)
    t_reconfig_2 = threading.Thread(
        target=lambda: (agent.configure_workspace(repo_a), ro_order.append("reconfig2_done"))
    )
    t_reconfig_2.start()
    ro_release.set()
    t_ro.join(timeout=5.0)
    t_reconfig_2.join(timeout=5.0)
    assert ro_order == ["ro_start", "ro_end", "reconfig2_done"]

    # 12. Nested shared() access does not deadlock even when a writer is queued
    gate = agent._RuntimeLifecycleGate()
    with gate.shared():
        gate._waiting_writers += 1
        try:
            with gate.shared():
                assert gate._active_ops == 1
        finally:
            gate._waiting_writers -= 1
    assert gate._active_ops == 0


def test_clear_thread_service_behavior_isolation_and_persistence_errors(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from langchain_core.messages import AIMessage

    from agent.persistence import PersistenceError, WorkspaceIsolationError

    repo_a = tmp_path / "clear_svc_a"
    repo_b = tmp_path / "clear_svc_b"
    repo_a.mkdir()
    repo_b.mkdir()
    (repo_a / "keep.txt").write_text("keep me\n", encoding="utf-8")

    agent, _fake_model = _setup_workspace_agent(
        tmp_path,
        monkeypatch,
        [AIMessage(content="ok 1"), AIMessage(content="ok 2")],
    )
    agent.configure_workspace(repo_a)
    ctx_a = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_a is not None

    cfg_1 = agent.build_run_config(thread_id="svc-t1", runtime_context=ctx_a)
    cfg_2 = agent.build_run_config(thread_id="svc-t2", runtime_context=ctx_a)
    assert agent.run_turn_service("turn 1", cfg_1, runtime_context=ctx_a).status == "completed"
    assert agent.run_turn_service("turn 2", cfg_2, runtime_context=ctx_a).status == "completed"

    ctx_a.permission_store.allow("svc-t1", ("read_file", "{}"), workspace_id=ctx_a.workspace_id)
    ctx_a.runtime_trace_store.record(
        "svc-t1",
        turn_anchor="h1",
        event_type="llm_error",
        outcome="error",
        summary="err 1",
        workspace_id=ctx_a.workspace_id,
    )

    # 1. Service clears target thread and preserves workspace files & other threads
    res = agent.clear_thread_service(cfg_1, runtime_context=ctx_a)
    assert res.ok is True
    assert res.thread_id == "svc-t1"
    assert "svc-t1" in res.message
    assert agent.get_thread_diagnostics(cfg_1, runtime_context=ctx_a).thread.has_checkpoint is False
    assert not ctx_a.permission_store.allowed_for("svc-t1", workspace_id=ctx_a.workspace_id)
    assert not ctx_a.runtime_trace_store.get_events("svc-t1", workspace_id=ctx_a.workspace_id)
    assert agent.get_thread_diagnostics(cfg_2, runtime_context=ctx_a).thread.has_checkpoint is True
    assert (repo_a / "keep.txt").read_text(encoding="utf-8") == "keep me\n"

    # 2. Idempotent clear on already-cleared thread
    res_again = agent.clear_thread_service(cfg_1, runtime_context=ctx_a)
    assert res_again.ok is True

    # 3. PersistenceError propagates and retains in-memory permission & trace stores
    ctx_a.permission_store.allow("svc-t2", ("read_file", "{}"), workspace_id=ctx_a.workspace_id)
    ctx_a.runtime_trace_store.record(
        "svc-t2",
        turn_anchor="h2",
        event_type="llm_error",
        outcome="error",
        summary="err 2",
        workspace_id=ctx_a.workspace_id,
    )

    def _fail_delete(_tid: str) -> None:
        raise PersistenceError("disk delete failed")

    with monkeypatch.context() as mp:
        mp.setattr(ctx_a.checkpointer, "delete_thread", _fail_delete)
        with pytest.raises(PersistenceError, match="disk delete failed"):
            agent.clear_thread_service(cfg_2, runtime_context=ctx_a)
        assert ctx_a.permission_store.allowed_for("svc-t2", workspace_id=ctx_a.workspace_id)
        assert ctx_a.runtime_trace_store.get_events("svc-t2", workspace_id=ctx_a.workspace_id)

        # CLI wrapper catches PersistenceError and prints to console without clearing stores
        agent.clear_conversation("svc-t2", runtime_context=ctx_a)
        out = capsys.readouterr().out
        assert "disk delete failed" in out or "Persistence" in out
        assert ctx_a.permission_store.allowed_for("svc-t2", workspace_id=ctx_a.workspace_id)
        assert ctx_a.runtime_trace_store.get_events("svc-t2", workspace_id=ctx_a.workspace_id)

    # 4. Stale RuntimeContext & cross-workspace config fail with WorkspaceIsolationError
    agent.configure_workspace(repo_b)
    ctx_b = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_b is not None
    with pytest.raises(WorkspaceIsolationError):
        agent.clear_thread_service(cfg_2, runtime_context=ctx_a)
    with pytest.raises(WorkspaceIsolationError):
        agent.clear_thread_service(cfg_2, runtime_context=ctx_b)
