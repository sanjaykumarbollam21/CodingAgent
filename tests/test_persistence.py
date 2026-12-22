from __future__ import annotations

import importlib
import os
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent.persistence import (
    PersistenceError,
    create_sqlite_checkpointer,
    default_checkpoint_db_path,
)


def _setup_persistent_agent(
    base_dir: Path,
    workdir: Path,
    monkeypatch,
    side_effect,
    *,
    google_secret: str = "AIzaFakePersistKey1234567890",
):
    import langchain.chat_models as lcm

    import config as cfg_mod

    workdir.mkdir(parents=True, exist_ok=True)
    fake_cfg = cfg_mod.AppConfig(
        base_dir=base_dir,
        workdir=workdir,
        google_api_key=google_secret,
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


def test_sqlite_persistence_across_restart_conversation_plan_and_no_always_carryover(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    base_dir = tmp_path / "app_base"
    workdir = tmp_path / "target_repo"
    try:
        # Process 1: create plan + Always-approved write_file
        scripted1 = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "p1",
                        "name": "create_plan",
                        "args": {"goal": "Build demo", "steps": ["Create file", "Verify"]},
                    },
                    {
                        "id": "w1",
                        "name": "write_file",
                        "args": {"file_path": "hello.txt", "text": "v1\n"},
                    },
                ],
            ),
            AIMessage(content="Step 1 done."),
        ]
        agent1, _ = _setup_persistent_agent(
            base_dir, workdir, monkeypatch, lambda *_a, **_kw: scripted1.pop(0)
        )
        monkeypatch.setattr(agent1, "ask_permission", lambda _calls: ["always"])

        db_path = default_checkpoint_db_path(base_dir)
        assert db_path.is_file()
        # DB must live outside target workspace
        assert not (workdir / ".codingagent").exists()

        cfg1 = agent1.build_run_config("persist-t1")
        res1, _ = agent1._run_agent_turn("create hello.txt", cfg1, 0)
        assert res1 is not None
        assert (workdir / "hello.txt").read_text(encoding="utf-8") == "v1\n"
        agent1._close_active_checkpointer()

        # Process 2 (fresh module reload + fresh checkpointer on same DB)
        scripted2 = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "w2",
                        "name": "write_file",
                        "args": {"file_path": "hello.txt", "text": "v1\n"},
                    },
                ],
            ),
            AIMessage(content="Prompted again as expected."),
        ]
        agent2, _ = _setup_persistent_agent(
            base_dir, workdir, monkeypatch, lambda *_a, **_kw: scripted2.pop(0)
        )
        cfg2 = agent2.build_run_config("persist-t1")

        # Conversation, task plan, and change history survived restart
        snap = agent2.claude_code.get_state(cfg2)
        assert len(snap.values["messages"]) >= 3
        plan = agent2.get_thread_plan(cfg2)
        assert plan is not None and plan["goal"] == "Build demo"
        assert "[created] hello.txt" in agent2.get_thread_changes(cfg2)

        # Always approval MUST NOT survive restart
        prompted = {"count": 0}

        def ask_again(_calls):
            prompted["count"] += 1
            return ["yes"]

        monkeypatch.setattr(agent2, "ask_permission", ask_again)
        res2, _ = agent2._run_agent_turn("rewrite hello.txt", cfg2, 0)
        assert res2 is not None
        assert prompted["count"] == 1
        agent2._close_active_checkpointer()
    finally:
        os.chdir(orig_cwd)


def test_interrupted_approval_recovery_and_stale_file_rejection_across_restart(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    base_dir = tmp_path / "app_base"
    workdir = tmp_path / "repo"
    try:
        workdir.mkdir(parents=True)
        (workdir / "app.py").write_text("x = 1\n", encoding="utf-8")

        # Process 1: pause at human_review (interrupt) without resuming
        scripted1 = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "e_int",
                        "name": "edit_file",
                        "args": {"file_path": "app.py", "old_text": "x = 1", "new_text": "x = 2"},
                    }
                ],
            )
        ]
        agent1, _ = _setup_persistent_agent(
            base_dir, workdir, monkeypatch, lambda *_a, **_kw: scripted1.pop(0)
        )
        cfg1 = agent1.build_run_config("int-t1")
        paused = agent1.claude_code.invoke({"messages": [HumanMessage(content="edit app")]}, cfg1)
        assert "__interrupt__" in paused
        agent1._close_active_checkpointer()

        # Modify app.py externally while app is closed
        (workdir / "app.py").write_text("x = 999\n", encoding="utf-8")

        # Process 2: chat() detects pending approval on startup, prompts user, rejects stale write!
        scripted2 = [AIMessage(content="Saw stale file error.")]
        agent2, _ = _setup_persistent_agent(
            base_dir, workdir, monkeypatch, lambda *_a, **_kw: scripted2.pop(0)
        )
        prompted = {"count": 0}

        def approve_once(_calls):
            prompted["count"] += 1
            return ["yes"]

        monkeypatch.setattr(agent2, "ask_permission", approve_once)
        inputs = iter(["/exit"])
        monkeypatch.setattr(agent2.console, "input", lambda *_a, **_kw: next(inputs))

        agent2.chat(thread_id="int-t1")
        out = capsys.readouterr().out

        assert prompted["count"] == 1
        assert "Found pending tool approval(s) from an interrupted session" in out
        assert "Saw stale file error." in out
        # External file edit was preserved (stale snapshot rejected!)
        assert (workdir / "app.py").read_text(encoding="utf-8") == "x = 999\n"
        agent2._close_active_checkpointer()
    finally:
        os.chdir(orig_cwd)


def test_workspace_thread_isolation_and_clear_persistence(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    base_dir = tmp_path / "app_base"
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    try:
        scripted_a = [AIMessage(content="WS A t1"), AIMessage(content="WS A t2")]
        agent, _ = _setup_persistent_agent(
            base_dir, ws_a, monkeypatch, lambda *_a, **_kw: scripted_a.pop(0)
        )
        agent._run_agent_turn("msg a1", agent.build_run_config("shared-tid"), 0)
        agent._run_agent_turn("msg a2", agent.build_run_config("keep-tid"), 0)

        # Switch to ws_b with same thread ID 'shared-tid' -> must have empty history
        ws_b.mkdir(parents=True)
        agent.configure_workspace(ws_b, load_env_file=False)
        snap_b = agent.claude_code.get_state(agent.build_run_config("shared-tid"))
        assert not snap_b.values

        # Switch back to ws_a, clear 'shared-tid', reload and confirm 'keep-tid' survives
        agent.configure_workspace(ws_a, load_env_file=False)
        agent.clear_conversation("shared-tid")
        agent._close_active_checkpointer()

        agent_reloaded, _ = _setup_persistent_agent(
            base_dir, ws_a, monkeypatch, lambda *_a, **_kw: AIMessage(content="ok")
        )
        assert not agent_reloaded.claude_code.get_state(agent_reloaded.build_run_config("shared-tid")).values
        assert len(agent_reloaded.claude_code.get_state(agent_reloaded.build_run_config("keep-tid")).values["messages"]) >= 2
        agent_reloaded._close_active_checkpointer()
    finally:
        os.chdir(orig_cwd)


def test_corrupted_checkpoint_and_unwritable_db_raise_persistence_error_no_fallback(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    base_dir = tmp_path / "app_base"
    workdir = tmp_path / "ws"
    try:
        # 1. Unwritable DB path (a regular file blocks directory creation) -> PersistenceError
        blocking_file = tmp_path / "not_a_dir"
        blocking_file.write_text("block", encoding="utf-8")
        with pytest.raises(PersistenceError):
            create_sqlite_checkpointer(
                db_path=blocking_file / "checkpoints.db",
                workspace_id="ws-test",
            )

        # 2. Corrupted checkpoint row raises PersistenceError cleanly in chat() without fallback
        agent, _ = _setup_persistent_agent(
            base_dir, workdir, monkeypatch, lambda *_a, **_kw: AIMessage(content="hi")
        )
        cfg = agent.build_run_config("corrupt-tid")
        agent._run_agent_turn("hello", cfg, 0)
        db_path = default_checkpoint_db_path(base_dir)
        agent._close_active_checkpointer()

        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("UPDATE checkpoints SET checkpoint = X'DEADBEEF'")
            conn.commit()
        finally:
            conn.close()

        agent2, _ = _setup_persistent_agent(
            base_dir, workdir, monkeypatch, lambda *_a, **_kw: AIMessage(content="hi")
        )
        with pytest.raises(PersistenceError):
            agent2.claude_code.get_state(agent2.build_run_config("corrupt-tid"))

        inputs = iter(["/exit"])
        monkeypatch.setattr(agent2.console, "input", lambda *_a, **_kw: next(inputs))
        agent2.chat(thread_id="corrupt-tid")
        out = capsys.readouterr().out
        assert "Persistence error:" in out
        agent2._close_active_checkpointer()
    finally:
        os.chdir(orig_cwd)


def test_interrupted_tools_node_does_not_auto_execute_without_confirmation(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    base_dir = tmp_path / "app_base"
    workdir = tmp_path / "ws"
    try:
        agent, _ = _setup_persistent_agent(
            base_dir, workdir, monkeypatch, lambda *_a, **_kw: AIMessage(content="ok")
        )
        cfg = agent.build_run_config("mid-tools")
        # Simulate checkpoint paused right before 'tools' node
        agent.claude_code.update_state(
            cfg,
            {
                "messages": [
                    HumanMessage(content="run cmd", id="h1"),
                    AIMessage(
                        content="",
                        tool_calls=[{"id": "t_1", "name": "terminal", "args": {"commands": "echo SHOULD_NOT_RUN"}}],
                    ),
                ]
            },
            as_node="human_review",
        )
        snap = agent.claude_code.get_state(cfg)
        assert "tools" in (snap.next or ())

        # Decline resuming interrupted tool execution -> must NOT run terminal
        monkeypatch.setattr(
            agent,
            "TOOL_NODE",
            MagicMock(side_effect=AssertionError("TOOL_NODE must not auto-execute")),
        )
        inputs = iter(["n", "/exit"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))
        agent.chat(thread_id="mid-tools")
        out = capsys.readouterr().out

        assert "Interrupted Tool Execution" in out
        assert "Pending tool execution was NOT resumed" in out
        agent._close_active_checkpointer()
    finally:
        os.chdir(orig_cwd)


def test_startup_recovery_handles_keyboard_interrupt_gracefully(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    base_dir = tmp_path / "app_base"
    workdir = tmp_path / "target_repo"
    try:
        # 1) KeyboardInterrupt during pending approval recovery
        scripted = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "w_ki",
                        "name": "write_file",
                        "args": {"file_path": "ki.txt", "text": "hi\n"},
                    }
                ],
            ),
        ]
        agent1, _ = _setup_persistent_agent(
            base_dir, workdir, monkeypatch, lambda *_a, **_kw: scripted.pop(0)
        )
        cfg1 = agent1.build_run_config("ki-approval")
        agent1.claude_code.invoke({"messages": [HumanMessage(content="write ki.txt")]}, cfg1)
        monkeypatch.setattr(agent1, "ask_permission", lambda _calls: (_ for _ in ()).throw(KeyboardInterrupt()))
        shown1 = agent1._inspect_and_recover_session(cfg1, "ki-approval")
        out1 = capsys.readouterr().out
        assert isinstance(shown1, int)
        assert "Session recovery interrupted by user." in out1
        agent1._close_active_checkpointer()

        # 2) KeyboardInterrupt during interrupted 'tools' node recovery
        agent2, _ = _setup_persistent_agent(
            base_dir, workdir, monkeypatch, lambda *_a, **_kw: AIMessage(content="done")
        )
        cfg2 = agent2.build_run_config("ki-tools")
        agent2.claude_code.update_state(
            cfg2,
            {
                "messages": [
                    HumanMessage(content="run cmd", id="h_ki"),
                    AIMessage(
                        content="",
                        tool_calls=[{"id": "t_ki", "name": "terminal", "args": {"commands": "echo hi"}}],
                    ),
                ]
            },
            as_node="human_review",
        )
        monkeypatch.setattr(agent2.console, "input", lambda *_a, **_kw: "y")
        orig_invoke = agent2.claude_code.invoke

        def _ki_on_resume(inp, config, *args, **kwargs):
            if inp is None:
                raise KeyboardInterrupt()
            return orig_invoke(inp, config, *args, **kwargs)

        monkeypatch.setattr(agent2.claude_code, "invoke", _ki_on_resume)
        shown2 = agent2._inspect_and_recover_session(cfg2, "ki-tools")
        out2 = capsys.readouterr().out
        assert isinstance(shown2, int)
        assert "Session recovery interrupted by user." in out2
        agent2._close_active_checkpointer()
    finally:
        os.chdir(orig_cwd)


def test_sqlite_saver_close_ignores_sqlite_error_but_propagates_unexpected() -> None:
    import sqlite3
    from unittest.mock import MagicMock

    from agent.persistence import WorkspaceScopedSqliteSaver

    mock_conn = MagicMock(spec=sqlite3.Connection)
    mock_conn.close.side_effect = sqlite3.OperationalError("already closed")
    saver = WorkspaceScopedSqliteSaver("ws-close-test", mock_conn)
    saver.close()
    assert mock_conn.close.call_count == 1

    mock_conn2 = MagicMock(spec=sqlite3.Connection)
    mock_conn2.close.side_effect = RuntimeError("unexpected close failure")
    saver2 = WorkspaceScopedSqliteSaver("ws-close-test-2", mock_conn2)
    with pytest.raises(RuntimeError, match="unexpected close failure"):
        saver2.close()


def test_startup_recovery_propagates_workspace_isolation_error(
    tmp_path: Path, monkeypatch
) -> None:
    from agent.persistence import WorkspaceIsolationError

    orig_cwd = Path.cwd()
    try:
        ws = tmp_path / "ws_iso_startup"
        agent, _ = _setup_persistent_agent(tmp_path, ws, monkeypatch, [])
        cfg = agent.build_run_config("iso-startup-thread")

        def _raise_iso(*_args, **_kwargs):
            raise WorkspaceIsolationError("cross-workspace access")

        monkeypatch.setattr(agent.claude_code, "get_state", _raise_iso)
        with pytest.raises(WorkspaceIsolationError, match="cross-workspace access"):
            agent._inspect_and_recover_session(cfg, "iso-startup-thread")
        agent._close_active_checkpointer()
    finally:
        os.chdir(orig_cwd)


def test_phase15_4_lockfile_consistency_and_ci_alignment() -> None:
    import re

    root = Path(__file__).resolve().parent.parent
    lock_lines = (root / "requirements.lock").read_text(encoding="utf-8").splitlines()
    locked: dict[str, str] = {}
    for line in lock_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s]+)$", stripped)
        assert m is not None, f"Unpinned or malformed lockfile line: {line!r}"
        locked[m.group(1).lower().replace("_", "-")] = m.group(2)

    for req_file in ("requirements.txt", "requirements-dev.txt"):
        for raw in (root / req_file).read_text(encoding="utf-8").splitlines():
            item = raw.strip()
            if not item or item.startswith(("#", "-r ")):
                continue
            pkg_name = re.split(r"[<>=!~]", item, maxsplit=1)[0].strip().lower().replace("_", "-")
            assert pkg_name in locked, f"{pkg_name} from {req_file} missing from requirements.lock"

    ci_text = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "requirements.lock" in ci_text
    assert "pip check" in ci_text


def test_phase15_4_persistence_state_permissions_and_oserror_safety(
    tmp_path: Path, monkeypatch
) -> None:
    from agent.persistence import (
        _harden_state_permissions,
        create_sqlite_checkpointer,
        default_checkpoint_db_path,
    )

    db_path = default_checkpoint_db_path(tmp_path)
    saver = create_sqlite_checkpointer(db_path=db_path, workspace_id="ws-perm-1")
    saver.close()
    assert db_path.exists()

    # Simulate sidecar files and chmod failure safety
    wal = db_path.with_name(f"{db_path.name}-wal")
    shm = db_path.with_name(f"{db_path.name}-shm")
    wal.write_bytes(b"")
    shm.write_bytes(b"")

    monkeypatch.setattr(os, "name", "posix")
    seen_chmods: list[tuple[str, int]] = []

    def _fake_chmod(path, mode):
        seen_chmods.append((str(path), mode))
        if str(path) == str(wal):
            raise OSError("simulated chmod failure")

    monkeypatch.setattr(os, "chmod", _fake_chmod)
    _harden_state_permissions(db_path)

    assert (str(db_path.parent), 0o700) in seen_chmods
    assert (str(db_path), 0o600) in seen_chmods
    assert (str(shm), 0o600) in seen_chmods
