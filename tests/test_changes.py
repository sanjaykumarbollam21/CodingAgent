from __future__ import annotations

import importlib
import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage

from agent.changes import (
    MAX_CHANGE_OUTPUT_CHARS,
    MAX_TRACKED_FILES_PER_TURN,
    FileChangeRecord,
    TurnChangeState,
    format_turn_changes,
    record_file_change,
    record_untracked_execution,
    sync_turn_change_state,
)
from tools.filesystem import FileSnapshot


def _snap(rel_path: str, status: str, sha: str = "", size: int = 0) -> FileSnapshot:
    return FileSnapshot(
        rel_path=rel_path,
        status=status,  # type: ignore[arg-type]
        sha256=sha,
        size=size,
    )


def _setup_agent(tmp_path: Path, monkeypatch, side_effect, *, google_secret: str = "AIzaFakeChangesTestKey1234567890"):
    import langchain.chat_models as lcm

    import config as cfg_mod

    workdir = tmp_path / "ws"
    workdir.mkdir(parents=True, exist_ok=True)
    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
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
    return skyre, workdir, bound_model


def test_change_state_create_modify_unchanged_revert_and_merge() -> None:
    turn1 = [HumanMessage(content="update files", id="h1")]
    cs = sync_turn_change_state(None, turn1)
    assert cs.changes == ()
    assert format_turn_changes(cs) == "No files were modified by the agent in the current turn."

    # 1. Create new file
    cs = record_file_change(
        cs,
        rel_path="src/new.py",
        tool_name="write_file",
        before_snapshot=_snap("src/new.py", "missing", "", 0),
        after_snapshot=_snap("src/new.py", "existing", "sha_new_1", 25),
    )
    assert cs.changes[0].operation == "created"
    assert cs.changes[0].edit_count == 1

    # Subsequent edit on created file keeps it 'created', preserves before_size=0, increments edit_count
    cs = record_file_change(
        cs,
        rel_path="src/new.py",
        tool_name="edit_file",
        before_snapshot=_snap("src/new.py", "existing", "sha_new_1", 25),
        after_snapshot=_snap("src/new.py", "existing", "sha_new_2", 40),
    )
    assert len(cs.changes) == 1
    assert cs.changes[0].operation == "created"
    assert cs.changes[0].before_status == "missing"
    assert cs.changes[0].before_size == 0
    assert cs.changes[0].after_size == 40
    assert cs.changes[0].edit_count == 2
    assert cs.changes[0].tool_names == ("write_file", "edit_file")

    # 2. Existing file: edit then revert back to original sha256 -> net 'unchanged'
    cs = record_file_change(
        cs,
        rel_path="app.py",
        tool_name="edit_file",
        before_snapshot=_snap("app.py", "existing", "sha_orig", 100),
        after_snapshot=_snap("app.py", "existing", "sha_mod", 112),
    )
    assert cs.changes[1].operation == "modified"
    cs = record_file_change(
        cs,
        rel_path="app.py",
        tool_name="edit_file",
        before_snapshot=_snap("app.py", "existing", "sha_mod", 112),
        after_snapshot=_snap("app.py", "existing", "sha_orig", 100),
    )
    assert cs.changes[1].operation == "unchanged"
    assert cs.changes[1].edit_count == 2
    assert cs.changes[1].before_sha256 == "sha_orig"
    assert cs.changes[1].after_sha256 == "sha_orig"

    # 3. Untracked execution notice
    cs = record_untracked_execution(cs, "terminal")
    cs = record_untracked_execution(cs, "run_pytest")
    cs = record_untracked_execution(cs, "read_file")  # ignored
    assert cs.untracked_exec_tools == ("terminal", "run_pytest")

    rendered = format_turn_changes(cs)
    assert "[created] src/new.py (0B -> 40B; write_file, edit_file; 2 edits)" in rendered
    assert "[unchanged] app.py (100B -> 100B; edit_file; 2 edits; reverted to original content)" in rendered
    assert "terminal, run_pytest also ran in this turn" in rendered

    # 4. Serialization round-trip and turn-anchor isolation
    round_trip = TurnChangeState.from_dict(cs.to_dict(), expected_anchor=cs.turn_anchor)
    assert round_trip == cs

    turn2 = [*turn1, AIMessage(content="done"), HumanMessage(content="next task", id="h2")]
    reset_cs = sync_turn_change_state(cs.to_dict(), turn2)
    assert reset_cs.changes == ()
    assert reset_cs.untracked_exec_tools == ()
    assert reset_cs.turn_anchor != cs.turn_anchor

    # Corrupted payloads fail safely
    assert FileChangeRecord.from_dict("bad") is None
    assert TurnChangeState.from_dict("bad").changes == ()


def test_change_state_bounds_and_redaction() -> None:
    cs = TurnChangeState(turn_anchor="0:h1")
    for idx in range(MAX_TRACKED_FILES_PER_TURN + 5):
        name = f"pkg/file_{idx:03d}_{'x' * 80}.py"
        cs = record_file_change(
            cs,
            rel_path=name,
            tool_name="write_file",
            before_snapshot=_snap(name, "missing", "", 0),
            after_snapshot=_snap(name, "existing", f"sha_{idx}", 10),
        )
    assert len(cs.changes) == MAX_TRACKED_FILES_PER_TURN
    assert cs.truncated is True

    # Redacts secrets and .env* tokens cleanly and caps output length
    secret_cs = TurnChangeState(
        turn_anchor="0:h1",
        changes=(
            FileChangeRecord(
                rel_path="dir/.env.local/AIzaSecretToken123456789012345.txt",
                operation="modified",
                before_status="existing",
                after_status="existing",
                before_sha256="a",
                after_sha256="b",
                before_size=5,
                after_size=8,
                tool_names=("edit_file",),
                edit_count=1,
            ),
        ),
    )
    out = format_turn_changes(secret_cs)
    assert ".env.local" not in out
    assert "AIzaSecretToken123456789012345" not in out
    assert "[protected-env]" in out
    assert "[REDACTED]" in out

    bounded = format_turn_changes(cs)
    assert len(bounded) <= MAX_CHANGE_OUTPUT_CHARS


def test_graph_and_cli_changes_isolation_denial_always_and_git_separation(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    try:
        scripted: list[AIMessage] = []
        agent, workdir, bound_model = _setup_agent(tmp_path, monkeypatch, lambda *_a, **_kw: scripted.pop(0))

        # Initialize a Git repo with a pre-existing dirty user file
        subprocess.run(["git", "init", "-b", "main"], cwd=workdir, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "config", "user.name", "Tester"], cwd=workdir, check=True)
        subprocess.run(["git", "config", "user.email", "t@example.local"], cwd=workdir, check=True)
        (workdir / "user_dirty.py").write_text("x = 1\n", encoding="utf-8")
        (workdir / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=workdir, check=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=workdir, check=True, stdout=subprocess.DEVNULL)
        # Pre-existing user modification outside agent
        (workdir / "user_dirty.py").write_text("x = 999\n", encoding="utf-8")

        # Turn 1: write notes.txt (Always), then batch with append, edit app.py, failed missing.py, denied denied.txt -> stops at approval_denied
        scripted[:] = [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c_w1", "name": "write_file", "args": {"file_path": "notes.txt", "text": "hello\n"}},
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c_w1_app", "name": "write_file", "args": {"file_path": "notes.txt", "text": "more\n", "append": True}},
                    {"id": "c_e1", "name": "edit_file", "args": {"file_path": "app.py", "old_text": "'hi'", "new_text": "'hello'"}},
                    {"id": "c_fail", "name": "edit_file", "args": {"file_path": "missing.py", "old_text": "a", "new_text": "b"}},
                    {"id": "c_deny", "name": "write_file", "args": {"file_path": "denied.txt", "text": "no"}},
                ],
            ),
        ]

        # 1st interrupt: c_w1 -> Always; 2nd interrupt: c_w1_app, c_e1, c_fail, c_deny -> yes, yes, yes, no
        decisions_iter = iter([["always"], ["yes", "yes", "yes", "no"]])
        monkeypatch.setattr(agent, "ask_permission", lambda _calls: next(decisions_iter))

        cfg = agent.build_run_config("t-changes")
        res, _ = agent._run_agent_turn("make edits", cfg, 0)
        assert res is not None
        assert res["messages"][-1].content == "I did not proceed with the action you declined. What would you like me to do next?"

        changes_text = agent.get_thread_changes(cfg)
        assert "[created] notes.txt" in changes_text
        assert "2 edits" in changes_text
        assert "[modified] app.py" in changes_text
        # Pre-existing dirty user file, failed edit, and denied write MUST NOT appear
        assert "user_dirty.py" not in changes_text
        assert "missing.py" not in changes_text
        assert "denied.txt" not in changes_text

        # Follow-up user turn on the same thread runs terminal command and notes side effect
        scripted[:] = [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c_term", "name": "terminal", "args": {"commands": "python -c \"print('ok')\""}},
                ],
            ),
            AIMessage(content="Finished terminal check."),
        ]
        decisions_term = iter([["yes"]])
        monkeypatch.setattr(agent, "ask_permission", lambda _calls: next(decisions_term))
        res_term, _ = agent._run_agent_turn("run terminal check", cfg, 0)
        assert res_term is not None
        assert res_term["messages"][-1].content == "Finished terminal check."
        assert "terminal also ran in this turn" in agent.get_thread_changes(cfg)

        # Test Always-approved repeat on identical write_file in a new turn (Turn 2)
        scripted[:] = [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c_w1_again", "name": "write_file", "args": {"file_path": "notes.txt", "text": "hello\n"}},
                ],
            ),
            AIMessage(content="Replaced notes.txt without re-prompting."),
        ]
        # ask_permission should NOT be called for c_w1_again because "always" was granted in Turn 1
        monkeypatch.setattr(
            agent,
            "ask_permission",
            lambda _calls: (_ for _ in ()).throw(AssertionError("Should not re-prompt Always-approved write_file")),
        )
        res2, _ = agent._run_agent_turn("rewrite notes", cfg, 0)
        assert res2 is not None
        turn2_changes = agent.get_thread_changes(cfg)
        assert "[modified] notes.txt" in turn2_changes
        assert "app.py" not in turn2_changes  # Turn 1 edit did not leak into Turn 2
        assert "terminal" not in turn2_changes

        # Turn 3: no tool calls -> /changes resets cleanly and never invokes LLM
        scripted[:] = [AIMessage(content="Pure text answer.")]
        agent._run_agent_turn("just answer", cfg, 0)
        assert agent.get_thread_changes(cfg) == "No files were modified by the agent in the current turn."

        # Verify /changes slash command works locally in chat() without invoking LLM
        calls_before = bound_model.invoke.call_count
        inputs = iter(["/changes", "/exit"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))
        agent.chat(thread_id="t-changes")
        out = capsys.readouterr().out
        assert bound_model.invoke.call_count == calls_before
        assert "Turn File Changes" in out
        assert "No files were modified by the agent in the current turn." in out
    finally:
        os.chdir(orig_cwd)


def test_rollback_unit_restore_delete_external_mod_missing_outside_and_unchanged(
    tmp_path: Path,
) -> None:
    from agent.changes import execute_rollback, prepare_rollback
    from tools.filesystem import capture_file_snapshot_and_text

    workdir = tmp_path / "ws"
    outside = tmp_path / "outside.txt"
    workdir.mkdir()
    outside.write_text("do not touch\n", encoding="utf-8")

    # Existing file modified by agent
    mod_file = workdir / "mod.py"
    mod_file.write_text("x = 1\n", encoding="utf-8")
    b_mod, b_mod_txt = capture_file_snapshot_and_text(
        workdir, "mod.py", read_text=True, normalize_newlines=False
    )
    mod_file.write_text("x = 2\n", encoding="utf-8")
    a_mod, _ = capture_file_snapshot_and_text(workdir, "mod.py", read_text=False)

    # New file created by agent
    new_file = workdir / "created.py"
    b_new, _ = capture_file_snapshot_and_text(workdir, "created.py", read_text=False)
    new_file.write_text("y = 9\n", encoding="utf-8")
    a_new, _ = capture_file_snapshot_and_text(workdir, "created.py", read_text=False)

    # Unchanged file
    same_file = workdir / "same.py"
    same_file.write_text("z = 0\n", encoding="utf-8")
    b_same, b_same_txt = capture_file_snapshot_and_text(workdir, "same.py", read_text=True)
    a_same, _ = capture_file_snapshot_and_text(workdir, "same.py", read_text=False)

    cs = TurnChangeState(turn_anchor="0:h1")
    cs = record_file_change(
        cs, rel_path="mod.py", tool_name="edit_file",
        before_snapshot=b_mod, after_snapshot=a_mod, before_content=b_mod_txt,
    )
    cs = record_file_change(
        cs, rel_path="created.py", tool_name="write_file",
        before_snapshot=b_new, after_snapshot=a_new,
    )
    cs = record_file_change(
        cs, rel_path="same.py", tool_name="write_file",
        before_snapshot=b_same, after_snapshot=a_same, before_content=b_same_txt,
    )

    # Unchanged file refused
    plan_same = prepare_rollback(workdir, cs, "same.py")
    assert plan_same.allowed is False
    assert "unchanged" in plan_same.reason.lower()

    # Outside workspace paths refused (both traversal and absolute external path)
    plan_out = prepare_rollback(workdir, cs, "../outside.txt")
    assert plan_out.allowed is False
    assert "path traversal" in plan_out.reason.lower()
    plan_abs = prepare_rollback(workdir, cs, str(outside))
    assert plan_abs.allowed is False
    assert "outside the workspace" in plan_abs.reason.lower()
    assert outside.read_text(encoding="utf-8") == "do not touch\n"

    # External modification refused without touching file
    mod_file.write_text("x = 999\n", encoding="utf-8")
    ok_ext, msg_ext, cs_after_ext = execute_rollback(workdir, cs, "mod.py")
    assert ok_ext is False
    assert "externally" in msg_ext.lower()
    assert mod_file.read_text(encoding="utf-8") == "x = 999\n"
    assert cs_after_ext == cs

    # Restore mod.py back to agent after-state -> rollback succeeds
    mod_file.write_text("x = 2\n", encoding="utf-8")
    ok_mod, msg_mod, cs = execute_rollback(workdir, cs, "mod.py")
    assert ok_mod is True
    assert "previous contents" in msg_mod.lower()
    assert mod_file.read_text(encoding="utf-8") == "x = 1\n"
    assert cs.changes[0].operation == "rolled_back"

    # Second rollback on already rolled-back file is refused
    ok_again, msg_again, _ = execute_rollback(workdir, cs, "mod.py")
    assert ok_again is False
    assert "already rolled back" in msg_again.lower()

    # Delete agent-created file while it still matches recorded after-snapshot
    ok_del, msg_del, cs = execute_rollback(workdir, cs, "created.py")
    assert ok_del is True
    assert "deleted" in msg_del.lower()
    assert not new_file.exists()
    assert cs.changes[1].operation == "rolled_back"
    assert cs.changes[1].after_status == "missing"

    # Missing file on a separate created entry is refused
    missing_target = workdir / "gone.py"
    b_gone, _ = capture_file_snapshot_and_text(workdir, "gone.py", read_text=False)
    missing_target.write_text("gone = 1\n", encoding="utf-8")
    a_gone, _ = capture_file_snapshot_and_text(workdir, "gone.py", read_text=False)
    cs = record_file_change(
        cs, rel_path="gone.py", tool_name="write_file",
        before_snapshot=b_gone, after_snapshot=a_gone,
    )
    missing_target.unlink()
    ok_miss, msg_miss, _ = execute_rollback(workdir, cs, "gone.py")
    assert ok_miss is False
    assert "missing" in msg_miss.lower()

    summary = format_turn_changes(cs)
    assert "[rolled_back] mod.py" in summary
    assert "rolled back to original state" in summary
    assert "[rolled_back] created.py" in summary
    assert "rolled back (deleted)" in summary


def test_cli_rollback_confirmation_always_isolation_and_multi_file_selection(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    try:
        scripted: list[AIMessage] = []
        agent, workdir, bound_model = _setup_agent(
            tmp_path, monkeypatch, lambda *_a, **_kw: scripted.pop(0)
        )
        (workdir / "a.py").write_text("val = 'before'\n", encoding="utf-8")

        # Turn 1: Always-approve write_file on b.py, and approve edit_file on a.py
        scripted[:] = [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c_b", "name": "write_file", "args": {"file_path": "b.py", "text": "created = 1\n"}},
                    {"id": "c_a", "name": "edit_file", "args": {"file_path": "a.py", "old_text": "'before'", "new_text": "'after'"}},
                ],
            ),
            AIMessage(content="Edited a.py and created b.py."),
        ]
        monkeypatch.setattr(agent, "ask_permission", lambda _calls: ["always", "yes"])

        cfg = agent.build_run_config("t-rb")
        res, _ = agent._run_agent_turn("change two files", cfg, 0)
        assert res is not None
        assert (workdir / "a.py").read_text(encoding="utf-8") == "val = 'after'\n"
        assert (workdir / "b.py").read_text(encoding="utf-8") == "created = 1\n"

        # Verify /rollback with no args lists both files without calling LLM
        # Verify /rollback b.py with "n" cancels even though b.py had "Always" for write_file
        # Verify /rollback a.py with "y" restores only a.py, leaving b.py intact
        # Verify /rollback ../escape.py refuses outside-workspace path
        calls_before = bound_model.invoke.call_count
        inputs = iter([
            "/rollback",
            "/rollback b.py",
            "n",
            "/rollback a.py",
            "y",
            "/rollback ../escape.py",
            "/changes",
            "/exit",
        ])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))

        agent.chat(thread_id="t-rb")
        out = capsys.readouterr().out

        assert bound_model.invoke.call_count == calls_before
        assert "Use /rollback <file_path>" in out
        assert "Confirm Rollback" in out
        assert "Rollback cancelled." in out
        assert "Rolled back 'a.py' to its previous contents." in out
        assert "Rollback Refused" in out
        assert "path traversal" in out.lower()

        # a.py was restored, b.py was untouched
        assert (workdir / "a.py").read_text(encoding="utf-8") == "val = 'before'\n"
        assert (workdir / "b.py").read_text(encoding="utf-8") == "created = 1\n"

        # /changes reflects rolled_back for a.py and created for b.py
        changes_after = agent.get_thread_changes(cfg)
        assert "[rolled_back] a.py" in changes_after
        assert "[created] b.py" in changes_after
    finally:
        os.chdir(orig_cwd)


def test_rollback_persistence_error_reports_disk_success_and_checkpoint_failure(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    try:
        scripted: list[AIMessage] = []
        agent, workdir, _ = _setup_agent(
            tmp_path, monkeypatch, lambda *_a, **_kw: scripted.pop(0)
        )
        (workdir / "a.py").write_text("val = 'before'\n", encoding="utf-8")
        scripted[:] = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c_a",
                        "name": "edit_file",
                        "args": {"file_path": "a.py", "old_text": "'before'", "new_text": "'after'"},
                    }
                ],
            ),
            AIMessage(content="Edited a.py."),
        ]
        monkeypatch.setattr(agent, "ask_permission", lambda _calls: ["yes"])
        res, _ = agent._run_agent_turn("edit a.py", agent.build_run_config("t-rb-err"), 0)
        assert res is not None
        assert (workdir / "a.py").read_text(encoding="utf-8") == "val = 'after'\n"

        def _fail_update_state(*_a, **_kw):
            raise agent.PersistenceError("checkpoint write failed")

        monkeypatch.setattr(agent.claude_code, "update_state", _fail_update_state)
        inputs = iter(["/rollback a.py", "y", "/exit"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))

        agent.chat(thread_id="t-rb-err")
        out = " ".join(capsys.readouterr().out.split())

        assert (workdir / "a.py").read_text(encoding="utf-8") == "val = 'before'\n"
        assert "Rolled back 'a.py' to its previous contents." in out
        assert "File rollback succeeded on disk, but checkpoint state could not be updated" in out
        assert "Goodbye!" in out
    finally:
        os.chdir(orig_cwd)


def test_rollback_preserves_crlf_lf_and_mixed_line_endings_and_sha256(
    tmp_path: Path, monkeypatch
) -> None:
    import hashlib

    from agent.changes import execute_rollback, sync_turn_change_state

    orig_cwd = Path.cwd()
    try:
        samples = {
            "crlf.txt": b"line1\r\nline2\r\nline3\r\n",
            "lf.txt": b"line1\nline2\nline3\n",
            "mixed.txt": b"line1\r\nline2\nline3\r\n",
        }
        scripted: list[AIMessage] = []
        agent, workdir, _ = _setup_agent(
            tmp_path, monkeypatch, lambda *_a, **_kw: scripted.pop(0)
        )
        for fname, raw_bytes in samples.items():
            (workdir / fname).write_bytes(raw_bytes)

        scripted[:] = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"e_{idx}",
                        "name": "edit_file",
                        "args": {"file_path": fname, "old_text": "line2", "new_text": "line2_edited"},
                    }
                    for idx, fname in enumerate(samples)
                ],
            ),
            AIMessage(content="Edited all three files."),
        ]
        monkeypatch.setattr(agent, "ask_permission", lambda calls: ["yes"] * len(calls))
        cfg = agent.build_run_config("t-line-endings")
        res, _ = agent._run_agent_turn("edit line-ending files", cfg, 0)
        assert res is not None

        snap = agent.claude_code.get_state(cfg)
        cs = sync_turn_change_state(snap.values.get("change_state"), snap.values.get("messages", []))

        for fname, expected_bytes in samples.items():
            ok, msg, cs = execute_rollback(workdir, cs, fname)
            assert ok is True, msg
            restored_bytes = (workdir / fname).read_bytes()
            assert restored_bytes == expected_bytes
            assert b"\r\r\n" not in restored_bytes
            rec = next(r for r in cs.changes if r.rel_path == fname)
            assert rec.operation == "rolled_back"
            assert rec.after_size == len(expected_bytes)
            assert rec.after_sha256 == hashlib.sha256(expected_bytes).hexdigest()
            assert rec.after_size == rec.before_size
            assert rec.after_sha256 == rec.before_sha256
    finally:
        os.chdir(orig_cwd)


def test_rollback_sha256_verification_failure_fails_closed(
    tmp_path: Path, monkeypatch
) -> None:
    import hashlib

    import agent.changes as changes_mod
    from agent.changes import FileChangeRecord, TurnChangeState, execute_rollback
    from tools.filesystem import capture_file_snapshot_and_text

    # 1) Pre-write SHA-256 mismatch refuses without touching disk
    f1 = tmp_path / "pre_mismatch.txt"
    f1.write_bytes(b"edited\r\n")
    after_snap1, _ = capture_file_snapshot_and_text(tmp_path, "pre_mismatch.txt", read_text=False)
    rec1 = FileChangeRecord(
        rel_path="pre_mismatch.txt",
        operation="modified",
        before_status="existing",
        after_status="existing",
        before_sha256="0" * 64,
        after_sha256=after_snap1.sha256,
        before_size=10,
        after_size=after_snap1.size,
        before_st_dev=after_snap1.st_dev,
        before_st_ino=after_snap1.st_ino,
        after_st_dev=after_snap1.st_dev,
        after_st_ino=after_snap1.st_ino,
        before_content="original\r\n",
    )
    st1 = TurnChangeState(turn_anchor="a1", changes=(rec1,))
    ok1, msg1, out_st1 = execute_rollback(tmp_path, st1, "pre_mismatch.txt")
    assert ok1 is False
    assert "does not match the original snapshot SHA-256" in msg1
    assert f1.read_bytes() == b"edited\r\n"
    assert out_st1.changes[0].operation == "modified"

    # 2) Post-write SHA-256 mismatch (e.g., external edit between os.replace and post_snap)
    #    must fail closed, NOT overwrite disk, and NOT mark rolled_back.
    f2 = tmp_path / "post_ext_after_replace.txt"
    f2.write_bytes(b"edited_v2\r\n")
    after_snap2, _ = capture_file_snapshot_and_text(tmp_path, "post_ext_after_replace.txt", read_text=False)
    orig_bytes2 = b"original_v2\r\n"
    rec2 = FileChangeRecord(
        rel_path="post_ext_after_replace.txt",
        operation="modified",
        before_status="existing",
        after_status="existing",
        before_sha256=hashlib.sha256(orig_bytes2).hexdigest(),
        after_sha256=after_snap2.sha256,
        before_size=len(orig_bytes2),
        after_size=after_snap2.size,
        before_st_dev=after_snap2.st_dev,
        before_st_ino=after_snap2.st_ino,
        after_st_dev=after_snap2.st_dev,
        after_st_ino=after_snap2.st_ino,
        before_content="original_v2\r\n",
    )
    st2 = TurnChangeState(turn_anchor="a2", changes=(rec2,))

    orig_atomic = changes_mod._atomic_write_text

    def _external_edit_after_replace(resolved, text, resolved_workdir, **kwargs):
        orig_atomic(resolved, text, resolved_workdir, **kwargs)
        # External process modifies the file right after os.replace(), before post_snap capture
        f2.write_bytes(b"EXTERNAL_AFTER_REPLACE\r\n")

    monkeypatch.setattr(changes_mod, "_atomic_write_text", _external_edit_after_replace)
    ok2, msg2, out_st2 = execute_rollback(tmp_path, st2, "post_ext_after_replace.txt")
    assert ok2 is False
    assert "left untouched" in msg2
    assert "post_ext_after_replace.txt" in msg2
    assert f2.read_bytes() == b"EXTERNAL_AFTER_REPLACE\r\n"
    assert out_st2.changes[0].operation == "modified"


def test_rollback_refuses_external_modification_between_validation_and_write(
    tmp_path: Path, monkeypatch
) -> None:
    import hashlib

    import agent.changes as changes_mod
    from agent.changes import FileChangeRecord, TurnChangeState, execute_rollback
    from tools.filesystem import capture_file_snapshot_and_text

    # Case A: External edit between prepare_rollback() and pre_rollback_snap capture
    f1 = tmp_path / "race_a.txt"
    f1.write_bytes(b"edited_a\r\n")
    snap_a, _ = capture_file_snapshot_and_text(tmp_path, "race_a.txt", read_text=False)
    orig_a = b"original_a\r\n"
    rec_a = FileChangeRecord(
        rel_path="race_a.txt",
        operation="modified",
        before_status="existing",
        after_status="existing",
        before_sha256=hashlib.sha256(orig_a).hexdigest(),
        after_sha256=snap_a.sha256,
        before_size=len(orig_a),
        after_size=snap_a.size,
        before_st_dev=snap_a.st_dev,
        before_st_ino=snap_a.st_ino,
        after_st_dev=snap_a.st_dev,
        after_st_ino=snap_a.st_ino,
        before_content="original_a\r\n",
    )
    st_a = TurnChangeState(turn_anchor="ra", changes=(rec_a,))
    orig_prepare = changes_mod.prepare_rollback

    def _prepare_then_external_edit(*args, **kwargs):
        plan = orig_prepare(*args, **kwargs)
        f1.write_bytes(b"EXTERNAL_BEFORE_CAPTURE\r\n")
        return plan

    monkeypatch.setattr(changes_mod, "prepare_rollback", _prepare_then_external_edit)
    ok_a, msg_a, out_st_a = execute_rollback(tmp_path, st_a, "race_a.txt")
    assert ok_a is False
    assert "modified externally" in msg_a
    assert f1.read_bytes() == b"EXTERNAL_BEFORE_CAPTURE\r\n"
    assert out_st_a.changes[0].operation == "modified"
    monkeypatch.undo()

    # Case B: External edit between pre_rollback_snap capture and _atomic_write_text() os.replace()
    f2 = tmp_path / "race_b.txt"
    f2.write_bytes(b"edited_b\r\n")
    snap_b, _ = capture_file_snapshot_and_text(tmp_path, "race_b.txt", read_text=False)
    orig_b = b"original_b\r\n"
    rec_b = FileChangeRecord(
        rel_path="race_b.txt",
        operation="modified",
        before_status="existing",
        after_status="existing",
        before_sha256=hashlib.sha256(orig_b).hexdigest(),
        after_sha256=snap_b.sha256,
        before_size=len(orig_b),
        after_size=snap_b.size,
        before_st_dev=snap_b.st_dev,
        before_st_ino=snap_b.st_ino,
        after_st_dev=snap_b.st_dev,
        after_st_ino=snap_b.st_ino,
        before_content="original_b\r\n",
    )
    st_b = TurnChangeState(turn_anchor="rb", changes=(rec_b,))
    orig_atomic_write = changes_mod._atomic_write_text

    def _external_edit_before_atomic_write(*args, **kwargs):
        f2.write_bytes(b"EXTERNAL_BEFORE_ATOMIC_REPLACE\r\n")
        return orig_atomic_write(*args, **kwargs)

    monkeypatch.setattr(changes_mod, "_atomic_write_text", _external_edit_before_atomic_write)
    ok_b, msg_b, out_st_b = execute_rollback(tmp_path, st_b, "race_b.txt")
    assert ok_b is False
    assert "modified externally" in msg_b
    assert f2.read_bytes() == b"EXTERNAL_BEFORE_ATOMIC_REPLACE\r\n"
    assert out_st_b.changes[0].operation == "modified"
