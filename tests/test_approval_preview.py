from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from agent.approval_preview import (
    build_approval_preview,
    detect_same_file_conflicts,
    normalize_conflict_path,
)
from tools.filesystem import (
    bind_expected_file_snapshot,
    capture_file_snapshot_and_text,
    create_filesystem_tools,
)


def _setup_agent(tmp_path: Path, monkeypatch, side_effect, *, google_secret: str = "SECRET_GOOGLE_TEST_123"):
    import langchain.chat_models as lcm

    import config as cfg_mod

    workdir = tmp_path / "my_project"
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
    return skyre, workdir, bound_model


def test_write_file_previews_create_replace_append_noop_and_unicode(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    (workdir / "existing.py").write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")
    (workdir / "uni.txt").write_text("hello\n", encoding="utf-8")

    # CREATE
    snap_create, prev_create = build_approval_preview(
        workdir,
        {"name": "write_file", "args": {"file_path": "new.py", "text": "x = 42\n"}},
    )
    assert snap_create.status == "missing"
    assert prev_create is not None
    assert "Operation: CREATE (7 chars)" in prev_create
    assert "+x = 42" in prev_create

    # REPLACE
    snap_rep, prev_rep = build_approval_preview(
        workdir,
        {"name": "write_file", "args": {"file_path": "existing.py", "text": "alpha = 1\nbeta = 99\n"}},
    )
    assert snap_rep.status == "existing"
    assert prev_rep is not None
    assert "Operation: REPLACE" in prev_rep
    assert "-beta = 2" in prev_rep
    assert "+beta = 99" in prev_rep

    # APPEND
    snap_app, prev_app = build_approval_preview(
        workdir,
        {"name": "write_file", "args": {"file_path": "existing.py", "text": "gamma = 3\n", "append": True}},
    )
    assert snap_app.status == "existing"
    assert prev_app is not None
    assert "Operation: APPEND" in prev_app
    assert " beta = 2" in prev_app
    assert "+gamma = 3" in prev_app

    # NO-OP
    _, prev_noop = build_approval_preview(
        workdir,
        {"name": "write_file", "args": {"file_path": "existing.py", "text": "alpha = 1\nbeta = 2\n"}},
    )
    assert prev_noop is not None and "no content changes" in prev_noop

    # UNICODE + CRLF/LF normalization in diff
    (workdir / "crlf.txt").write_bytes(b"line1\r\nline2\r\n")
    snap_crlf, prev_crlf = build_approval_preview(
        workdir,
        {"name": "write_file", "args": {"file_path": "crlf.txt", "text": "line1\nతెలుగు हिन्दी 🚀\n"}},
    )
    assert snap_crlf.status == "existing"
    assert prev_crlf is not None
    assert "-line2" in prev_crlf
    assert "+తెలుగు हिन्दी 🚀" in prev_crlf


def test_edit_file_previews_single_multiple_missing_and_replace_all(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    (workdir / "code.py").write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")

    # Unique match
    _, prev_ok = build_approval_preview(
        workdir,
        {"name": "edit_file", "args": {"file_path": "code.py", "old_text": "y = 2", "new_text": "y = 20"}},
    )
    assert prev_ok is not None
    assert "EDIT (1 replacement)" in prev_ok
    assert "-y = 2" in prev_ok and "+y = 20" in prev_ok

    # Multiple match without replace_all
    _, prev_multi = build_approval_preview(
        workdir,
        {"name": "edit_file", "args": {"file_path": "code.py", "old_text": "x = 1", "new_text": "x = 9"}},
    )
    assert prev_multi is not None and "matched 2 times" in prev_multi

    # replace_all=True
    _, prev_all = build_approval_preview(
        workdir,
        {
            "name": "edit_file",
            "args": {"file_path": "code.py", "old_text": "x = 1", "new_text": "x = 9", "replace_all": True},
        },
    )
    assert prev_all is not None
    assert "2 replacements, replace_all=True" in prev_all
    assert "+x = 9" in prev_all

    # Missing match
    _, prev_miss = build_approval_preview(
        workdir,
        {"name": "edit_file", "args": {"file_path": "code.py", "old_text": "z = 3", "new_text": "z = 4"}},
    )
    assert prev_miss is not None and "old_text not found" in prev_miss


def test_preview_security_redaction_dotenv_binary_oversized_truncation_and_traversal(
    tmp_path: Path, monkeypatch
) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    outside = (tmp_path / "outside.txt").resolve()
    outside.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")

    (workdir / ".env").write_text("GOOGLE_API_KEY=EXISTING_DOTENV_SECRET\n", encoding="utf-8")
    (workdir / ".env.local").write_text("DB_PASS=LOCAL_SECRET\n", encoding="utf-8")
    (workdir / ".ENV").write_text("UPPER=UPPER_SECRET\n", encoding="utf-8")
    (workdir / "bin.dat").write_bytes(b"\x00\x01\xff\xfe")
    (workdir / "big.txt").write_text("line\n" * 200, encoding="utf-8")
    (workdir / "secret_ctx.py").write_text("MY_TOKEN = 'AIzaSyFakeTokenValue1234567890abcd'\nval = 1\n", encoding="utf-8")

    # Secret redaction in diff context & proposed text
    _, prev_sec = build_approval_preview(
        workdir,
        {
            "name": "edit_file",
            "args": {
                "file_path": "secret_ctx.py",
                "old_text": "val = 1",
                "new_text": "val = 'MY_CONFIG_SECRET'\nPASSWORD='REAL_PASS_123'",
            },
        },
        redact_fn=lambda s: s.replace("MY_CONFIG_SECRET", "[REDACTED]"),
    )
    assert prev_sec is not None
    assert "AIzaSyFakeTokenValue1234567890abcd" not in prev_sec
    assert "MY_CONFIG_SECRET" not in prev_sec
    assert "REAL_PASS_123" not in prev_sec
    assert "[REDACTED]" in prev_sec

    # .env, .env.local, .ENV blocked consistently at preview and execution without leaking contents
    for env_name in (".env", ".env.local", ".ENV"):
        snap_e, prev_e = build_approval_preview(
            workdir,
            {"name": "write_file", "args": {"file_path": env_name, "text": "NEW_SECRET=DO_NOT_SHOW\n"}},
        )
        assert snap_e.status == "blocked"
        assert prev_e is not None
        assert "BLOCKED" in prev_e
        assert "REPLACE" not in prev_e
        assert "restricted" in prev_e.lower()
        assert "DO_NOT_SHOW" not in prev_e
        assert "SECRET" not in prev_e

        snap_edit, prev_edit = build_approval_preview(
            workdir,
            {"name": "edit_file", "args": {"file_path": env_name, "old_text": "a", "new_text": "b"}},
        )
        assert snap_edit.status == "blocked"
        assert prev_edit is not None and "BLOCKED" in prev_edit
        assert "SECRET" not in prev_edit

    # Binary & oversized fallbacks
    snap_bin, prev_bin = build_approval_preview(
        workdir, {"name": "edit_file", "args": {"file_path": "bin.dat", "old_text": "a", "new_text": "b"}}
    )
    assert snap_bin.status == "binary" and prev_bin is not None and "binary" in prev_bin

    snap_big, prev_big = build_approval_preview(
        workdir,
        {"name": "write_file", "args": {"file_path": "big.txt", "text": "small"}},
        max_file_bytes=64,
    )
    assert snap_big.status == "oversized" and prev_big is not None and "oversized" in prev_big

    # Truncation bounded by max_lines and max_chars
    many_lines = "\n".join(f"line_{i:03d}" for i in range(150))
    _, prev_trunc = build_approval_preview(
        workdir,
        {"name": "write_file", "args": {"file_path": "long.txt", "text": many_lines}},
        max_lines=15,
        max_chars=500,
    )
    assert prev_trunc is not None
    assert len(prev_trunc) <= 500
    assert len(prev_trunc.splitlines()) <= 16
    assert "truncated" in prev_trunc

    # Traversal and external symlink blocked
    _, prev_trav = build_approval_preview(
        workdir, {"name": "write_file", "args": {"file_path": "../outside.txt", "text": "pwn"}}
    )
    assert prev_trav is not None and "BLOCKED" in prev_trav and "TOP_SECRET_OUTSIDE" not in prev_trav

    link = workdir / "ext_link.txt"
    try:
        os.symlink(outside, link)
    except OSError:
        link.write_text("placeholder", encoding="utf-8")
        orig_is_sym = Path.is_symlink
        orig_resolve = Path.resolve
        orig_readlink = os.readlink
        monkeypatch.setattr(Path, "is_symlink", lambda s: True if s.name == "ext_link.txt" else orig_is_sym(s))
        monkeypatch.setattr(Path, "resolve", lambda s, strict=False: outside if s.name == "ext_link.txt" else orig_resolve(s, strict=strict))
        monkeypatch.setattr(os, "readlink", lambda p, *a, **kw: str(outside) if Path(p).name == "ext_link.txt" else orig_readlink(p, *a, **kw))

    snap_sym, prev_sym = build_approval_preview(
        workdir, {"name": "write_file", "args": {"file_path": "ext_link.txt", "text": "pwn"}}
    )
    assert snap_sym.status == "blocked"
    assert prev_sym is not None and "BLOCKED" in prev_sym and "TOP_SECRET_OUTSIDE" not in prev_sym


def test_snapshot_detects_content_size_crlf_delete_create_identity_dir_and_symlink(
    tmp_path: Path, monkeypatch
) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    target = workdir / "data.txt"
    target.write_bytes(b"abc\r\n")

    tools = {t.name: t for t in create_filesystem_tools(workdir)}
    wf = tools["write_file"]
    ef = tools["edit_file"]

    snap_orig, _ = capture_file_snapshot_and_text(workdir, "data.txt")
    assert snap_orig.status == "existing"

    # Line-ending-only change (same normalized text, different raw bytes/size) rejected
    target.write_bytes(b"abc\n")
    with bind_expected_file_snapshot(snap_orig):
        res_crlf = wf.invoke({"file_path": "data.txt", "text": "new"})
    assert res_crlf.startswith("Error:") and target.read_bytes() == b"abc\n"

    # Reset cleanly and test content change (same size)
    target.write_bytes(b"abc\r\n")
    snap_orig2, _ = capture_file_snapshot_and_text(workdir, "data.txt")
    target.write_bytes(b"xyz\r\n")
    with bind_expected_file_snapshot(snap_orig2):
        res_content = ef.invoke({"file_path": "data.txt", "old_text": "abc", "new_text": "qqq"})
    assert res_content.startswith("Error:") and target.read_bytes() == b"xyz\r\n"

    # Identity change: replace with IDENTICAL bytes via temp replace (st_ino changes on Windows NTFS)
    target.write_bytes(b"abc\r\n")
    snap_id, _ = capture_file_snapshot_and_text(workdir, "data.txt")
    tmp_repl = workdir / "repl.tmp"
    tmp_repl.write_bytes(b"abc\r\n")
    os.replace(tmp_repl, target)
    snap_after_replace, _ = capture_file_snapshot_and_text(workdir, "data.txt")
    if snap_id.st_ino != snap_after_replace.st_ino:
        with bind_expected_file_snapshot(snap_id):
            res_id = wf.invoke({"file_path": "data.txt", "text": "overwrite"})
        assert "identity" in res_id.lower() or res_id.startswith("Error:")
        assert target.read_bytes() == b"abc\r\n"

    # Deletion after existing snapshot rejected
    target.unlink()
    with bind_expected_file_snapshot(snap_id):
        res_del = wf.invoke({"file_path": "data.txt", "text": "recreate"})
    assert res_del.startswith("Error:") and not target.exists()

    # Creation after missing snapshot rejected
    snap_missing, _ = capture_file_snapshot_and_text(workdir, "missing_race.txt")
    assert snap_missing.status == "missing"
    (workdir / "missing_race.txt").write_text("concurrent", encoding="utf-8")
    with bind_expected_file_snapshot(snap_missing):
        res_create_race = wf.invoke({"file_path": "missing_race.txt", "text": "mine"})
    assert res_create_race.startswith("Error:")
    assert (workdir / "missing_race.txt").read_text(encoding="utf-8") == "concurrent"

    # Directory substitution rejected
    (workdir / "dir_race").mkdir()
    snap_dir_target, _ = capture_file_snapshot_and_text(workdir, "was_file")
    (workdir / "was_file").mkdir()
    with bind_expected_file_snapshot(snap_dir_target):
        res_dir = wf.invoke({"file_path": "was_file", "text": "x"})
    assert res_dir.startswith("Error:")

    # Unsafe ancestor replacement rejected cleanly
    (workdir / "nested" / "sub").mkdir(parents=True)
    snap_nested, _ = capture_file_snapshot_and_text(workdir, "nested/sub/out.txt")
    outside_dir = (tmp_path / "outside_dir").resolve()
    outside_dir.mkdir()
    orig_is_rep = __import__("tools.filesystem").filesystem._is_reparse_link
    orig_res = Path.resolve
    monkeypatch.setattr(
        __import__("tools.filesystem").filesystem,
        "_is_reparse_link",
        lambda p: True if p.name == "sub" else orig_is_rep(p),
    )
    monkeypatch.setattr(
        Path,
        "resolve",
        lambda s, strict=False: outside_dir if s.name == "sub" else orig_res(s, strict=strict),
    )
    with bind_expected_file_snapshot(snap_nested):
        res_anc = wf.invoke({"file_path": "nested/sub/out.txt", "text": "escape"})
    assert res_anc.startswith("Error:")


def test_interrupt_replay_uses_original_prepare_review_snapshot_and_rejects_external_changes(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        # Case 1: existing file modified during interrupt pause
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "edit_file", "args": {"file_path": "add.py", "old_text": "a - b", "new_text": "a + b"}, "id": "ed_1"},
                    ],
                ),
                AIMessage(content="Handled stale edit."),
                # Case 2: missing file created during interrupt pause
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "fresh.py", "text": "v = 1\n"}, "id": "cr_1"},
                    ],
                ),
                AIMessage(content="Handled stale create."),
                # Case 3: existing file deleted during interrupt pause
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "hello.py", "text": "new hello\n"}, "id": "dl_1"},
                    ],
                ),
                AIMessage(content="Handled stale delete."),
            ],
        )

        # Case 1: pause, verify preview in interrupt payload & checkpointed pending_approvals, mutate disk
        cfg1: RunnableConfig = {"configurable": {"thread_id": "stale-1"}}
        paused1 = agent.claude_code.invoke({"messages": [HumanMessage(content="fix add")]}, cfg1)
        assert "__interrupt__" in paused1
        payload1 = paused1["__interrupt__"][0].value[0]
        assert "-print('Sum:', a - b)" in payload1["preview"]
        assert "+print('Sum:', a + b)" in payload1["preview"]
        ckpt_state1 = agent.claude_code.get_state(cfg1).values
        assert "ed_1" in ckpt_state1["pending_approvals"]

        # External modification while paused at human_review!
        (workdir / "add.py").write_text("a = 2\nb = 3\n# edited externally\nprint('Sum:', a - b)\n", encoding="utf-8")
        resumed1 = agent.claude_code.invoke(Command(resume=["yes"]), cfg1)
        assert "a = 2\nb = 3\n# edited externally\nprint('Sum:', a - b)\n" == (workdir / "add.py").read_text(encoding="utf-8")
        tmsgs1 = [m for m in resumed1["messages"] if isinstance(m, ToolMessage)]
        assert "changed on disk" in str(tmsgs1[-1].content).lower()

        # Case 2: missing target created while paused
        cfg2: RunnableConfig = {"configurable": {"thread_id": "stale-2"}}
        paused2 = agent.claude_code.invoke({"messages": [HumanMessage(content="create fresh")]}, cfg2)
        assert "CREATE" in paused2["__interrupt__"][0].value[0]["preview"]
        (workdir / "fresh.py").write_text("external = True\n", encoding="utf-8")
        resumed2 = agent.claude_code.invoke(Command(resume=["yes"]), cfg2)
        assert (workdir / "fresh.py").read_text(encoding="utf-8") == "external = True\n"
        tmsgs2 = [m for m in resumed2["messages"] if isinstance(m, ToolMessage)]
        assert "created or replaced" in str(tmsgs2[-1].content).lower()

        # Case 3: existing target deleted while paused
        cfg3: RunnableConfig = {"configurable": {"thread_id": "stale-3"}}
        paused3 = agent.claude_code.invoke({"messages": [HumanMessage(content="replace hello")]}, cfg3)
        assert "REPLACE" in paused3["__interrupt__"][0].value[0]["preview"]
        (workdir / "hello.py").unlink()
        resumed3 = agent.claude_code.invoke(Command(resume=["yes"]), cfg3)
        assert not (workdir / "hello.py").exists()
        tmsgs3 = [m for m in resumed3["messages"] if isinstance(m, ToolMessage)]
        assert "changed state" in str(tmsgs3[-1].content).lower()
    finally:
        os.chdir(orig_cwd)


def test_always_permission_current_turn_vs_later_turn_fresh_snapshot_and_atomic_race(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # Turn 1: always append to log.txt, pause, then execute cleanly
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "log.txt", "text": "entry\n", "append": True}, "id": "a_1"},
                    ],
                ),
                AIMessage(content="First append done."),
                # Turn 2: log.txt legitimately modified between turns, always skips review and uses fresh snapshot!
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "log.txt", "text": "entry\n", "append": True}, "id": "a_2"},
                    ],
                ),
                AIMessage(content="Second append done."),
                # Turn 3: previewed always on t2.txt, mutated while paused -> MUST reject current turn!
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "t2.txt", "text": "planned"}, "id": "a_3"},
                    ],
                ),
                AIMessage(content="Turn 3 rejected."),
            ],
        )
        (workdir / "log.txt").write_text("start\n", encoding="utf-8")
        (workdir / "t2.txt").write_text("before", encoding="utf-8")

        cfg: RunnableConfig = {"configurable": {"thread_id": "always-thread"}}
        p1 = agent.claude_code.invoke({"messages": [HumanMessage(content="t1")]}, cfg)
        assert "__interrupt__" in p1
        r1 = agent.claude_code.invoke(Command(resume=["always"]), cfg)
        assert (workdir / "log.txt").read_text(encoding="utf-8") == "start\nentry\n"
        assert "First append done." in str(r1["messages"][-1].content)

        # External legitimate append before Turn 2: should STILL work via fresh snapshot
        (workdir / "log.txt").write_text("start\nentry\nmanual\n", encoding="utf-8")
        r2 = agent.claude_code.invoke({"messages": [HumanMessage(content="t2")]}, cfg)
        assert "__interrupt__" not in r2
        assert (workdir / "log.txt").read_text(encoding="utf-8") == "start\nentry\nmanual\nentry\n"

        # Current-turn previewed 'always' still enforces prepare_review snapshot across pause
        p3 = agent.claude_code.invoke({"messages": [HumanMessage(content="t3")]}, cfg)
        assert "__interrupt__" in p3
        (workdir / "t2.txt").write_text("changed during prompt", encoding="utf-8")
        r3 = agent.claude_code.invoke(Command(resume=["always"]), cfg)
        assert (workdir / "t2.txt").read_text(encoding="utf-8") == "changed during prompt"
        assert "changed on disk" in str([m for m in r3["messages"] if isinstance(m, ToolMessage)][-1].content).lower()

        # Simulate race between fresh snapshot capture (tools) and _atomic_write_text os.replace!
        import tools.filesystem as fs_mod
        orig_atomic = fs_mod._atomic_write_text
        race_injected = {"done": False}

        def racy_atomic(resolved: Path, text: str, resolved_workdir: Path, **kwargs):
            if not race_injected["done"] and resolved.name == "log.txt":
                race_injected["done"] = True
                resolved.write_text("RACE_CONTENT", encoding="utf-8")
            return orig_atomic(resolved, text, resolved_workdir, **kwargs)

        monkeypatch.setattr(fs_mod, "_atomic_write_text", racy_atomic)
        snap_fresh, _ = capture_file_snapshot_and_text(workdir, "log.txt", read_text=False)
        tools_map = {t.name: t for t in create_filesystem_tools(workdir)}
        with bind_expected_file_snapshot(snap_fresh):
            race_res = tools_map["write_file"].invoke({"file_path": "log.txt", "text": "overwrite"})
        assert race_res.startswith("Error:")
        assert (workdir / "log.txt").read_text(encoding="utf-8") == "RACE_CONTENT"
    finally:
        os.chdir(orig_cwd)


def test_same_file_batch_conflicts_independent_writes_and_planning_integration(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # Batch 1: Two writes to same file (case/slash normalized) -> both rejected before either runs!
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "dup.txt", "text": "v1"}, "id": "b1_1"},
                        {"name": "write_file", "args": {"file_path": "./DUP.TXT" if os.name == "nt" else "./dup.txt", "text": "v2"}, "id": "b1_2"},
                    ],
                ),
                AIMessage(content="Rejected dup writes."),
                # Batch 2: Write followed by edit to same file -> both rejected before either runs!
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "seq.txt", "text": "hello"}, "id": "b2_1"},
                        {"name": "edit_file", "args": {"file_path": "seq.txt", "old_text": "hello", "new_text": "world"}, "id": "b2_2"},
                    ],
                ),
                AIMessage(content="Rejected write+edit."),
                # Batch 3: Two edits to same file, BOTH approved -> rejected; then another batch with approved + denied -> approved succeeds!
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "edit_file", "args": {"file_path": "hello.py", "old_text": "Hello", "new_text": "Hi"}, "id": "b3_1"},
                        {"name": "edit_file", "args": {"file_path": "hello.py", "old_text": "World", "new_text": "Earth"}, "id": "b3_2"},
                    ],
                ),
                AIMessage(content="Rejected two edits."),
                # Batch 4: Approved + Denied on same file -> approved edit proceeds, then stops at approval_denied!
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "edit_file", "args": {"file_path": "hello.py", "old_text": "Hello", "new_text": "Hey"}, "id": "b4_1"},
                        {"name": "write_file", "args": {"file_path": "hello.py", "text": "wiped"}, "id": "b4_2"},
                    ],
                ),
                # Batch 5: Multiple independent files + planning tool -> all succeed with preserved IDs & order!
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "create_plan", "args": {"goal": "Write outputs", "steps": ["Write f1", "Write f2"]}, "id": "b5_p"},
                        {"name": "write_file", "args": {"file_path": "f1.txt", "text": "one"}, "id": "b5_1"},
                        {"name": "write_file", "args": {"file_path": "f2.txt", "text": "two"}, "id": "b5_2"},
                    ],
                ),
                AIMessage(content="Independent mutations and plan done."),
            ],
        )

        cfg: RunnableConfig = {"configurable": {"thread_id": "batch-tests"}}

        # Batch 1
        p1 = agent.claude_code.invoke({"messages": [HumanMessage(content="b1")]}, cfg)
        assert "conflict" in p1["__interrupt__"][0].value[0]["preview"].lower()
        r1 = agent.claude_code.invoke(Command(resume=["yes", "yes"]), cfg)
        assert not (workdir / "dup.txt").exists()
        t1 = [m for m in r1["messages"] if isinstance(m, ToolMessage)][-2:]
        assert [m.tool_call_id for m in t1] == ["b1_1", "b1_2"]
        assert all("conflicting mutations" in str(m.content).lower() for m in t1)

        # Batch 2
        agent.claude_code.invoke({"messages": [HumanMessage(content="b2")]}, cfg)
        r2 = agent.claude_code.invoke(Command(resume=["yes", "yes"]), cfg)
        assert not (workdir / "seq.txt").exists()
        t2 = [m for m in r2["messages"] if isinstance(m, ToolMessage)][-2:]
        assert [m.tool_call_id for m in t2] == ["b2_1", "b2_2"]
        assert all("conflicting mutations" in str(m.content).lower() for m in t2)

        # Batch 3
        orig_hello = (workdir / "hello.py").read_text(encoding="utf-8")
        agent.claude_code.invoke({"messages": [HumanMessage(content="b3")]}, cfg)
        r3 = agent.claude_code.invoke(Command(resume=["yes", "yes"]), cfg)
        assert (workdir / "hello.py").read_text(encoding="utf-8") == orig_hello
        t3 = [m for m in r3["messages"] if isinstance(m, ToolMessage)][-2:]
        assert [m.tool_call_id for m in t3] == ["b3_1", "b3_2"]

        # Batch 4: 1st approved, 2nd denied
        agent.claude_code.invoke({"messages": [HumanMessage(content="b4")]}, cfg)
        r4 = agent.claude_code.invoke(Command(resume=["yes", "no"]), cfg)
        assert (workdir / "hello.py").read_text(encoding="utf-8") == 'print("Hey, World!")\n'
        t4 = [m for m in r4["messages"] if isinstance(m, ToolMessage)][-2:]
        assert [m.tool_call_id for m in t4] == ["b4_1", "b4_2"]
        assert "Updated hello.py" in str(t4[0].content)
        assert "said no" in str(t4[1].content).lower()
        assert "did not proceed with the action you declined" in str(r4["messages"][-1].content).lower()
        assert r4.get("stop_after_denial") is False

        # Batch 5: plan + f1.txt + f2.txt
        agent.claude_code.invoke({"messages": [HumanMessage(content="b5")]}, cfg)
        r5 = agent.claude_code.invoke(Command(resume=["yes", "yes"]), cfg)
        assert (workdir / "f1.txt").read_text(encoding="utf-8") == "one"
        assert (workdir / "f2.txt").read_text(encoding="utf-8") == "two"
        assert r5["task_plan"]["goal"] == "Write outputs"
        t5 = [m for m in r5["messages"] if isinstance(m, ToolMessage)][-3:]
        assert [m.tool_call_id for m in t5] == ["b5_p", "b5_1", "b5_2"]
    finally:
        os.chdir(orig_cwd)


def test_detect_same_file_conflicts_normalization(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    assert normalize_conflict_path(workdir, "./sub\\file.py") == "sub/file.py".casefold() if os.name == "nt" else "sub/file.py"
    calls = [
        {"name": "write_file", "args": {"file_path": "sub/file.py", "text": "a"}},
        {"name": "edit_file", "args": {"file_path": "./sub\\file.py", "old_text": "a", "new_text": "b"}},
        {"name": "write_file", "args": {"file_path": "other.py", "text": "c"}},
    ]
    conflicts = detect_same_file_conflicts(workdir, calls)
    assert len(conflicts) == 1


def test_tool_execution_preserves_source_order_write_read_terminal_interleaved_and_planning(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # 1. [write_file, read_file]
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "order.txt", "text": "CREATED_CONTENT"}, "id": "o1_w"},
                        {"name": "read_file", "args": {"file_path": "order.txt"}, "id": "o1_r"},
                    ],
                ),
                AIMessage(content="Read observed write."),
                # 2. [write_file, terminal]
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "run_me.py", "text": "print('RAN_AFTER_WRITE')\n"}, "id": "o2_w"},
                        {"name": "terminal", "args": {"commands": f'"{sys.executable}" run_me.py'}, "id": "o2_t"},
                    ],
                ),
                AIMessage(content="Terminal ran after write."),
                # 3. [read_file, write_file, read_file]
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "read_file", "args": {"file_path": "seq.txt"}, "id": "o3_r1"},
                        {"name": "write_file", "args": {"file_path": "seq.txt", "text": "V2"}, "id": "o3_w"},
                        {"name": "read_file", "args": {"file_path": "seq.txt"}, "id": "o3_r2"},
                    ],
                ),
                AIMessage(content="Interleaved order verified."),
                # 4. Mixed planning + write_file + update_plan_step + read_file
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "create_plan", "args": {"goal": "Mixed order", "steps": ["Write file", "Finish"]}, "id": "o4_p1"},
                        {"name": "write_file", "args": {"file_path": "p_out.txt", "text": "PLAN_OK"}, "id": "o4_w"},
                        {"name": "update_plan_step", "args": {"step_id": "step-1", "status": "completed"}, "id": "o4_p2"},
                        {"name": "read_file", "args": {"file_path": "p_out.txt"}, "id": "o4_r"},
                    ],
                ),
                AIMessage(content="Mixed planning and filesystem order verified."),
            ],
        )
        (workdir / "seq.txt").write_text("V1", encoding="utf-8")
        cfg: RunnableConfig = {"configurable": {"thread_id": "exec-order"}}

        # 1. [write_file, read_file]
        agent.claude_code.invoke({"messages": [HumanMessage(content="1")]}, cfg)
        r1 = agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        t1 = [m for m in r1["messages"] if isinstance(m, ToolMessage)][-2:]
        assert [m.tool_call_id for m in t1] == ["o1_w", "o1_r"]
        assert "Created order.txt" in str(t1[0].content)
        assert str(t1[1].content) == "CREATED_CONTENT"

        # 2. [write_file, terminal]
        agent.claude_code.invoke({"messages": [HumanMessage(content="2")]}, cfg)
        r2 = agent.claude_code.invoke(Command(resume=["yes", "yes"]), cfg)
        t2 = [m for m in r2["messages"] if isinstance(m, ToolMessage)][-2:]
        assert [m.tool_call_id for m in t2] == ["o2_w", "o2_t"]
        assert "Created run_me.py" in str(t2[0].content)
        assert "RAN_AFTER_WRITE" in str(t2[1].content)

        # 3. [read_file, write_file, read_file]
        agent.claude_code.invoke({"messages": [HumanMessage(content="3")]}, cfg)
        r3 = agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        t3 = [m for m in r3["messages"] if isinstance(m, ToolMessage)][-3:]
        assert [m.tool_call_id for m in t3] == ["o3_r1", "o3_w", "o3_r2"]
        assert str(t3[0].content) == "V1"
        assert "Replaced seq.txt" in str(t3[1].content)
        assert str(t3[2].content) == "V2"

        # 4. Mixed planning + write_file + update_plan_step + read_file
        agent.claude_code.invoke({"messages": [HumanMessage(content="4")]}, cfg)
        r4 = agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        t4 = [m for m in r4["messages"] if isinstance(m, ToolMessage)][-4:]
        assert [m.tool_call_id for m in t4] == ["o4_p1", "o4_w", "o4_p2", "o4_r"]
        assert r4["task_plan"]["steps"][0]["status"] == "completed"
        assert str(t4[3].content) == "PLAN_OK"
    finally:
        os.chdir(orig_cwd)


def test_human_review_missing_pending_approvals_fails_closed(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "should_fail.txt", "text": "data"}, "id": "fc_1"},
                    ],
                ),
                AIMessage(content="Failed closed safely."),
            ],
        )
        cfg: RunnableConfig = {"configurable": {"thread_id": "fail-closed"}}
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="write")]}, cfg)
        assert "__interrupt__" in paused

        # Corrupt / clear pending_approvals before resume
        agent.claude_code.update_state(cfg, {"pending_approvals": {}})
        resumed = agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        assert not (workdir / "should_fail.txt").exists()
        tmsgs = [m for m in resumed["messages"] if isinstance(m, ToolMessage)]
        assert len(tmsgs) == 1 and tmsgs[0].tool_call_id == "fc_1"
        assert "missing pre-approval file snapshot" in str(tmsgs[0].content).lower() or str(tmsgs[0].content).startswith("Error:")
    finally:
        os.chdir(orig_cwd)


def test_clear_removes_active_pending_approvals_without_affecting_other_thread(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "a.txt", "text": "from A"}, "id": "ta_1"},
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "b.txt", "text": "from B"}, "id": "tb_1"},
                    ],
                ),
                AIMessage(content="Thread B resumed cleanly."),
            ],
        )
        (workdir / "MEMORY.md").write_text("- Keep memory\n", encoding="utf-8")

        cfg_a: RunnableConfig = {"configurable": {"thread_id": "clear-a"}}
        cfg_b: RunnableConfig = {"configurable": {"thread_id": "clear-b"}}

        paused_a = agent.claude_code.invoke({"messages": [HumanMessage(content="a")]}, cfg_a)
        paused_b = agent.claude_code.invoke({"messages": [HumanMessage(content="b")]}, cfg_b)
        assert "__interrupt__" in paused_a and "__interrupt__" in paused_b
        assert "ta_1" in agent.claude_code.get_state(cfg_a).values["pending_approvals"]
        assert "tb_1" in agent.claude_code.get_state(cfg_b).values["pending_approvals"]

        agent.clear_conversation("clear-a")
        assert agent.claude_code.get_state(cfg_a).values == {}
        assert "tb_1" in agent.claude_code.get_state(cfg_b).values["pending_approvals"]
        assert (workdir / "MEMORY.md").read_text(encoding="utf-8") == "- Keep memory\n"

        # Thread B still resumes cleanly using its preserved pending_approvals snapshot
        resumed_b = agent.claude_code.invoke(Command(resume=["yes"]), cfg_b)
        assert "__interrupt__" not in resumed_b
        assert (workdir / "b.txt").read_text(encoding="utf-8") == "from B"
        assert not (workdir / "a.txt").exists()
    finally:
        os.chdir(orig_cwd)


def test_dotenv_preview_and_graph_execution_fail_closed(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": ".env.local", "text": "NEW_SECRET=1\n"},
                            "id": "env_w1",
                        }
                    ],
                ),
                AIMessage(content="Protected .env.local remained untouched."),
            ],
        )
        dotenv_path = workdir / ".env.local"
        dotenv_path.write_text("KEEP_SECRET=ORIGINAL_999\n", encoding="utf-8")

        cfg: RunnableConfig = {"configurable": {"thread_id": "dotenv-blocked-graph"}}
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="edit env")]}, cfg)
        assert "__interrupt__" in paused
        preview = paused["__interrupt__"][0].value[0]["preview"]
        assert "BLOCKED" in preview
        assert "REPLACE" not in preview
        assert "ORIGINAL_999" not in preview

        resumed = agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        assert dotenv_path.read_text(encoding="utf-8") == "KEEP_SECRET=ORIGINAL_999\n"
        tmsgs = [m for m in resumed["messages"] if isinstance(m, ToolMessage)]
        assert len(tmsgs) == 1 and tmsgs[0].tool_call_id == "env_w1"
        assert tmsgs[0].status == "error"
        assert "restricted" in str(tmsgs[0].content).lower()
    finally:
        os.chdir(orig_cwd)
