from __future__ import annotations

import importlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from agent.permissions import (
    ThreadPermissionStore,
    get_thread_id,
    needs_asking,
    parse_resume_decisions,
    permission_key,
)


def _setup_agent_with_mock_model(
    tmp_path: Path,
    monkeypatch,
    side_effect,
    *,
    google_secret: str = "test-google-key",
    tavily_secret: str = "",
):
    import langchain.chat_models as lcm

    import config as cfg_mod

    workdir = tmp_path / "my_project"
    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=workdir,
        google_api_key=google_secret,
        tavily_api_key=tavily_secret,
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
    CodingAgent.PERMISSION_STORE.clear()
    return CodingAgent, workdir, bound_model


def test_permission_key_hashes_and_distinguishes_all_material_arguments() -> None:
    # terminal: normalizes str vs list and relative cwd, distinguishes cmd, cwd, timeout
    k_str = permission_key({"name": "terminal", "args": {"commands": "python --version"}})
    k_list = permission_key({"name": "terminal", "args": {"commands": ["python --version"]}})
    k_cwd = permission_key(
        {"name": "terminal", "args": {"commands": "python --version", "working_dir": "utils"}}
    )
    k_timeout = permission_key(
        {"name": "terminal", "args": {"commands": "python --version", "timeout_seconds": 60}}
    )
    assert k_str == k_list
    assert len(k_str[1]) == 64  # SHA-256 hex digest, not raw args
    assert k_str != k_cwd
    assert k_str != k_timeout

    # write_file: distinguishes file_path, text contents, and append mode
    w_base = permission_key(
        {"name": "write_file", "args": {"file_path": "./a.py", "text": "x = 1"}}
    )
    w_same = permission_key(
        {"name": "write_file", "args": {"file_path": "a.py", "text": "x = 1", "append": False}}
    )
    w_diff_text = permission_key(
        {"name": "write_file", "args": {"file_path": "a.py", "text": "x = 2"}}
    )
    w_diff_mode = permission_key(
        {"name": "write_file", "args": {"file_path": "a.py", "text": "x = 1", "append": True}}
    )
    w_diff_path = permission_key(
        {"name": "write_file", "args": {"file_path": "b.py", "text": "x = 1"}}
    )
    assert w_base == w_same
    assert w_base != w_diff_text
    assert w_base != w_diff_mode
    assert w_base != w_diff_path

    # edit_file: distinguishes file_path, old_text, new_text, and replace_all
    e_base = permission_key(
        {
            "name": "edit_file",
            "args": {"file_path": "utils\\calc.py", "old_text": "a - b", "new_text": "a + b"},
        }
    )
    e_same = permission_key(
        {
            "name": "edit_file",
            "args": {
                "file_path": "utils/calc.py",
                "old_text": "a - b",
                "new_text": "a + b",
                "replace_all": False,
            },
        }
    )
    e_diff_old = permission_key(
        {
            "name": "edit_file",
            "args": {"file_path": "utils/calc.py", "old_text": "x - y", "new_text": "a + b"},
        }
    )
    e_diff_new = permission_key(
        {
            "name": "edit_file",
            "args": {"file_path": "utils/calc.py", "old_text": "a - b", "new_text": "a * b"},
        }
    )
    e_diff_mode = permission_key(
        {
            "name": "edit_file",
            "args": {
                "file_path": "utils/calc.py",
                "old_text": "a - b",
                "new_text": "a + b",
                "replace_all": True,
            },
        }
    )
    assert e_base == e_same
    assert len({e_base, e_diff_old, e_diff_new, e_diff_mode}) == 4

    # tavily_search: distinguishes query and parameters
    t_base = permission_key({"name": "tavily_search", "args": {"query": "python 3.15"}})
    t_diff_q = permission_key({"name": "tavily_search", "args": {"query": "python 3.14"}})
    t_diff_param = permission_key(
        {"name": "tavily_search", "args": {"query": "python 3.15", "search_depth": "advanced"}}
    )
    assert len({t_base, t_diff_q, t_diff_param}) == 3

    # Large/sensitive values are not stored verbatim in permission keys
    secret_payload = "SUPER_SECRET_INLINE_VALUE_XYZ"
    k_secret = permission_key(
        {"name": "write_file", "args": {"file_path": "s.txt", "text": secret_payload}}
    )
    assert secret_payload not in str(k_secret)


def test_thread_isolation_missing_ids_and_concurrency() -> None:
    store = ThreadPermissionStore()
    key = permission_key({"name": "write_file", "args": {"file_path": "notes.txt", "text": "hi"}})

    # New thread starts empty
    assert store.allowed_for("fresh-thread") == set()
    assert store.is_allowed("fresh-thread", key) is False

    # Missing/blank thread IDs never share approvals or persist
    assert get_thread_id(None) is None
    assert get_thread_id({"configurable": {}}) is None
    assert get_thread_id({"configurable": {"thread_id": "   "}}) is None
    store.allow(None, key)
    store.allow("", key)
    store.allow("   ", key)
    assert store.is_allowed(None, key) is False
    assert store.is_allowed("", key) is False
    assert needs_asking({"name": "write_file", "args": {"file_path": "notes.txt", "text": "hi"}}, thread_id=None, store=store) is True

    # Thread isolation
    store.allow("t1", key)
    assert store.is_allowed("t1", key) is True
    assert store.is_allowed("t2", key) is False
    store.clear_thread("t1")
    assert store.is_allowed("t1", key) is False

    # Concurrent threads do not leak or corrupt store state
    def worker(idx: int) -> tuple[int, bool, bool]:
        tid = f"worker-{idx}"
        own_key = permission_key(
            {"name": "write_file", "args": {"file_path": f"f{idx}.txt", "text": f"v{idx}"}}
        )
        other_key = permission_key(
            {"name": "write_file", "args": {"file_path": f"f{(idx + 1) % 20}.txt", "text": f"v{(idx + 1) % 20}"}}
        )
        store.allow(tid, own_key)
        return idx, store.is_allowed(tid, own_key), store.is_allowed(tid, other_key)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(20)))

    assert all(own_ok and not leak for _i, own_ok, leak in results)


def test_parse_resume_decisions_missing_and_malformed_fail_safely() -> None:
    pending = [{"id": "c1"}, {"id": "c2"}]
    assert parse_resume_decisions(["yes", "no"], pending) == {"c1": "yes", "c2": "no"}
    assert parse_resume_decisions(["yes"], pending) == {"c1": "yes", "c2": "no"}
    assert parse_resume_decisions({"c1": "always", "c2": "bad"}, pending) == {
        "c1": "always",
        "c2": "no",
    }
    assert parse_resume_decisions({"wrong": "yes"}, pending) == {"c1": "no", "c2": "no"}
    assert parse_resume_decisions(None, pending) == {"c1": "no", "c2": "no"}
    assert parse_resume_decisions(123, pending) == {"c1": "no", "c2": "no"}
    # Single string cannot authorize multiple pending calls
    assert parse_resume_decisions("yes", pending) == {"c1": "no", "c2": "no"}
    assert parse_resume_decisions("always", [{"id": "c1"}]) == {"c1": "always"}


def test_safe_only_batch_runs_without_interrupt(tmp_path: Path, monkeypatch) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _wd, _ = _setup_agent_with_mock_model(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "s1"},
                        {"name": "glob_search", "args": {"pattern": "*.py"}, "id": "s2"},
                    ],
                ),
                AIMessage(content="Read and searched successfully."),
            ],
        )
        cfg: RunnableConfig = {"configurable": {"thread_id": "safe-only"}}
        res = agent.claude_code.invoke({"messages": [HumanMessage(content="inspect")]}, cfg)
        assert "__interrupt__" not in res
        tool_msgs = [m for m in res["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tool_msgs] == ["s1", "s2"]
        assert "Hello, World!" in str(tool_msgs[0].content)
    finally:
        os.chdir(orig_cwd)


def test_approve_once_and_repeated_resume_cannot_reexecute(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent_with_mock_model(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "one.txt", "text": "v1"},
                            "id": "w1",
                        }
                    ],
                ),
                AIMessage(content="First write done."),
            ],
        )
        exec_count = {"write": 0}
        orig_write = agent.write_file.func

        def tracked_write(*a, **kw):
            exec_count["write"] += 1
            return orig_write(*a, **kw)

        monkeypatch.setattr(agent.write_file, "func", tracked_write)

        cfg: RunnableConfig = {"configurable": {"thread_id": "once-thread"}}
        p1 = agent.claude_code.invoke({"messages": [HumanMessage(content="write 1")]}, cfg)
        assert "__interrupt__" in p1

        r1 = agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        assert "__interrupt__" not in r1
        assert exec_count["write"] == 1
        assert (workdir / "one.txt").read_text(encoding="utf-8") == "v1"

        # Repeated resume on completed turn must not re-execute tool
        r_repeat = agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        assert "__interrupt__" not in r_repeat
        assert exec_count["write"] == 1
    finally:
        os.chdir(orig_cwd)


def test_always_approval_requires_exact_match_and_isolates_threads(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent_with_mock_model(
            tmp_path,
            monkeypatch,
            [
                # 1. Approve always on a.txt with text="first"
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "a.txt", "text": "first"},
                            "id": "c1",
                        }
                    ],
                ),
                AIMessage(content="Created a.txt."),
                # 2. Identical normalized path & content in same thread -> auto-approved
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "./a.txt", "text": "first", "append": False},
                            "id": "c2",
                        }
                    ],
                ),
                AIMessage(content="Re-wrote identical a.txt."),
                # 3. Same path, DIFFERENT content -> MUST interrupt
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "a.txt", "text": "materially-different"},
                            "id": "c3",
                        }
                    ],
                ),
                AIMessage(content="Updated a.txt after approval."),
                # 4. Same path & content in different thread -> MUST interrupt
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "a.txt", "text": "first"},
                            "id": "c4",
                        }
                    ],
                ),
                AIMessage(content="Denied in thread 2."),
            ],
        )

        cfg1: RunnableConfig = {"configurable": {"thread_id": "thread-1"}}
        cfg2: RunnableConfig = {"configurable": {"thread_id": "thread-2"}}

        p1 = agent.claude_code.invoke({"messages": [HumanMessage(content="t1")]}, cfg1)
        assert "__interrupt__" in p1
        r1 = agent.claude_code.invoke(Command(resume=["always"]), cfg1)
        assert "__interrupt__" not in r1
        assert (workdir / "a.txt").read_text(encoding="utf-8") == "first"

        r2 = agent.claude_code.invoke({"messages": [HumanMessage(content="t2")]}, cfg1)
        assert "__interrupt__" not in r2

        # Different content must re-prompt
        p3 = agent.claude_code.invoke({"messages": [HumanMessage(content="t3")]}, cfg1)
        assert "__interrupt__" in p3
        agent.claude_code.invoke(Command(resume=["yes"]), cfg1)
        assert (workdir / "a.txt").read_text(encoding="utf-8") == "materially-different"

        # Different thread must NOT inherit thread-1's always approval
        p4 = agent.claude_code.invoke({"messages": [HumanMessage(content="t4")]}, cfg2)
        assert "__interrupt__" in p4
        agent.claude_code.invoke(Command(resume=["no"]), cfg2)
        assert (workdir / "a.txt").read_text(encoding="utf-8") == "materially-different"
    finally:
        os.chdir(orig_cwd)


def test_two_sensitive_operations_approve_first_deny_second(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        cmd = f'"{sys.executable}" -c "open(\'term_ran.txt\', \'w\').write(\'ran\')"'
        agent, workdir, _ = _setup_agent_with_mock_model(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "first.txt", "text": "approved"},
                            "id": "s_write",
                        },
                        {"name": "terminal", "args": {"commands": cmd}, "id": "s_term"},
                    ],
                ),
                AIMessage(content="First executed, second denied."),
            ],
        )

        cfg: RunnableConfig = {"configurable": {"thread_id": "two-sensitive"}}
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="do two")]}, cfg)
        assert [c["tool"] for c in paused["__interrupt__"][0].value] == ["write_file", "terminal"]

        resumed = agent.claude_code.invoke(Command(resume=["yes", "no"]), cfg)
        assert "__interrupt__" not in resumed
        assert (workdir / "first.txt").read_text(encoding="utf-8") == "approved"
        assert not (workdir / "term_ran.txt").exists()

        tool_msgs = [m for m in resumed["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tool_msgs] == ["s_write", "s_term"]
        assert "Created first.txt" in str(tool_msgs[0].content)
        assert "said no" in str(tool_msgs[1].content).lower()
    finally:
        os.chdir(orig_cwd)


def test_safe_plus_denied_sensitive_still_executes_safe(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent_with_mock_model(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "safe_read"},
                        {
                            "name": "write_file",
                            "args": {"file_path": "denied.txt", "text": "nope"},
                            "id": "denied_write",
                        },
                    ],
                ),
                AIMessage(content="Read succeeded; write denied."),
            ],
        )

        cfg: RunnableConfig = {"configurable": {"thread_id": "safe-plus-denied"}}
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="read and write")]}, cfg)
        assert [c["tool"] for c in paused["__interrupt__"][0].value] == ["write_file"]

        resumed = agent.claude_code.invoke(Command(resume=["no"]), cfg)
        assert not (workdir / "denied.txt").exists()
        tool_msgs = [m for m in resumed["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tool_msgs] == ["safe_read", "denied_write"]
        assert "Hello, World!" in str(tool_msgs[0].content)
        assert "said no" in str(tool_msgs[1].content).lower()
    finally:
        os.chdir(orig_cwd)


def test_mixed_safe_approved_and_denied_batch_preserves_order(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        exec_count = {"write": 0, "term": 0}
        cmd = f'"{sys.executable}" -c "open(\'term_ran.txt\', \'w\').write(\'ran\')"'

        agent, workdir, _ = _setup_agent_with_mock_model(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "id_read"},
                        {
                            "name": "write_file",
                            "args": {"file_path": "approved.txt", "text": "ok"},
                            "id": "id_write",
                        },
                        {"name": "terminal", "args": {"commands": cmd}, "id": "id_term"},
                        {"name": "glob_search", "args": {"pattern": "*.py"}, "id": "id_glob"},
                    ],
                ),
                AIMessage(content="Handled mixed batch."),
            ],
        )

        orig_write = agent.write_file.func
        orig_term = agent.shell.func

        def tracked_write(*a, **kw):
            exec_count["write"] += 1
            return orig_write(*a, **kw)

        def tracked_term(*a, **kw):
            exec_count["term"] += 1
            return orig_term(*a, **kw)

        monkeypatch.setattr(agent.write_file, "func", tracked_write)
        monkeypatch.setattr(agent.shell, "func", tracked_term)

        cfg: RunnableConfig = {"configurable": {"thread_id": "mixed-batch"}}
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="mixed")]}, cfg)
        assert "__interrupt__" in paused
        assert [c["tool"] for c in paused["__interrupt__"][0].value] == ["write_file", "terminal"]

        resumed = agent.claude_code.invoke(Command(resume=["yes", "no"]), cfg)
        assert "__interrupt__" not in resumed
        assert exec_count["write"] == 1
        assert exec_count["term"] == 0
        assert (workdir / "approved.txt").read_text(encoding="utf-8") == "ok"
        assert not (workdir / "term_ran.txt").exists()

        tool_msgs = [m for m in resumed["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tool_msgs] == ["id_read", "id_write", "id_term", "id_glob"]
        assert "Hello, World!" in str(tool_msgs[0].content)
        assert "Created approved.txt" in str(tool_msgs[1].content)
        assert "said no" in str(tool_msgs[2].content).lower()
        assert "add.py" in str(tool_msgs[3].content)
    finally:
        os.chdir(orig_cwd)


def test_malformed_resume_on_multi_call_interrupt_denies_all_safely(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent_with_mock_model(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "m1.txt", "text": "x"},
                            "id": "m1",
                        },
                        {
                            "name": "write_file",
                            "args": {"file_path": "m2.txt", "text": "y"},
                            "id": "m2",
                        },
                    ],
                ),
                AIMessage(content="Denied safely."),
            ],
        )

        cfg: RunnableConfig = {"configurable": {"thread_id": "malformed-resume"}}
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="go")]}, cfg)
        assert len(paused["__interrupt__"][0].value) == 2

        resumed = agent.claude_code.invoke(Command(resume="yes"), cfg)
        assert not (workdir / "m1.txt").exists()
        assert not (workdir / "m2.txt").exists()
        tool_msgs = [m for m in resumed["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tool_msgs] == ["m1", "m2"]
        assert all("said no" in str(m.content).lower() for m in tool_msgs)
    finally:
        os.chdir(orig_cwd)


def test_format_call_details_redacts_secrets(tmp_path: Path, monkeypatch) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _wd, _ = _setup_agent_with_mock_model(
            tmp_path,
            monkeypatch,
            [AIMessage(content="ok")],
            google_secret="SECRET_GEMINI_999",
        )
        rendered = agent._format_call_details(
            {
                "tool": "terminal",
                "args": {
                    "commands": "echo SECRET_GEMINI_999",
                    "api_key": "should-never-display",
                },
            }
        )
        assert "SECRET_GEMINI_999" not in rendered
        assert "should-never-display" not in rendered
        assert "[REDACTED]" in rendered
    finally:
        os.chdir(orig_cwd)


def test_ask_permission_validates_input_and_handles_batch(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _wd, _ = _setup_agent_with_mock_model(
            tmp_path,
            monkeypatch,
            [AIMessage(content="ok")],
        )
        answers = iter(["invalid", "", "2", "1", "2", "3"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(answers))

        calls = [
            {"tool": "write_file", "args": {"file_path": "a.txt", "text": "1"}},
            # Identical normalized path & content -> auto-approved by batch "always"
            {"tool": "write_file", "args": {"file_path": "./a.txt", "text": "1"}},
            # Different content -> MUST prompt again ("1" -> yes)
            {"tool": "write_file", "args": {"file_path": "a.txt", "text": "2"}},
            # Different tool -> prompts ("2" -> always)
            {"tool": "terminal", "args": {"commands": "python --version"}},
            # Different terminal command -> prompts ("3" -> no)
            {"tool": "terminal", "args": {"commands": "echo hi"}},
        ]
        result = agent.ask_permission(calls)
        assert result == ["always", "always", "yes", "always", "no"]
    finally:
        os.chdir(orig_cwd)
