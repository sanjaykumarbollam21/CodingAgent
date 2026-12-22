from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_genai.chat_models import _parse_chat_history
from langgraph.types import Command

from agent.prompts import build_system_prompt
from agent.recovery import (
    MAX_IDENTICAL_NON_RECOVERABLE_FAILURES,
    MAX_IDENTICAL_RECOVERABLE_FAILURES,
    MAX_INVALID_TOOL_CALL_REPAIRS,
    MAX_TOTAL_TURN_FAILURES,
    TurnFailureState,
    compute_action_signature,
    compute_failure_signature,
    record_denial,
    record_execution_outcome,
    sync_turn_failure_state,
)


def _setup_agent(
    tmp_path: Path,
    monkeypatch,
    side_effect: Any,
    *,
    google_secret: str = "FAKE_GOOGLE_KEY_999",
    tavily_secret: str = "tvly-FakeConfiguredKey999",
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

    import skyre

    importlib.reload(skyre)
    skyre.CURRENT_LANGUAGE = "en"
    skyre.PERMISSION_STORE.clear()
    return skyre, workdir, bound_model


def _get_failure_state(agent, cfg: RunnableConfig) -> dict[str, Any]:
    snap = agent.claude_code.get_state(cfg)
    raw = snap.values.get("failure_state") if isinstance(snap.values, dict) else None
    assert isinstance(raw, dict)
    return raw


def test_recoverable_self_correction_missing_file_bad_range_syntax_and_terminal(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        fail_cmd = f'"{sys.executable}" -c "import sys; print(\'boom\'); sys.exit(2)"'
        ok_cmd = f'"{sys.executable}" -c "print(\'ok\')"'
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # 1. Missing file -> read corrected file
                AIMessage(
                    content="",
                    tool_calls=[{"name": "read_file", "args": {"file_path": "nope.py"}, "id": "r_miss"}],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "read_file", "args": {"file_path": "hello.py"}, "id": "r_ok"}],
                ),
                # 2. Bad line range -> valid line range
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "read_file", "args": {"file_path": "hello.py", "start_line": 999}, "id": "r_bad_line"}
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "read_file", "args": {"file_path": "hello.py", "start_line": 1, "end_line": 5}, "id": "r_good_line"}
                    ],
                ),
                # 3. python_outline syntax error -> fix via edit_file -> python_outline succeeds
                AIMessage(
                    content="",
                    tool_calls=[{"name": "python_outline", "args": {"file_path": "broken.py"}, "id": "py_bad"}],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "edit_file",
                            "args": {
                                "file_path": "broken.py",
                                "old_text": "def broken(:\n",
                                "new_text": "def fixed():\n",
                            },
                            "id": "ed_fix",
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "python_outline", "args": {"file_path": "broken.py"}, "id": "py_ok"}],
                ),
                # 4. Terminal command fails -> corrected command succeeds
                AIMessage(
                    content="",
                    tool_calls=[{"name": "terminal", "args": {"commands": fail_cmd}, "id": "t_fail"}],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "terminal", "args": {"commands": ok_cmd}, "id": "t_ok"}],
                ),
                AIMessage(content="Recovered across all four tool categories."),
            ],
        )
        (workdir / "broken.py").write_text("def broken(:\n    return 1\n", encoding="utf-8")

        cfg: RunnableConfig = {"configurable": {"thread_id": "rec-cases"}}
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="recover step by step")]}, cfg)
        assert "__interrupt__" in paused  # edit_file approval
        paused2 = agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        assert "__interrupt__" in paused2  # fail_cmd terminal approval
        paused3 = agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        assert "__interrupt__" in paused3  # ok_cmd terminal approval
        res = agent.claude_code.invoke(Command(resume=["yes"]), cfg)

        assert "__interrupt__" not in res
        assert "Recovered across all four tool categories." in str(res["messages"][-1].content)
        tool_msgs = {m.tool_call_id: m for m in res["messages"] if isinstance(m, ToolMessage)}
        assert tool_msgs["r_miss"].status == "error"
        assert "Hello, World!" in str(tool_msgs["r_ok"].content)
        assert tool_msgs["r_bad_line"].status == "error"
        assert "Hello, World!" in str(tool_msgs["r_good_line"].content)
        assert tool_msgs["py_bad"].status == "error"
        assert "def fixed" in str(tool_msgs["py_ok"].content)
        assert tool_msgs["t_fail"].status == "error"
        assert "Exit code: 0" in str(tool_msgs["t_ok"].content)
    finally:
        os.chdir(orig_cwd)


def test_edit_mismatch_recover_and_success_clears_prior_identical_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # Attempt 1: bad edit on target.py
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "edit_file",
                            "args": {"file_path": "target.py", "old_text": "MISSING", "new_text": "X"},
                            "id": "e1",
                        }
                    ],
                ),
                # Read file, then apply corrected edit
                AIMessage(
                    content="",
                    tool_calls=[{"name": "read_file", "args": {"file_path": "target.py"}, "id": "r1"}],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "edit_file",
                            "args": {"file_path": "target.py", "old_text": "val = 1", "new_text": "val = 2"},
                            "id": "e2",
                        }
                    ],
                ),
                AIMessage(content="Fixed edit after inspecting file."),
            ],
        )
        (workdir / "target.py").write_text("val = 1\n", encoding="utf-8")

        cfg: RunnableConfig = {"configurable": {"thread_id": "edit-recover"}}
        p1 = agent.claude_code.invoke({"messages": [HumanMessage(content="update target")]}, cfg)
        assert "__interrupt__" in p1
        p2 = agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        assert "__interrupt__" in p2
        res = agent.claude_code.invoke(Command(resume=["yes"]), cfg)

        assert (workdir / "target.py").read_text(encoding="utf-8") == "val = 2\n"
        assert "Fixed edit" in str(res["messages"][-1].content)

        # Verify unit-level success reset clears matching identical_failures signature
        fs = TurnFailureState.empty("t1")
        err = agent.classify_tool_output("Error: old_text not found in a.py.", tool_name="edit_file")
        assert err is not None
        fs = record_execution_outcome(fs, "edit_file", {"file_path": "a.py", "old_text": "x", "new_text": "y"}, err)
        fs = record_execution_outcome(fs, "edit_file", {"file_path": "a.py", "old_text": "x", "new_text": "y"}, err)
        assert any("edit_mismatch" in k for k in fs.identical_failures)
        fs_after = record_execution_outcome(
            fs, "edit_file", {"file_path": "a.py", "old_text": "x", "new_text": "y"}, None
        )
        assert fs_after.identical_failures == {}
    finally:
        os.chdir(orig_cwd)


def test_identical_recoverable_failure_blocks_third_attempt_without_running_and_allows_different_args(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "absent.py"}, "id": "a1"}]),
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "absent.py"}, "id": "a2"}]),
                # 3rd identical attempt MUST be blocked before calling underlying tool
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "absent.py"}, "id": "a3"}]),
                # Different args MUST still execute cleanly
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "hello.py"}, "id": "a4"}]),
                AIMessage(content="Switched to hello.py cleanly."),
            ],
        )
        read_calls: list[str] = []
        orig_read = agent.read_file.func

        def spy_read(*args, **kwargs):
            fp = kwargs.get("file_path") if "file_path" in kwargs else (args[0] if args else "")
            read_calls.append(str(fp))
            return orig_read(*args, **kwargs)

        monkeypatch.setattr(agent.read_file, "func", spy_read)

        cfg: RunnableConfig = {"configurable": {"thread_id": "rec-block-3rd"}}
        res = agent.claude_code.invoke({"messages": [HumanMessage(content="try absent")]}, cfg)
        assert "__interrupt__" not in res
        assert read_calls == ["absent.py", "absent.py", "hello.py"]

        tool_msgs = {m.tool_call_id: m for m in res["messages"] if isinstance(m, ToolMessage)}
        assert "retry_exhausted" in str(tool_msgs["a3"].content)
        assert tool_msgs["a3"].status == "error"
        assert "Hello, World!" in str(tool_msgs["a4"].content)
    finally:
        os.chdir(orig_cwd)


def test_non_recoverable_failure_blocks_second_attempt_without_running(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "../secret.txt"}, "id": "nr1"}]),
                # 2nd identical path_security failure MUST be blocked before executing read_file
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "../secret.txt"}, "id": "nr2"}]),
                AIMessage(content="Stopped attempting workspace escape."),
            ],
        )
        read_calls: list[str] = []
        orig_read = agent.read_file.func

        def spy_read(*args, **kwargs):
            fp = kwargs.get("file_path") if "file_path" in kwargs else (args[0] if args else "")
            read_calls.append(str(fp))
            return orig_read(*args, **kwargs)

        monkeypatch.setattr(agent.read_file, "func", spy_read)

        cfg: RunnableConfig = {"configurable": {"thread_id": "nonrec-block-2nd"}}
        res = agent.claude_code.invoke({"messages": [HumanMessage(content="escape check")]}, cfg)
        assert read_calls == ["../secret.txt"]
        tool_msgs = {m.tool_call_id: m for m in res["messages"] if isinstance(m, ToolMessage)}
        assert tool_msgs["nr1"].status == "error"
        assert "retry_exhausted" in str(tool_msgs["nr2"].content)
        assert MAX_IDENTICAL_NON_RECOVERABLE_FAILURES == 1
        assert MAX_IDENTICAL_RECOVERABLE_FAILURES == 2
    finally:
        os.chdir(orig_cwd)


def test_stubborn_repeat_after_block_notice_stops_before_recursion_limit(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        # Model keeps emitting the exact same failed call 20 times.
        infinite_calls = [
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "ghost.py"}, "id": f"g{i}"}])
            for i in range(20)
        ]
        agent, _workdir, bound_model = _setup_agent(tmp_path, monkeypatch, infinite_calls)
        cfg: RunnableConfig = {"configurable": {"thread_id": "stubborn-loop"}, "recursion_limit": 25}
        res = agent.claude_code.invoke({"messages": [HumanMessage(content="loop test")]}, cfg)

        # Should terminate via tool_call_error well before 20 iterations:
        # call 1 -> miss (count=1), call 2 -> miss (count=2), call 3 -> blocked + notified, call 4 -> stopped at route()!
        assert bound_model.invoke.call_count == 4
        final_msg = res["messages"][-1]
        assert isinstance(final_msg, AIMessage)
        assert "retry_exhausted" in str(final_msg.content)
    finally:
        os.chdir(orig_cwd)


def test_denied_hitl_repeat_blocks_without_reprompt_while_different_args_prompt(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # 1. User denies writing blocked.txt with "v1"
                AIMessage(
                    content="",
                    tool_calls=[{"name": "write_file", "args": {"file_path": "blocked.txt", "text": "v1"}, "id": "d1"}],
                ),
                # Next user turn with materially different args -> MUST trigger HITL interrupt() cleanly
                AIMessage(
                    content="",
                    tool_calls=[{"name": "write_file", "args": {"file_path": "blocked.txt", "text": "v2"}, "id": "d3"}],
                ),
                AIMessage(content="Created with approved v2 content."),
            ],
        )
        cfg: RunnableConfig = {"configurable": {"thread_id": "deny-no-reprompt"}}
        p1 = agent.claude_code.invoke({"messages": [HumanMessage(content="write")]}, cfg)
        assert "__interrupt__" in p1

        # Deny first write -> Turn 1 ends cleanly at approval_denied with denied signature recorded
        p2 = agent.claude_code.invoke(Command(resume=["no"]), cfg)
        assert "__interrupt__" not in p2
        assert p2.get("stop_after_denial") is False
        assert "did not proceed with the action you declined" in str(p2["messages"][-1].content).lower()

        from agent.recovery import check_call_blocked, sync_turn_failure_state

        fs_after_deny = sync_turn_failure_state(p2["failure_state"], p2["messages"])
        blocked_same, cat_same, _, _ = check_call_blocked(
            fs_after_deny, "write_file", {"file_path": "blocked.txt", "text": "v1"}
        )
        blocked_diff, _, _, _ = check_call_blocked(
            fs_after_deny, "write_file", {"file_path": "blocked.txt", "text": "v2"}
        )
        assert blocked_same is True and cat_same == "permission_denied"
        assert blocked_diff is False

        # Subsequent user turn with different args prompts HITL and succeeds when approved
        p3 = agent.claude_code.invoke({"messages": [HumanMessage(content="write v2")]}, cfg)
        assert "__interrupt__" in p3
        assert p3["__interrupt__"][0].value[0]["id"] == "d3"

        res = agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        assert "__interrupt__" not in res
        assert (workdir / "blocked.txt").read_text(encoding="utf-8") == "v2"
    finally:
        os.chdir(orig_cwd)


def test_total_turn_failure_budget_exhaustion_and_thread_and_turn_isolation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        # 6 distinct missing files -> exhausts turn failure limit (MAX_TOTAL_TURN_FAILURES = 6).
        # 7th distinct file MUST be blocked immediately without running,
        # then a NEW HumanMessage in the SAME thread resets all turn budgets,
        # and Thread B remains completely independent.
        side_effects = [
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": f"m{i}.py"}, "id": f"c{i}"}])
            for i in range(MAX_TOTAL_TURN_FAILURES + 1)
        ] + [
            AIMessage(content="Turn 1 hit failure limit."),
            # Turn 2 in same thread -> resets!
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "hello.py"}, "id": "t2_ok"}]),
            AIMessage(content="Turn 2 succeeded."),
            # Thread B check -> unaffected
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "m0.py"}, "id": "tb_0"}]),
            AIMessage(content="Thread B ran cleanly."),
        ]
        agent, _workdir, _ = _setup_agent(tmp_path, monkeypatch, side_effects)

        read_calls: list[str] = []
        orig_read = agent.read_file.func

        def spy_read(*args, **kwargs):
            fp = kwargs.get("file_path") if "file_path" in kwargs else (args[0] if args else "")
            read_calls.append(str(fp))
            return orig_read(*args, **kwargs)

        monkeypatch.setattr(agent.read_file, "func", spy_read)

        cfg_a: RunnableConfig = {"configurable": {"thread_id": "thread-a"}}
        res_a1 = agent.claude_code.invoke({"messages": [HumanMessage(content="turn 1")]}, cfg_a)
        fs_a1 = _get_failure_state(agent, cfg_a)
        assert fs_a1["total_turn_failures"] == MAX_TOTAL_TURN_FAILURES
        assert fs_a1["recovery_exhausted"] is True
        tool_msgs_a1 = {m.tool_call_id: m for m in res_a1["messages"] if isinstance(m, ToolMessage)}
        assert "retry_exhausted" in str(tool_msgs_a1[f"c{MAX_TOTAL_TURN_FAILURES}"].content)
        assert f"m{MAX_TOTAL_TURN_FAILURES}.py" not in read_calls

        # Same thread, new user turn -> resets budgets completely
        res_a2 = agent.claude_code.invoke({"messages": [HumanMessage(content="turn 2")]}, cfg_a)
        fs_a2 = _get_failure_state(agent, cfg_a)
        assert fs_a2["total_turn_failures"] == 0
        assert fs_a2["recovery_exhausted"] is False
        assert fs_a2["identical_failures"] == {}
        assert "Turn 2 succeeded." in str(res_a2["messages"][-1].content)

        # Thread B works independently
        cfg_b: RunnableConfig = {"configurable": {"thread_id": "thread-b"}}
        res_b = agent.claude_code.invoke({"messages": [HumanMessage(content="thread b turn")]}, cfg_b)
        assert "m0.py" in read_calls[-1:]
        assert "Thread B ran cleanly." in str(res_b["messages"][-1].content)
    finally:
        os.chdir(orig_cwd)


def test_clear_command_resets_failure_state_preserving_memory_and_other_threads(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "../out.txt"}, "id": "x1"}]),
                AIMessage(content="A failed."),
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "../out.txt"}, "id": "y1"}]),
                AIMessage(content="B failed."),
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "../out.txt"}, "id": "x2"}]),
                AIMessage(content="A retried after /clear."),
            ],
        )
        (workdir / "MEMORY.md").write_text("# Memory\n- keep-me\n", encoding="utf-8")

        cfg_a: RunnableConfig = {"configurable": {"thread_id": "clear-a"}}
        cfg_b: RunnableConfig = {"configurable": {"thread_id": "clear-b"}}
        agent.claude_code.invoke({"messages": [HumanMessage(content="go a")]}, cfg_a)
        agent.claude_code.invoke({"messages": [HumanMessage(content="go b")]}, cfg_b)
        assert _get_failure_state(agent, cfg_a)["total_turn_failures"] == 1
        assert _get_failure_state(agent, cfg_b)["total_turn_failures"] == 1

        agent.clear_conversation("clear-a")
        assert agent.claude_code.get_state(cfg_a).values == {}
        assert _get_failure_state(agent, cfg_b)["total_turn_failures"] == 1
        assert "keep-me" in (workdir / "MEMORY.md").read_text(encoding="utf-8")

        # Thread A runs fresh post-/clear without carrying old failure counts
        res_a_fresh = agent.claude_code.invoke({"messages": [HumanMessage(content="fresh a")]}, cfg_a)
        assert "A retried after /clear." in str(res_a_fresh["messages"][-1].content)
    finally:
        os.chdir(orig_cwd)


def test_invalid_tool_calls_bounded_repair_gemini_pairing_and_secret_redaction(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        captured_prompts: list[list[Any]] = []
        raw_secret = "AIzaSyFakeProviderLeak987654321"
        responses = [
            AIMessage(
                content="",
                tool_calls=[],
                invalid_tool_calls=[
                    {
                        "name": "read_file",
                        "args": f'{{"api_key": "{raw_secret}", broken json',
                        "id": "inv_1",
                        "error": f"Invalid JSON near key {raw_secret}",
                        "type": "invalid_tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "read_file", "args": {"file_path": "hello.py"}, "id": "fixed_1"}],
            ),
            AIMessage(content="Repaired malformed call cleanly."),
        ]

        def side_effect(msgs):
            captured_prompts.append(list(msgs))
            # Prove Gemini _parse_chat_history never raises on projected messages
            _bottom, parsed = _parse_chat_history(msgs)
            assert parsed
            return responses.pop(0)

        agent, _workdir, _ = _setup_agent(tmp_path, monkeypatch, side_effect, google_secret=raw_secret)
        cfg: RunnableConfig = {"configurable": {"thread_id": "invalid-repair"}}
        res = agent.claude_code.invoke({"messages": [HumanMessage(content="read hello")]}, cfg)

        assert "Repaired malformed call cleanly." in str(res["messages"][-1].content)
        # Ensure NO synthetic ToolMessage or extra HumanMessage was added for invalid_tool_calls
        human_msgs = [m for m in res["messages"] if isinstance(m, HumanMessage)]
        tool_msgs = [m for m in res["messages"] if isinstance(m, ToolMessage)]
        assert len(human_msgs) == 1
        assert [m.tool_call_id for m in tool_msgs] == ["fixed_1"]

        # Prompt 1: no repair notice; Prompt 2: transient redacted repair notice in SystemMessage; Prompt 3: cleared!
        assert "TRANSIENT TOOL-CALL REPAIR NOTICE" not in str(captured_prompts[0][0].content)
        sys2 = str(captured_prompts[1][0].content)
        assert "TRANSIENT TOOL-CALL REPAIR NOTICE" in sys2
        assert raw_secret not in sys2
        assert "broken json" not in sys2
        assert "TRANSIENT TOOL-CALL REPAIR NOTICE" not in str(captured_prompts[2][0].content)

        # Checkpoint must NEVER contain the leaked secret
        serialized_fs = json.dumps(_get_failure_state(agent, cfg))
        assert raw_secret not in serialized_fs
    finally:
        os.chdir(orig_cwd)


def test_invalid_tool_calls_exhaustion_stops_cleanly(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        always_invalid = [
            AIMessage(
                content="",
                tool_calls=[],
                invalid_tool_calls=[
                    {
                        "name": "read_file",
                        "args": "{bad",
                        "id": f"bad_{i}",
                        "error": "JSON parse error",
                        "type": "invalid_tool_call",
                    }
                ],
            )
            for i in range(10)
        ]
        agent, _workdir, bound_model = _setup_agent(tmp_path, monkeypatch, always_invalid)
        cfg: RunnableConfig = {"configurable": {"thread_id": "invalid-exhaust"}}
        res = agent.claude_code.invoke({"messages": [HumanMessage(content="broken calls")]}, cfg)

        # Initial call + MAX_INVALID_TOOL_CALL_REPAIRS (2) retries = 3 invokes total -> stops at route()
        assert bound_model.invoke.call_count == MAX_INVALID_TOOL_CALL_REPAIRS + 1
        assert "retry_exhausted" in str(res["messages"][-1].content)
    finally:
        os.chdir(orig_cwd)


def test_mixed_valid_and_invalid_tool_calls_preserve_valid_and_pass_repair_feedback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        captured_prompts: list[list[Any]] = []
        responses = [
            AIMessage(
                content="",
                tool_calls=[{"name": "read_file", "args": {"file_path": "hello.py"}, "id": "ok_mix"}],
                invalid_tool_calls=[
                    {
                        "name": "write_file",
                        "args": "{corrupt",
                        "id": "bad_mix",
                        "error": "Missing required text argument",
                        "type": "invalid_tool_call",
                    }
                ],
            ),
            AIMessage(content="Read valid call and noted repair feedback."),
        ]

        def side_effect(msgs):
            captured_prompts.append(list(msgs))
            _bottom, parsed = _parse_chat_history(msgs)
            assert parsed
            return responses.pop(0)

        agent, _workdir, _ = _setup_agent(tmp_path, monkeypatch, side_effect)
        cfg: RunnableConfig = {"configurable": {"thread_id": "mixed-valid-invalid"}}
        res = agent.claude_code.invoke({"messages": [HumanMessage(content="mixed batch")]}, cfg)

        tool_msgs = [m for m in res["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tool_msgs] == ["ok_mix"]
        assert "Hello, World!" in str(tool_msgs[0].content)
        assert "TRANSIENT TOOL-CALL REPAIR NOTICE" in str(captured_prompts[1][0].content)
        assert "Missing required text argument" in str(captured_prompts[1][0].content)
    finally:
        os.chdir(orig_cwd)


def test_intra_batch_dependency_skips_dependent_and_allows_unrelated(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        exec_calls: list[str] = []
        ok_cmd = f'"{sys.executable}" -c "print(\'should_not_run\')"'
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # Batch 1: failed edit_file("a.py") -> read_file("other.py") STILL runs,
                # read_file("a.py") & terminal(...) SKIPPED as dependency_failed!
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "edit_file",
                            "args": {"file_path": "a.py", "old_text": "MISSING", "new_text": "X"},
                            "id": "dep_edit",
                        },
                        {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "dep_unrel_read"},
                        {"name": "read_file", "args": {"file_path": "a.py"}, "id": "dep_same_read"},
                        {"name": "terminal", "args": {"commands": ok_cmd}, "id": "dep_term"},
                    ],
                ),
                AIMessage(content="Dependency checks handled cleanly."),
            ],
        )
        (workdir / "a.py").write_text("x = 1\n", encoding="utf-8")

        orig_read = agent.read_file.func
        orig_term = agent.shell.func

        def spy_read(*args, **kwargs):
            fp = kwargs.get("file_path") if "file_path" in kwargs else (args[0] if args else "")
            exec_calls.append(f"read:{fp}")
            return orig_read(*args, **kwargs)

        def spy_term(*args, **kwargs):
            exec_calls.append("terminal")
            return orig_term(*args, **kwargs)

        monkeypatch.setattr(agent.read_file, "func", spy_read)
        monkeypatch.setattr(agent.shell, "func", spy_term)

        cfg: RunnableConfig = {"configurable": {"thread_id": "dep-batch"}}
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="dep test")]}, cfg)
        assert "__interrupt__" in paused
        # Approve both edit_file and terminal; edit_file fails with edit_mismatch
        res = agent.claude_code.invoke(Command(resume=["yes", "yes"]), cfg)

        assert exec_calls == ["read:hello.py"]
        tool_msgs = {m.tool_call_id: m for m in res["messages"] if isinstance(m, ToolMessage)}
        assert tool_msgs["dep_edit"].status == "error"
        assert "Hello, World!" in str(tool_msgs["dep_unrel_read"].content)
        assert "dependency_failed" in str(tool_msgs["dep_same_read"].content)
        assert "dependency_failed" in str(tool_msgs["dep_term"].content)
        # Only dep_edit counts toward total_turn_failures (1), NOT the 2 dependency_failed skips
        assert _get_failure_state(agent, cfg)["total_turn_failures"] == 1
    finally:
        os.chdir(orig_cwd)


def test_uncertain_timeout_still_aborts_all_remaining_batch_calls(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "terminal", "args": {"commands": "sleep 99", "timeout": 1}, "id": "u_term"},
                        {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "u_read"},
                    ],
                ),
                AIMessage(content="Aborted remaining batch safely."),
            ],
        )
        monkeypatch.setattr(
            agent.shell,
            "func",
            lambda *_a, **_kw: "Status: timeout\nExit code: N/A\nError: command timed out after 1s and was terminated.",
        )
        cfg: RunnableConfig = {"configurable": {"thread_id": "uncertain-abort"}}
        agent.claude_code.invoke({"messages": [HumanMessage(content="run timeout")]}, cfg)
        res = agent.claude_code.invoke(Command(resume=["yes"]), cfg)

        tool_msgs = {m.tool_call_id: m for m in res["messages"] if isinstance(m, ToolMessage)}
        assert "timeout" in str(tool_msgs["u_term"].content).lower()
        assert "batch_aborted" in str(tool_msgs["u_read"].content)
        assert _get_failure_state(agent, cfg)["total_turn_failures"] == 1
    finally:
        os.chdir(orig_cwd)


def test_hitl_replay_single_counts_denial_and_checkpoint_contains_no_secrets(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        raw_secret = "tvly-FakeSecretValueInsideArgs12345"
        agent, _workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "cfg.txt", "text": f"token={raw_secret}"},
                            "id": "sec_w1",
                        }
                    ],
                ),
                AIMessage(content="Noted denial without leaking secret."),
            ],
            tavily_secret=raw_secret,
        )
        cfg: RunnableConfig = {"configurable": {"thread_id": "hitl-replay-count"}}
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="save token")]}, cfg)
        assert "__interrupt__" in paused
        # Before resume, denied_signatures must still be empty
        assert _get_failure_state(agent, cfg)["denied_signatures"] == []

        agent.claude_code.invoke(Command(resume=["no"]), cfg)
        fs_after = _get_failure_state(agent, cfg)
        assert len(fs_after["denied_signatures"]) == 1
        assert raw_secret not in json.dumps(fs_after)

        # Repeated resume on already completed turn must NOT duplicate or mutate state
        _repeat = agent.claude_code.invoke(Command(resume=["no"]), cfg)
        assert len(_get_failure_state(agent, cfg)["denied_signatures"]) == 1
    finally:
        os.chdir(orig_cwd)


def test_recovery_unit_helpers_and_prompt_guidance(tmp_path: Path) -> None:
    sig1 = compute_action_signature("write_file", {"file_path": "./a.py", "text": "one", "append": False})
    sig2 = compute_action_signature("write_file", {"append": False, "text": "one", "file_path": "a.py"})
    sig3 = compute_action_signature("write_file", {"file_path": "a.py", "text": "two", "append": False})
    assert sig1 == sig2
    assert sig1 != sig3

    fsig = compute_failure_signature("read_file", "not_found", {"file_path": "x.py"})
    assert fsig.startswith("read_file:not_found:")

    # Pure turn sync preserves history when anchor unchanged
    m1 = HumanMessage(content="u1", id="h1")
    fs0 = sync_turn_failure_state(None, [m1])
    fs1 = record_denial(fs0, "terminal", {"commands": "echo 1"})
    fs_same = sync_turn_failure_state(fs1.to_dict(), [m1, AIMessage(content="ok")])
    assert fs_same.denied_signatures == fs1.denied_signatures

    m2 = HumanMessage(content="u2", id="h2")
    fs_new = sync_turn_failure_state(fs1.to_dict(), [m1, AIMessage(content="ok"), m2])
    assert fs_new.turn_anchor == "2:h2"
    assert fs_new.denied_signatures == ()

    # Prompt includes self-correction guidance and transient repair feedback
    sys_msg = build_system_prompt(tmp_path, repair_feedback="- 'read_file': Invalid JSON")
    content = str(sys_msg.content)
    assert "blocked" in content.lower()
    assert "denied" in content.lower()
    assert "TRANSIENT TOOL-CALL REPAIR NOTICE" in content
    assert "Invalid JSON" in content


def test_mixed_hitl_denied_and_invalid_tool_calls_preserves_repair_feedback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        captured_prompts: list[list[Any]] = []
        responses = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "write_file", "args": {"file_path": "nope.txt", "text": "x"}, "id": "hd_1"}
                ],
                invalid_tool_calls=[
                    {
                        "name": "read_file",
                        "args": "{broken",
                        "id": "hb_1",
                        "error": "Bad JSON format",
                        "type": "invalid_tool_call",
                    }
                ],
            ),
            AIMessage(content="Acknowledged repair notice on follow-up turn."),
        ]

        def side_effect(msgs):
            captured_prompts.append(list(msgs))
            return responses.pop(0)

        agent, workdir, _ = _setup_agent(tmp_path, monkeypatch, side_effect)
        cfg: RunnableConfig = {"configurable": {"thread_id": "mixed-deny-invalid"}}
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="mixed hitl")]}, cfg)
        assert "__interrupt__" in paused
        res = agent.claude_code.invoke(Command(resume=["no"]), cfg)

        assert not (workdir / "nope.txt").exists()
        assert res["messages"][-1].content == "I did not proceed with the action you declined. What would you like me to do next?"
        assert res.get("stop_after_denial") is False
        repair_fb = res["failure_state"]["pending_repair_feedback"] or ""
        assert "Malformed tool call(s) were ignored" in repair_fb
        assert "Bad JSON format" in repair_fb

        # Follow-up user turn on the same thread proceeds normally
        res2 = agent.claude_code.invoke({"messages": [HumanMessage(content="continue")]}, cfg)
        assert res2["messages"][-1].content == "Acknowledged repair notice on follow-up turn."
    finally:
        os.chdir(orig_cwd)


def test_repeated_unknown_tool_and_non_mapping_args_terminate_cleanly(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        # 1. Repeated unknown tool names
        unknown_responses = [
            AIMessage(content="", tool_calls=[{"name": "unknown_magic_tool", "args": {"x": 1}, "id": f"uk_{i}"}])
            for i in range(12)
        ]
        agent1, _wd1, bound1 = _setup_agent(tmp_path / "uk", monkeypatch, unknown_responses)
        res1 = agent1.claude_code.invoke(
            {"messages": [HumanMessage(content="use unknown tool")]},
            {"configurable": {"thread_id": "uk-loop"}, "recursion_limit": 25},
        )
        # 1st fail -> 2nd fail -> 3rd blocked+notified in tools() -> 4th stopped in route()
        assert bound1.invoke.call_count == 4
        assert "retry_exhausted" in str(res1["messages"][-1].content)

        # 2. Repeated non-mapping arguments (using model_construct to preserve list args)
        nonmap_responses = [
            AIMessage.model_construct(
                content="",
                tool_calls=[{"name": "read_file", "args": ["bad-list"], "id": f"nm_{i}"}],
            )
            for i in range(12)
        ]
        agent2, _wd2, bound2 = _setup_agent(tmp_path / "nm", monkeypatch, nonmap_responses)
        res2 = agent2.claude_code.invoke(
            {"messages": [HumanMessage(content="use non-mapping args")]},
            {"configurable": {"thread_id": "nm-loop"}, "recursion_limit": 25},
        )
        assert bound2.invoke.call_count == 4
        assert "retry_exhausted" in str(res2["messages"][-1].content)
    finally:
        os.chdir(orig_cwd)


def test_mixed_schema_invalid_changed_invalid_args_and_unusable_ids(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        # 1. Mixed schema-invalid + valid calls, and changed invalid arguments
        responses = [
            AIMessage.model_construct(
                content="",
                tool_calls=[{"name": "read_file", "args": ["bad-1"], "id": "sv1"}],
            ),
            AIMessage.model_construct(
                content="",
                tool_calls=[{"name": "read_file", "args": ["bad-1"], "id": "sv2"}],
            ),
            # 3rd identical invalid args is blocked, while valid call in the same batch still executes!
            AIMessage.model_construct(
                content="",
                tool_calls=[
                    {"name": "read_file", "args": ["bad-1"], "id": "sv3"},
                    {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "sv_ok"},
                ],
            ),
            # Changed invalid argument ("bad-2") runs validation (not prematurely blocked)
            AIMessage.model_construct(
                content="",
                tool_calls=[{"name": "read_file", "args": ["bad-2"], "id": "sv4"}],
            ),
            # Repeating already-notified blocked ("bad-1") + already-notified blocked valid call stops cleanly
            AIMessage.model_construct(
                content="",
                tool_calls=[{"name": "read_file", "args": ["bad-1"], "id": "sv5"}],
            ),
        ]
        agent1, _wd1, bound1 = _setup_agent(tmp_path / "mix_sv", monkeypatch, responses)
        cfg1: RunnableConfig = {"configurable": {"thread_id": "mix-sv"}}
        res1 = agent1.claude_code.invoke({"messages": [HumanMessage(content="mix schema invalid")]}, cfg1)

        assert bound1.invoke.call_count == 5
        tool_msgs = {m.tool_call_id: m for m in res1["messages"] if isinstance(m, ToolMessage)}
        assert "retry_exhausted" in str(tool_msgs["sv3"].content)
        assert "Hello, World!" in str(tool_msgs["sv_ok"].content)
        assert "invalid_arguments" in str(tool_msgs["sv4"].content)
        assert "retry_exhausted" in str(res1["messages"][-1].content)

        # 2. Missing & duplicate IDs remain strictly fail-safe (zero tool execution, no fake IDs)
        missing_id_ai = AIMessage.model_construct(
            content="",
            tool_calls=[{"name": "read_file", "args": {"file_path": "hello.py"}, "id": ""}],
        )
        dup_id_ai = AIMessage.model_construct(
            content="",
            tool_calls=[
                {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "same_id"},
                {"name": "glob_search", "args": {"pattern": "*.py"}, "id": "same_id"},
            ],
        )
        agent_miss, _wd_m, _ = _setup_agent(tmp_path / "miss_id", monkeypatch, [missing_id_ai])
        res_miss = agent_miss.claude_code.invoke(
            {"messages": [HumanMessage(content="missing id")]},
            {"configurable": {"thread_id": "miss-id"}},
        )
        assert not any(isinstance(m, ToolMessage) for m in res_miss["messages"])
        assert "malformed tool call" in str(res_miss["messages"][-1].content).lower()

        agent_dup, _wd_d, _ = _setup_agent(tmp_path / "dup_id", monkeypatch, [dup_id_ai])
        res_dup = agent_dup.claude_code.invoke(
            {"messages": [HumanMessage(content="dup id")]},
            {"configurable": {"thread_id": "dup-id"}},
        )
        assert not any(isinstance(m, ToolMessage) for m in res_dup["messages"])
        assert "malformed tool call" in str(res_dup["messages"][-1].content).lower()
    finally:
        os.chdir(orig_cwd)


def test_within_batch_six_failure_enforcement_dependencies_and_independent_calls(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # Batch 1: failed edit (1), dependency-skipped read of a.py (does NOT count!),
                # independent read hello.py (runs cleanly), plus missing read #2 -> total=2.
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "edit_file",
                            "args": {"file_path": "a.py", "old_text": "MISSING", "new_text": "X"},
                            "id": "b1_e",
                        },
                        {"name": "read_file", "args": {"file_path": "a.py"}, "id": "b1_dep"},
                        {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "b1_ok"},
                        {"name": "read_file", "args": {"file_path": "miss_b1.py"}, "id": "b1_m2"},
                    ],
                ),
                # Batch 2 (total=2 going in): independent ok read + 4 missing reads reaching 6 midway,
                # then 7th & 8th operations (both missing read and valid read) MUST be blocked without running!
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "b2_ok_before"},
                        {"name": "read_file", "args": {"file_path": "miss_b2_3.py"}, "id": "b2_m3"},
                        {"name": "read_file", "args": {"file_path": "miss_b2_4.py"}, "id": "b2_m4"},
                        {"name": "read_file", "args": {"file_path": "miss_b2_5.py"}, "id": "b2_m5"},
                        {"name": "read_file", "args": {"file_path": "miss_b2_6.py"}, "id": "b2_m6"},
                        {"name": "read_file", "args": {"file_path": "miss_b2_7.py"}, "id": "b2_m7_blocked"},
                        {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "b2_ok_after_blocked"},
                    ],
                ),
                AIMessage(content="Mid-batch six-failure limit enforced accurately."),
            ],
        )
        (workdir / "a.py").write_text("x = 1\n", encoding="utf-8")

        read_calls: list[str] = []
        orig_read = agent.read_file.func

        def spy_read(*args, **kwargs):
            fp = kwargs.get("file_path") if "file_path" in kwargs else (args[0] if args else "")
            read_calls.append(str(fp))
            return orig_read(*args, **kwargs)

        monkeypatch.setattr(agent.read_file, "func", spy_read)

        cfg: RunnableConfig = {"configurable": {"thread_id": "mid-batch-limit"}}
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="batch test")]}, cfg)
        assert "__interrupt__" in paused
        res = agent.claude_code.invoke(Command(resume=["yes"]), cfg)

        # Dependency skip & post-6th calls did NOT invoke read_file
        assert read_calls == [
            "hello.py",
            "miss_b1.py",
            "hello.py",
            "miss_b2_3.py",
            "miss_b2_4.py",
            "miss_b2_5.py",
            "miss_b2_6.py",
        ]
        tool_msgs = {m.tool_call_id: m for m in res["messages"] if isinstance(m, ToolMessage)}
        assert "dependency_failed" in str(tool_msgs["b1_dep"].content)
        assert "Hello, World!" in str(tool_msgs["b1_ok"].content)
        assert "Hello, World!" in str(tool_msgs["b2_ok_before"].content)
        assert tool_msgs["b2_m6"].status == "error" and "not_found" in str(tool_msgs["b2_m6"].content).lower() or "does not exist" in str(tool_msgs["b2_m6"].content).lower()
        assert "retry_exhausted" in str(tool_msgs["b2_m7_blocked"].content)
        assert "retry_exhausted" in str(tool_msgs["b2_ok_after_blocked"].content)

        fs = _get_failure_state(agent, cfg)
        assert fs["total_turn_failures"] == MAX_TOTAL_TURN_FAILURES
        assert fs["recovery_exhausted"] is True
    finally:
        os.chdir(orig_cwd)


def test_post_exhaustion_plan_block_exception_allows_only_marking_step_blocked(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # Step 1: Create plan with step-1 (in_progress/pending) & step-2 (pending) and exhaust 6 failures in one batch
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "create_plan", "args": {"goal": "Fix build", "steps": ["Inspect", "Verify"]}, "id": "p_create"},
                        {"name": "update_plan_step", "args": {"step_id": "step-2", "status": "completed"}, "id": "p_comp2"},
                        {"name": "read_file", "args": {"file_path": "f1.py"}, "id": "f1"},
                        {"name": "read_file", "args": {"file_path": "f2.py"}, "id": "f2"},
                        {"name": "read_file", "args": {"file_path": "f3.py"}, "id": "f3"},
                        {"name": "read_file", "args": {"file_path": "f4.py"}, "id": "f4"},
                        {"name": "read_file", "args": {"file_path": "f5.py"}, "id": "f5"},
                        {"name": "read_file", "args": {"file_path": "f6.py"}, "id": "f6"},
                        {"name": "read_file", "args": {"file_path": "f7.py"}, "id": "f7_blocked"},
                    ],
                ),
                # Next model response after exhaustion + __recovery_exhausted__ notice:
                # 1. update_plan_step(step-1, "blocked") -> ALLOWED
                # 2. update_plan_step(step-1, "completed") -> PROHIBITED
                # 3. update_plan_step(step-2, "blocked") -> PROHIBITED (step-2 is already completed!)
                # 4. create_plan(...) -> PROHIBITED
                # 5. clear_plan() -> PROHIBITED
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "update_plan_step",
                            "args": {"step_id": "step-1", "status": "blocked", "note": "6 files missing"},
                            "id": "p_blk1",
                        },
                        {
                            "name": "update_plan_step",
                            "args": {"step_id": "step-1", "status": "completed"},
                            "id": "p_comp1_denied",
                        },
                        {
                            "name": "update_plan_step",
                            "args": {"step_id": "step-2", "status": "blocked", "note": "cannot reopen"},
                            "id": "p_blk2_denied",
                        },
                        {
                            "name": "create_plan",
                            "args": {"goal": "Bypass", "steps": ["Other"]},
                            "id": "p_recreate_denied",
                        },
                        {
                            "name": "clear_plan",
                            "args": {},
                            "id": "p_clear_denied",
                        },
                    ],
                ),
                # Repeating exact identical already-blocked step-1 + note is treated as blocked no-op -> stops cleanly
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "update_plan_step",
                            "args": {"step_id": "step-1", "status": "blocked", "note": "6 files missing"},
                            "id": "p_blk1_repeat",
                        }
                    ],
                ),
            ],
        )

        cfg: RunnableConfig = {"configurable": {"thread_id": "plan-exhaust-exc"}}
        res = agent.claude_code.invoke({"messages": [HumanMessage(content="exhaust and block plan")]}, cfg)

        tool_msgs = {m.tool_call_id: m for m in res["messages"] if isinstance(m, ToolMessage)}
        assert "retry_exhausted" in str(tool_msgs["f7_blocked"].content)
        assert "[!] BLOCKED" in str(tool_msgs["p_blk1"].content)
        assert "retry_exhausted" in str(tool_msgs["p_comp1_denied"].content)
        assert "retry_exhausted" in str(tool_msgs["p_blk2_denied"].content)
        assert "retry_exhausted" in str(tool_msgs["p_recreate_denied"].content)
        assert "retry_exhausted" in str(tool_msgs["p_clear_denied"].content)
        assert "retry_exhausted" in str(res["messages"][-1].content)

        # Verify persisted plan reflects ONLY allowed step-1 -> blocked + preserved step-2 -> completed
        plan = agent.get_thread_plan(cfg)
        assert plan is not None
        steps_by_id = {s["id"]: s for s in plan["steps"]}
        assert steps_by_id["step-1"]["status"] == "blocked"
        assert steps_by_id["step-1"]["note"] == "6 files missing"
        assert steps_by_id["step-2"]["status"] == "completed"
    finally:
        os.chdir(orig_cwd)


def test_phase13_4_debugging_targeted_fix_reverify_and_new_failure_distinction(
    tmp_path: Path, monkeypatch
) -> None:
    import io
    import subprocess
    from unittest.mock import patch

    orig_cwd = Path.cwd()
    try:
        agent, workdir, bound_model = _setup_agent(tmp_path, monkeypatch, [])
        (workdir / "math_ops.py").write_text(
            "def mul(a: int, b: int) -> int:\n    return a + b\n\n"
            "def keep_fn() -> str:\n    return 'untouched'\n",
            encoding="utf-8",
        )
        (workdir / "other.py").write_text("OTHER = 1\n", encoding="utf-8")
        (workdir / "tests").mkdir()
        (workdir / "tests" / "test_math_ops.py").write_text(
            "from math_ops import mul\n\ndef test_mul():\n    assert mul(3, 4) == 12\n",
            encoding="utf-8",
        )

        # Scenario A: failing pytest -> targeted edit -> re-run pytest -> new unrelated failure
        bound_model.invoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "dbg_pt1", "name": "run_pytest", "args": {"paths": ["tests/test_math_ops.py"]}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "dbg_e1",
                        "name": "edit_file",
                        "args": {
                            "file_path": "math_ops.py",
                            "old_text": "return a + b",
                            "new_text": "return a * b",
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "dbg_pt2", "name": "run_pytest", "args": {"paths": ["tests/test_math_ops.py"]}}
                ],
            ),
            AIMessage(
                content="Original mul() failure resolved, but re-verification hit a new unrelated failure in test_other."
            ),
        ]

        popen_outcomes = iter(
            [
                (b"FAILED tests/test_math_ops.py::test_mul - assert 7 == 12\n1 failed in 0.01s\n", 1),
                (b"FAILED tests/test_math_ops.py::test_other - AssertionError: new failure\n1 failed in 0.01s\n", 1),
            ]
        )

        def _fake_popen(*_a, **_kw):
            out_b, rc = next(popen_outcomes)
            proc = MagicMock()
            proc.returncode = rc
            proc.poll.return_value = rc
            proc.stdout = io.BytesIO(out_b)
            proc.stderr = io.BytesIO(b"")
            proc.wait.return_value = rc
            return proc

        cfg = agent.build_run_config(thread_id="dbg-new-fail")
        with patch.object(subprocess, "Popen", _fake_popen):
            r1 = agent.run_turn_service("Debug and fix mul() in math_ops.py", cfg)
            assert r1.status == "interrupted"
            r2 = agent.resume_turn_service(cfg, decisions={"dbg_pt1": "yes"})
            assert r2.status == "interrupted"
            r3 = agent.resume_turn_service(cfg, decisions={"dbg_e1": "yes"})
            assert r3.status == "interrupted"
            r4 = agent.resume_turn_service(cfg, decisions={"dbg_pt2": "yes"})

        assert r4.status == "completed"
        assert "new unrelated failure" in str(r4.messages[-1].content)
        math_text = (workdir / "math_ops.py").read_text(encoding="utf-8")
        assert "return a * b" in math_text
        assert "def keep_fn() -> str:" in math_text
        assert (workdir / "other.py").read_text(encoding="utf-8") == "OTHER = 1\n"

        # Scenario B: Approval denial prevents fix
        bound_model.invoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "dbg_deny",
                        "name": "edit_file",
                        "args": {
                            "file_path": "other.py",
                            "old_text": "OTHER = 1",
                            "new_text": "OTHER = 99",
                        },
                    }
                ],
            ),
        ]
        r_d1 = agent.run_turn_service("Modify other.py", cfg)
        assert r_d1.status == "interrupted"
        r_d2 = agent.resume_turn_service(cfg, decisions={"dbg_deny": "no"})
        assert r_d2.status == "completed"
        assert (workdir / "other.py").read_text(encoding="utf-8") == "OTHER = 1\n"
    finally:
        os.chdir(orig_cwd)
