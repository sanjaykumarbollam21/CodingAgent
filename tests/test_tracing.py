from __future__ import annotations

import dataclasses
import importlib
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from agent.tracing import (
    MAX_ACTION_DIGEST_HEX_CHARS,
    MAX_SERIALIZED_TRACE_BYTES,
    MAX_SUMMARY_CHARS,
    MAX_TRACE_DISPLAY_EVENTS,
    MAX_TRACE_EVENTS_PER_THREAD,
    MAX_TRACE_EVENTS_PER_TURN,
    MAX_TRACE_OUTPUT_CHARS,
    ThreadRuntimeTraceStore,
    TraceEvent,
    TraceValidationError,
    TurnTraceState,
    format_execution_trace,
    make_trace_event,
    safe_action_digest_prefix,
)


def _setup_agent(
    tmp_path: Path,
    monkeypatch,
    side_effect: Any,
    *,
    google_secret: str = "AIzaSyFakeTracingSecretKey1234567",
    tavily_secret: str = "tvly-FakeTracingTavilySecret12345",
):
    import langchain.chat_models as lcm

    import config as cfg_mod

    workdir = tmp_path / "my_project"
    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=workdir,
        google_api_key=google_secret,
        tavily_api_key=tavily_secret,
        assemblyai_api_key="aai_secret_99999",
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


def test_trace_event_immutability_and_validation() -> None:
    ev = make_trace_event(
        seq=1,
        idempotency_key="turn0:llm:1",
        thread_id="t1",
        turn_anchor="0:h1",
        event_type="llm_call",
        outcome="ok",
        duration_ms=12.3456,
        action_digest="abcdef0123456789ffff",
        summary="LLM call completed cleanly.",
        metrics={"projected_messages": 2, "secret_string": "must-drop"},
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        ev.summary = "mutated"  # type: ignore[misc]

    assert ev.duration_ms == 12.346
    assert ev.action_digest is not None
    assert len(ev.action_digest) == MAX_ACTION_DIGEST_HEX_CHARS
    assert ev.metrics == {"projected_messages": 2}

    with pytest.raises(TraceValidationError):
        TraceEvent.from_dict("not-a-dict")
    with pytest.raises(TraceValidationError):
        TraceEvent.from_dict({"seq": 0, "event_type": "llm_call", "outcome": "ok"})
    with pytest.raises(TraceValidationError):
        TraceEvent.from_dict({"seq": 1, "event_type": "bogus", "outcome": "ok"})
    with pytest.raises(TraceValidationError):
        TraceEvent.from_dict({"seq": 1, "event_type": "llm_call", "outcome": "bogus"})
    with pytest.raises(TraceValidationError):
        TraceEvent.from_dict({"seq": 1, "event_type": "llm_call", "outcome": "ok", "duration_ms": -1})


@pytest.mark.parametrize(
    "bad_duration",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
    ],
)
def test_trace_event_from_dict_rejects_non_finite_and_overflow_durations(bad_duration: float) -> None:
    with pytest.raises(TraceValidationError, match="finite"):
        TraceEvent.from_dict(
            {"seq": 1, "event_type": "llm_call", "outcome": "ok", "duration_ms": bad_duration}
        )


@pytest.mark.parametrize(
    ("raw_duration", "expected_duration"),
    [
        (0, 0.0),
        (25, 25.0),
        (12.3456, 12.346),
    ],
)
def test_trace_event_from_dict_accepts_valid_durations(
    raw_duration: float,
    expected_duration: float,
) -> None:
    ev = TraceEvent.from_dict(
        {"seq": 1, "event_type": "llm_call", "outcome": "ok", "duration_ms": raw_duration}
    )
    assert ev.duration_ms == expected_duration


def test_turn_trace_state_sequence_dedup_limits_and_serialized_size() -> None:
    ts = TurnTraceState.empty("0:h1")
    ts = ts.append_event(
        idempotency_key="same-key",
        thread_id="t1",
        event_type="llm_call",
        outcome="ok",
        summary="First event",
    )
    ts_dup = ts.append_event(
        idempotency_key="same-key",
        thread_id="t1",
        event_type="llm_call",
        outcome="ok",
        summary="Duplicate replay must not record",
    )
    assert ts_dup == ts
    assert len(ts.events) == 1
    assert ts.next_seq == 2

    # Per-turn limit (100) evicts oldest current-turn events deterministically
    for i in range(MAX_TRACE_EVENTS_PER_TURN + 25):
        ts = ts.append_event(
            idempotency_key=f"ev-{i}",
            thread_id="t1",
            event_type="tool_executed",
            outcome="ok",
            summary=f"Step {i}",
        )
    assert len(ts.current_turn_events) == MAX_TRACE_EVENTS_PER_TURN
    assert ts.events[-1].seq == MAX_TRACE_EVENTS_PER_TURN + 26

    # Advance across turns to exceed thread limit (250) and enforce serialized size cap
    for turn in range(2, 6):
        ts = TurnTraceState.from_dict(ts.to_dict(), expected_anchor=f"{turn}:h{turn}")
        assert len(ts.current_turn_events) == 0
        for i in range(80):
            ts = ts.append_event(
                idempotency_key=f"t{turn}-{i}",
                thread_id="t1",
                event_type="tool_executed",
                outcome="ok",
                summary="x" * (MAX_SUMMARY_CHARS + 50),
            )
    assert len(ts.events) <= MAX_TRACE_EVENTS_PER_THREAD
    encoded = json.dumps(ts.to_dict(), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(encoded) <= MAX_SERIALIZED_TRACE_BYTES


def test_runtime_trace_store_thread_isolation_and_bounds() -> None:
    store = ThreadRuntimeTraceStore()
    assert store.record(None, turn_anchor="0:h1", event_type="llm_error", outcome="error", summary="ignore") is None
    assert store.record("   ", turn_anchor="0:h1", event_type="llm_error", outcome="error", summary="ignore") is None

    store.record("tA", turn_anchor="0:h1", event_type="llm_error", outcome="error", summary="A1")
    store.record("tB", turn_anchor="0:h1", event_type="llm_error", outcome="error", summary="B1")
    assert [e.summary for e in store.get_events("tA")] == ["A1"]
    assert [e.summary for e in store.get_events("tB")] == ["B1"]

    store.clear_thread("tA")
    assert store.get_events("tA") == ()
    assert [e.summary for e in store.get_events("tB")] == ["B1"]


def test_graph_records_llm_tools_failures_and_preserves_projection(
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
                    {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "ok_r"},
                    {"name": "read_file", "args": {"file_path": "missing.py"}, "id": "err_r"},
                ],
            ),
            AIMessage(content="FINAL_MODEL_COMPLETION_SHOULD_NOT_BE_IN_TRACE"),
        ]

        def side_effect(msgs):
            captured_prompts.append(list(msgs))
            return responses.pop(0)

        agent, _wd, _ = _setup_agent(tmp_path, monkeypatch, side_effect)
        cfg: RunnableConfig = {"configurable": {"thread_id": "trace-basic"}}
        prompt_text = "SUPER_SECRET_USER_PROMPT_TOKEN_Check"
        res = agent.claude_code.invoke({"messages": [HumanMessage(content=prompt_text)]}, cfg)

        # Prompt projection must never see trace_state content
        assert all("tool_executed" not in str(m.content) for m in captured_prompts[1])

        trace = agent.get_thread_trace(cfg, current_turn_only=True)
        types = [e["event_type"] for e in trace]
        assert types == ["llm_call", "tool_executed", "tool_executed", "llm_call"]

        llm_ev = trace[0]
        assert llm_ev["outcome"] == "ok"
        assert llm_ev["duration_ms"] >= 0.0
        assert llm_ev["metrics"]["projected_messages"] == 2
        assert llm_ev["metrics"]["valid_tool_calls"] == 2
        assert llm_ev["metrics"]["invalid_tool_calls"] == 0

        ok_ev, err_ev = trace[1], trace[2]
        assert ok_ev["tool_name"] == "read_file"
        assert ok_ev["tool_call_id"] == "ok_r"
        assert ok_ev["outcome"] == "ok"
        assert ok_ev["duration_ms"] >= 0.0
        assert ok_ev["action_digest"] == safe_action_digest_prefix("read_file", {"file_path": "hello.py"})

        assert err_ev["tool_name"] == "read_file"
        assert err_ev["tool_call_id"] == "err_r"
        assert err_ev["outcome"] == "error"
        assert err_ev["error_category"] == "not_found"
        assert err_ev["recoverability"] == "recoverable"

        # Ensure prompts, completions, and raw tool outputs ("Hello, World!") never enter trace_state
        serialized = json.dumps(res["trace_state"])
        assert prompt_text not in serialized
        assert "FINAL_MODEL_COMPLETION_SHOULD_NOT_BE_IN_TRACE" not in serialized
        assert "Hello, World!" not in serialized

        formatted = format_execution_trace([TraceEvent.from_dict(e) for e in trace])
        assert "tool_executed" in formatted and "cat=not_found" in formatted
    finally:
        os.chdir(orig_cwd)


def test_hitl_approval_request_and_decision_recorded_once_even_on_replay(
    tmp_path: Path,
    monkeypatch,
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
                        {"name": "write_file", "args": {"file_path": "approved.txt", "text": "ok"}, "id": "hw1"},
                        {"name": "write_file", "args": {"file_path": "denied.txt", "text": "no"}, "id": "hw2"},
                    ],
                ),
                AIMessage(content="Done."),
            ],
        )
        cfg: RunnableConfig = {"configurable": {"thread_id": "trace-hitl"}}
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="write files")]}, cfg)
        assert "__interrupt__" in paused

        # Before resume, prepare_review recorded approval_requested once per pending call; no decisions yet
        pre_trace = agent.get_thread_trace(cfg, current_turn_only=True)
        pre_reqs = [e for e in pre_trace if e["event_type"] == "approval_requested"]
        assert [e["tool_call_id"] for e in pre_reqs] == ["hw1", "hw2"]
        assert not [e for e in pre_trace if e["event_type"] == "approval_decision"]

        res = agent.claude_code.invoke(Command(resume=["yes", "no"]), cfg)
        assert (workdir / "approved.txt").read_text(encoding="utf-8") == "ok"
        assert not (workdir / "denied.txt").exists()

        # Replay/repeat resume must NOT duplicate approval requests or decisions
        agent.claude_code.invoke(Command(resume=["yes", "no"]), cfg)

        post_trace = agent.get_thread_trace(cfg, current_turn_only=True)
        reqs = [e for e in post_trace if e["event_type"] == "approval_requested"]
        decs = [e for e in post_trace if e["event_type"] == "approval_decision"]
        assert len(reqs) == 2
        assert [(e["tool_call_id"], e["decision"], e["outcome"]) for e in decs] == [
            ("hw1", "yes", "ok"),
            ("hw2", "no", "denied"),
        ]
        # tools() also recorded denied call in batch order alongside executed call
        tool_events = [e for e in post_trace if e["event_type"] in {"tool_executed", "tool_blocked"}]
        assert [(e["tool_call_id"], e["outcome"]) for e in tool_events] == [
            ("hw1", "ok"),
            ("hw2", "denied"),
        ]
        assert res["trace_state"]["next_seq"] > len(post_trace)
    finally:
        os.chdir(orig_cwd)


def test_tracing_covers_schema_invalid_retry_denial_conflict_dep_abort_and_repairs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # Turn 1:
                # 1. invalid_tool_calls -> repair_invalid_calls
                AIMessage(
                    content="",
                    tool_calls=[],
                    invalid_tool_calls=[
                        {"name": "read_file", "args": "{bad", "id": "inv_p", "error": "JSON err", "type": "invalid_tool_call"}
                    ],
                ),
                # 2. Schema-invalid call + same-file conflict (total=3)
                AIMessage.model_construct(
                    content="",
                    tool_calls=[
                        {"name": "read_file", "args": ["bad"], "id": "si_1"},
                        {"name": "write_file", "args": {"file_path": "c.txt", "text": "v1"}, "id": "cf_1"},
                        {"name": "write_file", "args": {"file_path": "c.txt", "text": "v2"}, "id": "cf_2"},
                    ],
                ),
                # 3. Repeat miss.py x2 + 3rd blocked in same batch (total=5)
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "read_file", "args": {"file_path": "miss.py"}, "id": "m_1"},
                        {"name": "read_file", "args": {"file_path": "miss.py"}, "id": "m_2"},
                        {"name": "read_file", "args": {"file_path": "miss.py"}, "id": "m_3_blocked"},
                    ],
                ),
                # 4. Stubborn repeat of m_3_blocked -> recovery_stopped at tool_call_error
                AIMessage(
                    content="",
                    tool_calls=[{"name": "read_file", "args": {"file_path": "miss.py"}, "id": "m_4_stop"}],
                ),
                # Turn 2 (resets failure budget):
                # 5. Failed edit -> dependency skip on same file
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "edit_file", "args": {"file_path": "a.py", "old_text": "MISSING", "new_text": "X"}, "id": "ed_fail"},
                        {"name": "read_file", "args": {"file_path": "a.py"}, "id": "ed_dep_skip"},
                    ],
                ),
                # 6. Terminal timeout -> uncertain abort of trailing read_file
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "terminal", "args": {"commands": "sleep 99", "timeout_seconds": 1}, "id": "t_to"},
                        {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "t_aborted"},
                    ],
                ),
                AIMessage(content="Completed Turn 2 cleanly."),
            ],
        )
        (workdir / "a.py").write_text("val = 1\n", encoding="utf-8")
        monkeypatch.setattr(
            agent.shell,
            "func",
            lambda *_a, **_kw: "Status: timeout\nExit code: N/A\nError: command timed out after 1s and was terminated.",
        )

        cfg: RunnableConfig = {"configurable": {"thread_id": "trace-all-branches"}}
        p1 = agent.claude_code.invoke({"messages": [HumanMessage(content="turn 1")]}, cfg)
        assert "__interrupt__" in p1  # cf_1, cf_2
        res1 = agent.claude_code.invoke(Command(resume=["yes", "yes"]), cfg)
        assert "retry_exhausted" in str(res1["messages"][-1].content)

        p2 = agent.claude_code.invoke({"messages": [HumanMessage(content="turn 2")]}, cfg)
        assert "__interrupt__" in p2  # ed_fail
        p3 = agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        assert "__interrupt__" in p3  # t_to
        res2 = agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        assert "Completed Turn 2 cleanly." in str(res2["messages"][-1].content)

        all_trace = agent.get_thread_trace(cfg, current_turn_only=False)
        types_set = {e["event_type"] for e in all_trace}
        assert {
            "llm_call",
            "invalid_calls_repaired",
            "tool_validated_invalid",
            "tool_conflict",
            "dependency_skipped",
            "tool_blocked",
            "batch_aborted",
            "approval_requested",
            "approval_decision",
            "tool_executed",
            "recovery_stopped",
        }.issubset(types_set)

        by_cid = {e.get("tool_call_id"): e for e in all_trace if e.get("tool_call_id")}
        assert by_cid["si_1"]["event_type"] == "tool_validated_invalid"
        assert by_cid["cf_1"]["event_type"] == "tool_conflict"
        assert by_cid["ed_dep_skip"]["event_type"] == "dependency_skipped"
        assert by_cid["m_3_blocked"]["event_type"] == "tool_blocked"
        assert by_cid["m_3_blocked"]["error_category"] == "retry_exhausted"
        assert by_cid["t_to"]["metrics"]["uncertain_mutation"] is True
        assert by_cid["t_aborted"]["event_type"] == "batch_aborted"
        assert any(e["event_type"] == "recovery_stopped" for e in all_trace)
    finally:
        os.chdir(orig_cwd)


def test_secrets_and_dotenv_never_enter_stored_events_and_runtime_errors_safe(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        g_secret = "AIzaSySecretKeyNeverLeak9999999"
        t_secret = "tvly-SecretTavilyNeverLeak888"
        raw_env_secret = "SUPER_SECRET_PASSWORD_12345"

        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # Attempt .env.local read + command with secret arg (denied -> stops at approval_denied)
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "read_file", "args": {"file_path": ".env.local"}, "id": "env_1"},
                        {"name": "terminal", "args": {"commands": f"echo {t_secret}"}, "id": "sec_t"},
                    ],
                ),
                # Next turn raises runtime TimeoutError containing raw secret text (exhausts 2 retries)
                TimeoutError(f"API failed with key={g_secret} and Bearer {raw_env_secret}"),
                TimeoutError(f"API failed with key={g_secret} and Bearer {raw_env_secret}"),
                TimeoutError(f"API failed with key={g_secret} and Bearer {raw_env_secret}"),
            ],
            google_secret=g_secret,
            tavily_secret=t_secret,
        )
        monkeypatch.setattr(agent, "_llm_sleep", lambda *_a: None)
        (workdir / ".env.local").write_text(f"SECRET={raw_env_secret}\n", encoding="utf-8")

        cfg = agent.build_run_config(thread_id="secret-trace")
        monkeypatch.setattr(agent, "ask_permission", lambda *_a, **_kw: ["no"])
        agent._run_agent_turn("check env", cfg, 0)

        # Turn 2 triggers uncaught TimeoutError inside llm()
        out, _shown = agent._run_agent_turn("trigger runtime error", cfg, 0)
        assert out is None

        all_events = agent.get_thread_trace(cfg, current_turn_only=False)
        serialized = json.dumps(all_events)
        assert g_secret not in serialized
        assert t_secret not in serialized
        assert raw_env_secret not in serialized
        assert ".env.local" not in serialized
        assert f"echo {t_secret}" not in serialized

        rt_events = agent.RUNTIME_TRACE_STORE.get_events("secret-trace")
        assert len(rt_events) == 1
        assert rt_events[0].event_type == "llm_error"
        assert rt_events[0].error_category == "timeout"
        assert "TimeoutError" in rt_events[0].summary
    finally:
        os.chdir(orig_cwd)


def test_new_turn_reset_thread_isolation_and_clear_behavior(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "hello.py"}, "id": "ta1"}]),
                AIMessage(content="A turn 1."),
                AIMessage(content="A turn 2."),
                AIMessage(content="B turn 1."),
            ],
        )
        (workdir / "MEMORY.md").write_text("# Memory\n- keep-me\n", encoding="utf-8")

        cfg_a = agent.build_run_config(thread_id="iso-a")
        cfg_b = agent.build_run_config(thread_id="iso-b")

        agent._run_agent_turn("a1", cfg_a, 0)
        a_turn1 = agent.get_thread_trace(cfg_a, current_turn_only=True)
        assert [e["event_type"] for e in a_turn1] == ["llm_call", "tool_executed", "llm_call"]

        # New user turn in Thread A starts fresh current_turn_only view
        agent._run_agent_turn("a2", cfg_a, 0)
        a_turn2 = agent.get_thread_trace(cfg_a, current_turn_only=True)
        assert [e["event_type"] for e in a_turn2] == ["llm_call"]
        assert len(agent.get_thread_trace(cfg_a, current_turn_only=False)) == 4

        # Thread B independent + add runtime diagnostic event to both A and B
        agent._run_agent_turn("b1", cfg_b, 0)
        agent.RUNTIME_TRACE_STORE.record("iso-a", turn_anchor="2:ha2", event_type="turn_runtime_error", outcome="error", summary="err a")
        agent.RUNTIME_TRACE_STORE.record("iso-b", turn_anchor="0:hb1", event_type="turn_runtime_error", outcome="error", summary="err b")

        # /clear on iso-a clears BOTH checkpointed trace_state and RUNTIME_TRACE_STORE for iso-a only
        agent.clear_conversation("iso-a")
        assert agent.get_thread_trace(cfg_a, current_turn_only=False) == []
        assert len(agent.get_thread_trace(cfg_b, current_turn_only=False)) == 2
        assert "keep-me" in (workdir / "MEMORY.md").read_text(encoding="utf-8")
    finally:
        os.chdir(orig_cwd)


def test_current_turn_only_includes_turn2_runtime_error_when_llm_fails_before_commit(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # Turn 1: succeeds normally
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "hello.py"}, "id": "t1_r"}]),
                AIMessage(content="Turn 1 done."),
                # Turn 2: raises before llm() can commit new trace_state (exhausts 2 retries)
                TimeoutError("Turn 2 timed out inside model invoke"),
                TimeoutError("Turn 2 timed out inside model invoke"),
                TimeoutError("Turn 2 timed out inside model invoke"),
            ],
        )
        monkeypatch.setattr(agent, "_llm_sleep", lambda *_a: None)
        cfg = agent.build_run_config(thread_id="turn2-fail-current")
        other_cfg = agent.build_run_config(thread_id="other-thread")

        res1, _shown = agent._run_agent_turn("turn 1", cfg, 0)
        assert res1 is not None
        assert [e["event_type"] for e in agent.get_thread_trace(cfg, current_turn_only=True)] == [
            "llm_call",
            "tool_executed",
            "llm_call",
        ]

        res2, _shown = agent._run_agent_turn("turn 2", cfg, 0)
        assert res2 is None

        current = agent.get_thread_trace(cfg, current_turn_only=True)
        assert len(current) == 1
        assert current[0]["event_type"] == "llm_error"
        assert current[0]["error_category"] == "timeout"
        assert current[0]["outcome"] == "error"

        # Full thread trace still retains Turn 1 + Turn 2 events, and unrelated threads stay isolated
        full = agent.get_thread_trace(cfg, current_turn_only=False)
        assert [e["event_type"] for e in full] == ["llm_call", "tool_executed", "llm_call", "llm_error"]
        assert agent.get_thread_trace(other_cfg, current_turn_only=True) == []
    finally:
        os.chdir(orig_cwd)


def test_configured_secret_embedded_in_invalid_tool_name_is_redacted(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        custom_aai = "CUSTOM_CONFIGURED_UNPREFIXED_SECRET_777"
        import langchain.chat_models as lcm

        import config as cfg_mod

        workdir = tmp_path / "my_project"
        fake_cfg = cfg_mod.AppConfig(
            base_dir=tmp_path,
            workdir=workdir,
            google_api_key="AIzaSyFakeGoogleKey999999999999999",
            tavily_api_key="",
            assemblyai_api_key=custom_aai,
        )
        monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: fake_cfg)

        fake_model = MagicMock()
        bound_model = MagicMock()
        bound_model.invoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "legit_1"},
                    {"name": f"bad_{custom_aai}_.env.local", "args": {}, "id": "evil_name_1"},
                ],
            ),
            AIMessage(content="Handled invalid secret tool name."),
        ]
        fake_model.bind_tools.return_value = bound_model
        monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)

        import skyre

        importlib.reload(skyre)
        skyre.CURRENT_LANGUAGE = "en"
        skyre.PERMISSION_STORE.clear()
        skyre.RUNTIME_TRACE_STORE.clear()

        cfg: RunnableConfig = {"configurable": {"thread_id": "tool-name-redact"}}
        res = skyre.claude_code.invoke({"messages": [HumanMessage(content="test secret tool name")]}, cfg)
        serialized = json.dumps(res["trace_state"])
        assert custom_aai not in serialized
        assert ".env.local" not in serialized

        trace = skyre.get_thread_trace(cfg, current_turn_only=True)
        by_cid = {e.get("tool_call_id"): e for e in trace if e.get("tool_call_id")}
        assert by_cid["legit_1"]["tool_name"] == "read_file"
        assert "[REDACTED]" in str(by_cid["evil_name_1"]["tool_name"])
        assert "[protected-env]" in str(by_cid["evil_name_1"]["tool_name"])
    finally:
        os.chdir(orig_cwd)


def test_format_execution_trace_bounds_order_and_omission_notice() -> None:
    events = [
        make_trace_event(
            seq=i,
            idempotency_key=f"ev-{i}",
            thread_id="raw-secret-thread-id-999",
            turn_anchor="0:raw-turn-anchor-xyz",
            event_type="tool_executed",
            outcome="ok",
            tool_name="read_file",
            duration_ms=1.5,
            summary=f"marker_event_{i:03d} " + ("x" * 120),
        )
        for i in range(1, 61)
    ]

    # Event-count cap (50) with wide char budget retains the latest 50 chronologically
    formatted_by_count = format_execution_trace(events, max_chars=50_000)
    assert MAX_TRACE_DISPLAY_EVENTS == 50
    assert MAX_TRACE_OUTPUT_CHARS == 4000
    assert "... (10 earlier events omitted; showing latest 50)" in formatted_by_count
    assert "marker_event_001" not in formatted_by_count
    assert "marker_event_010" not in formatted_by_count
    assert "marker_event_011" in formatted_by_count
    assert "marker_event_060" in formatted_by_count
    assert formatted_by_count.index("marker_event_011") < formatted_by_count.index("marker_event_060")
    assert "raw-secret-thread-id-999" not in formatted_by_count
    assert "raw-turn-anchor-xyz" not in formatted_by_count

    # Default max_chars (4000) trims oldest further while staying within budget
    formatted_default = format_execution_trace(events)
    assert len(formatted_default) <= MAX_TRACE_OUTPUT_CHARS
    assert "earlier events omitted; showing latest" in formatted_default
    assert "marker_event_060" in formatted_default
    assert "marker_event_001" not in formatted_default
    assert "raw-secret-thread-id-999" not in formatted_default
    assert "raw-turn-anchor-xyz" not in formatted_default

    # Single oversized line still stays bounded within small max_chars
    single_bounded = format_execution_trace([events[0]], max_chars=80)
    assert len(single_bounded) <= 80
    assert single_bounded.endswith("...")


def test_get_thread_trace_missing_blank_thread_skips_checkpoint_and_dedups(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [AIMessage(content="Unused")],
        )
        spy_get_state = MagicMock(side_effect=AssertionError("should not inspect get_state"))
        spy_get_tuple = MagicMock(side_effect=AssertionError("should not inspect get_tuple"))
        monkeypatch.setattr(agent.claude_code, "get_state", spy_get_state)
        monkeypatch.setattr(agent.checkpointer, "get_tuple", spy_get_tuple)

        assert agent.get_thread_trace({"configurable": {}}) == []
        assert agent.get_thread_trace({"configurable": {"thread_id": "   "}}) == []
        assert agent.get_thread_trace({}, current_turn_only=True) == []
        assert spy_get_state.call_count == 0
        assert spy_get_tuple.call_count == 0
    finally:
        os.chdir(orig_cwd)


def test_trace_checkpoint_revalidation_redacts_secrets_dotenv_and_dedups(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        custom_aai = "AAI_TRACE_UNPREFIXED_SECRET_888"
        google_sec = "AIzaSyTraceCliSecretKey888888888"
        tavily_sec = "tvly-TraceCliTavilySecret88888"
        import langchain.chat_models as lcm

        import config as cfg_mod

        workdir = tmp_path / "my_project"
        fake_cfg = cfg_mod.AppConfig(
            base_dir=tmp_path,
            workdir=workdir,
            google_api_key=google_sec,
            tavily_api_key=tavily_sec,
            assemblyai_api_key=custom_aai,
        )
        monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: fake_cfg)
        fake_model = MagicMock()
        bound_model = MagicMock()
        bound_model.invoke.side_effect = [AIMessage(content="ok")]
        fake_model.bind_tools.return_value = bound_model
        monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)

        import skyre

        importlib.reload(skyre)
        skyre.CURRENT_LANGUAGE = "en"
        skyre.PERMISSION_STORE.clear()
        skyre.RUNTIME_TRACE_STORE.clear()

        cfg = skyre.build_run_config(thread_id="tamper-thread-42")
        skyre.claude_code.invoke({"messages": [HumanMessage(content="turn 1")]}, cfg)

        snapshot = skyre.claude_code.get_state(cfg)
        anchor = snapshot.values["trace_state"]["turn_anchor"]
        tampered_state = dict(snapshot.values["trace_state"])
        existing_events = list(tampered_state["events"])
        duplicate_key = existing_events[0]["idempotency_key"]
        tampered_events = [
            *existing_events,
            {
                "seq": 99,
                "idempotency_key": "tamper-secret-1",
                "thread_id": "tamper-thread-42",
                "turn_anchor": anchor,
                "event_type": "tool_executed",
                "outcome": "error",
                "tool_name": f"[red]bad_{custom_aai}[/red]",
                "summary": f"leaked {google_sec} {tavily_sec} {custom_aai} Bearer sk-1234567890abcdef .env.local [bold]markup[/bold]",
            },
            # Invalid event mapping that must be dropped safely
            {"seq": "invalid", "idempotency_key": "", "event_type": "bogus"},
        ]
        tampered_state["events"] = tampered_events
        tampered_state["current_turn_events"] = tampered_events
        skyre.claude_code.update_state(cfg, {"trace_state": tampered_state})

        # Add a duplicate runtime event with matching (turn_anchor, idempotency_key)
        # plus a distinct runtime event.
        skyre.RUNTIME_TRACE_STORE.record(
            "tamper-thread-42",
            turn_anchor=anchor,
            event_type="llm_call",
            outcome="ok",
            idempotency_key=duplicate_key,
            summary="duplicate runtime entry should be deduped",
        )
        skyre.RUNTIME_TRACE_STORE.record(
            "tamper-thread-42",
            turn_anchor=anchor,
            event_type="turn_runtime_error",
            outcome="error",
            idempotency_key="rt-unique-1",
            summary="runtime error unique marker",
        )

        trace = skyre.get_thread_trace(cfg, current_turn_only=True)
        keys = [e["idempotency_key"] for e in trace]
        assert keys.count(duplicate_key) == 1
        assert "tamper-secret-1" in keys
        assert "rt-unique-1" in keys

        joined = json.dumps(trace)
        for secret in (custom_aai, google_sec, tavily_sec, "sk-1234567890abcdef", ".env.local"):
            assert secret not in joined
        assert "duplicate runtime entry should be deduped" not in joined

        # Verify show_trace preserves Rich-escaped bracket text without executing markup
        with skyre.console.capture() as capture:
            skyre.show_trace(cfg, current_turn_only=True)
        rendered = capture.get()
        assert "Execution Trace (Current Turn)" in rendered
        assert "[red]bad_" in rendered
        assert "[bold]markup[/bold]" in rendered
        for forbidden in (
            custom_aai,
            google_sec,
            tavily_sec,
            "sk-1234567890abcdef",
            ".env.local",
            "tamper-thread-42",
            anchor,
        ):
            assert forbidden not in rendered
    finally:
        os.chdir(orig_cwd)


def test_trace_cli_commands_scopes_hitl_precommit_error_and_clear_isolation(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _workdir, bound_model = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # Thread A Turn 1: write_file (HITL approved) -> final response
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "note.txt", "text": "RAW_TOOL_ARG_PAYLOAD_SECRET"},
                            "id": "wa_trace_1",
                        }
                    ],
                ),
                AIMessage(content="Turn 1 done."),
                # Thread A Turn 2: failing read_file -> final response
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_file",
                            "args": {"file_path": "missing_trace_target.py"},
                            "id": "ra_trace_2",
                        }
                    ],
                ),
                AIMessage(content="Turn 2 done."),
                # Thread A Turn 3: pre-commit LLM runtime failure
                RuntimeError("boom bearer=sk-999999999999999"),
                # Thread B Turn 1: isolated thread
                AIMessage(content="Thread B reply."),
            ],
        )

        cfg_a = agent.build_run_config(thread_id="trace-cli-thread-a")
        cfg_b = agent.build_run_config(thread_id="trace-cli-thread-b")

        # Turn 1 with HITL interrupt and resume ("yes")
        state_t1 = agent.claude_code.invoke({"messages": [HumanMessage(content="write note")]}, cfg_a)
        assert "__interrupt__" in state_t1
        agent.claude_code.invoke(Command(resume=["yes"]), cfg_a)
        assert "approval_decision" in [e["event_type"] for e in agent.get_thread_trace(cfg_a, current_turn_only=True)]

        # Turn 2 with failing read_file
        agent._run_agent_turn("read missing file", cfg_a, 0)
        turn2_events = agent.get_thread_trace(cfg_a, current_turn_only=True)
        turn2_types = [e["event_type"] for e in turn2_events]
        assert "tool_executed" in turn2_types
        assert "approval_decision" not in turn2_types

        # Retained thread history has BOTH Turn 1 (approval_decision) and Turn 2
        all_events_before_t3 = agent.get_thread_trace(cfg_a, current_turn_only=False)
        assert any(e["event_type"] == "approval_decision" for e in all_events_before_t3)
        assert any(e.get("tool_call_id") == "ra_trace_2" for e in all_events_before_t3)

        # Turn 3 pre-commit LLM error must appear in current_turn_only trace
        agent._run_agent_turn("trigger runtime crash", cfg_a, 0)
        turn3_events = agent.get_thread_trace(cfg_a, current_turn_only=True)
        assert any(e["event_type"] == "turn_runtime_error" for e in turn3_events)
        assert all(e.get("tool_call_id") != "wa_trace_1" for e in turn3_events)

        # Separate Thread B turn
        agent._run_agent_turn("thread b message", cfg_b, 0)
        assert bound_model.invoke.call_count == 6

        # Test CLI commands without invoking LLM or mutating state
        empty_thread = "trace-cli-empty-thread"
        inputs_empty = iter(["/trace", "/trace all", "/exit"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs_empty))
        capsys.readouterr()
        agent.chat(thread_id=empty_thread)
        empty_out = capsys.readouterr().out
        assert "No execution trace events recorded for the current turn." in empty_out
        assert "No execution trace events recorded for this thread." in empty_out
        assert bound_model.invoke.call_count == 6

        # Main Thread A CLI session: /help, /trace, /trace all, invalid /trace arg, /status, /diagnostics, /clear, /trace, /exit
        inputs_a = iter(
            [
                "/help",
                "/trace",
                "/trace all",
                "/trace clear",
                "/status",
                "/diagnostics",
                "/clear",
                "/trace",
                "/exit",
            ]
        )
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs_a))
        capsys.readouterr()
        agent.chat(thread_id="trace-cli-thread-a", recursion_limit=29)
        cli_out = capsys.readouterr().out

        # Zero LLM calls and zero unexpected state mutations from slash commands
        assert bound_model.invoke.call_count == 6
        assert "/trace [all]" in cli_out
        assert "Execution Trace (Current Turn)" in cli_out
        assert "Execution Trace (Thread History)" in cli_out
        assert "turn_runtime_error" in cli_out
        assert "approval_decision" in cli_out
        assert "Usage: /trace or /trace all" in cli_out
        assert "Model:" in cli_out and "Recursion limit: 29" in cli_out
        assert "Process:" in cli_out and "Thread:" in cli_out
        assert "No execution trace events recorded for the current turn." in cli_out

        # Never leak raw tool arg payloads or Bearer secrets in trace/diagnostics output
        assert "RAW_TOOL_ARG_PAYLOAD_SECRET" not in cli_out
        assert "sk-999999999999999" not in cli_out
        # `/trace clear` must NOT clear Thread B; `/clear` only clears Thread A
        assert agent.get_thread_trace(cfg_a, current_turn_only=False) == []
        assert len(agent.get_thread_trace(cfg_b, current_turn_only=False)) >= 1
    finally:
        os.chdir(orig_cwd)
