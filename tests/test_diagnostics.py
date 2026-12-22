from __future__ import annotations

import dataclasses
import importlib
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent.diagnostics import (
    MAX_DIAGNOSTIC_ERROR_CATEGORIES,
    MAX_DIAGNOSTIC_OUTPUT_CHARS,
    MAX_DIAGNOSTIC_RECENT_EVENTS,
    AgentDiagnosticsReport,
    build_process_diagnostics,
    collect_agent_diagnostics,
    format_agent_diagnostics,
    format_process_status,
)
from agent.planning import create_task_plan, update_task_plan_step
from agent.tracing import make_trace_event


def _setup_agent(
    tmp_path: Path,
    monkeypatch,
    side_effect: Any,
    *,
    google_secret: str = "AIzaSyFakeDiagGoogleSecret1234567",
    tavily_secret: str = "tvly-FakeDiagTavilySecret12345",
    aai_secret: str = "CUSTOM_AAI_DIAG_SECRET_999",
):
    import langchain.chat_models as lcm

    import config as cfg_mod

    workdir = tmp_path / "my_project"
    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=workdir,
        google_api_key=google_secret,
        tavily_api_key=tavily_secret,
        assemblyai_api_key=aai_secret,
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


def test_process_diagnostics_and_empty_or_missing_thread(tmp_path: Path, monkeypatch) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, bound_model = _setup_agent(
            tmp_path,
            monkeypatch,
            [AIMessage(content="Should not be called")],
        )
        proc = build_process_diagnostics(
            model_name="gemini-test-model",
            workdir=workdir,
            current_language="en",
            tts_enabled=True,
            recursion_limit=25,
            web_search_enabled=True,
            voice_configured=True,
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            proc.tts_enabled = False  # type: ignore[misc]

        assert proc.model_name == "gemini-test-model"
        assert proc.workspace_display_name == "my_project"
        # Absolute path must not leak in ProcessDiagnostics workspace_display_name
        assert str(workdir) not in proc.workspace_display_name

        # Empty thread, missing thread_id, and blank thread_id all return safe zeroed reports
        for bad_cfg in (
            agent.build_run_config(thread_id="fresh-empty-thread"),
            {"configurable": {}},
            {"configurable": {"thread_id": "   "}},
        ):
            rep = agent.get_thread_diagnostics(bad_cfg)
            assert isinstance(rep, AgentDiagnosticsReport)
            assert rep.thread.has_checkpoint is False
            assert rep.thread.message_count == 0
            assert rep.thread.always_approval_count == 0
            assert rep.thread.has_task_plan is False
            assert rep.turn.has_turn_anchor is False
            assert rep.turn.total_failures == 0
            assert rep.turn.recent_events == ()

            text = format_agent_diagnostics(rep)
            assert "Process:" in text and "Thread:" in text and "Current Turn:" in text
            assert "No execution trace events recorded." in text
            assert "fresh-empty-thread" not in text
            assert str(workdir) not in text

        assert bound_model.invoke.call_count == 0
    finally:
        os.chdir(orig_cwd)


def test_plan_progress_and_corrupted_state_resilience(tmp_path: Path) -> None:
    proc = build_process_diagnostics(model_name="m", workdir=tmp_path / "proj")

    plan = create_task_plan("Fix bugs", ["Step 1", "Step 2", "Step 3", "Step 4"])
    plan = update_task_plan_step(plan, "step-1", "completed")
    plan = update_task_plan_step(plan, "step-2", "in_progress")
    plan = update_task_plan_step(plan, "step-3", "blocked", note="waiting")

    good = collect_agent_diagnostics(
        process=proc,
        has_checkpoint=True,
        messages=[HumanMessage(content="go", id="h1")],
        raw_task_plan=plan.to_dict(),
    )
    assert good.thread.has_task_plan is True
    assert good.thread.plan_total_steps == 4
    assert good.thread.plan_completed_steps == 1
    assert good.thread.plan_in_progress_steps == 1
    assert good.thread.plan_pending_steps == 1
    assert good.thread.plan_blocked_steps == 1

    # Missing/corrupted plan, failure_state, trace_state, invalid events, and negative durations/counters
    corrupt = collect_agent_diagnostics(
        process=proc,
        has_checkpoint=True,
        messages="corrupt-messages",  # type: ignore[arg-type]
        raw_task_plan={"goal": "", "steps": "not-a-list"},
        raw_failure_state={"turn_anchor": 999, "total_turn_failures": -5, "identical_failures": "bad"},
        raw_trace_state={
            "turn_anchor": "no-human",
            "next_seq": -10,
            "events": [
                "not-a-mapping",
                {"seq": 0, "event_type": "llm_call", "outcome": "ok"},
                {"seq": 1, "event_type": "bogus_type", "outcome": "ok"},
                {"seq": 2, "event_type": "tool_executed", "outcome": "ok", "duration_ms": -25.0},
                {
                    "seq": 3,
                    "event_type": "llm_call",
                    "outcome": "ok",
                    "turn_anchor": "no-human",
                    "duration_ms": 14.5,
                    "summary": "Safe valid event.",
                    "metrics": {"projected_messages": -3, "projected_chars": True},
                },
            ],
        },
        runtime_events=[
            {"seq": 1, "event_type": "llm_error", "outcome": "error", "duration_ms": -1},
            make_trace_event(
                seq=2,
                idempotency_key="rt-ok",
                thread_id="secret-tid",
                turn_anchor="no-human",
                event_type="llm_error",
                outcome="error",
                duration_ms=9.2,
                error_category="timeout",
                summary="TimeoutError during invoke.",
            ),
        ],
        always_approval_count=-9,
    )
    assert corrupt.thread.has_task_plan is False
    assert corrupt.thread.always_approval_count == 0
    assert corrupt.turn.total_failures == 0
    assert corrupt.turn.llm_call_count == 1
    assert corrupt.turn.llm_duration_ms == 14.5
    assert corrupt.turn.last_projected_messages is None
    assert corrupt.turn.last_projected_chars is None
    assert corrupt.turn.turn_event_count == 2
    assert "TimeoutError during invoke." in corrupt.turn.last_error_summary


def test_event_ordering_12_event_cap_and_4000_char_limit(tmp_path: Path) -> None:
    proc = build_process_diagnostics(model_name="m", workdir=tmp_path / "proj")
    events: list[dict[str, Any]] = []
    # Create 20 events across many error categories and long summaries
    cats = [
        "not_found",
        "edit_mismatch",
        "command_failed",
        "timeout",
        "syntax_error",
        "search_empty",
        "stale_file",
        "path_security",
        "permission_denied",
        "batch_conflict",
        "dependency_failed",
        "retry_exhausted",
        "network_or_api",
        "rate_limit",
        "memory_policy",
        "internal_error",
        "invalid_arguments",
    ]
    for i in range(1, 21):
        events.append(
            {
                "seq": i,
                "idempotency_key": f"k-{i}",
                "turn_anchor": "0:h1",
                "event_type": "tool_executed",
                "outcome": "error",
                "tool_name": "read_file",
                "error_category": cats[(i - 1) % len(cats)],
                "duration_ms": float(i),
                "summary": f"Step {i:02d} failed cleanly " + ("Z" * 200),
            }
        )

    rep = collect_agent_diagnostics(
        process=proc,
        has_checkpoint=True,
        messages=[HumanMessage(content="run", id="h1")],
        raw_trace_state={"turn_anchor": "0:h1", "next_seq": 21, "events": events},
    )
    assert rep.turn.turn_event_count == 20
    assert len(rep.turn.recent_events) == MAX_DIAGNOSTIC_RECENT_EVENTS
    # Ordered oldest-to-newest within the last 12 events (9..20)
    assert [e.seq for e in rep.turn.recent_events] == list(range(9, 21))
    assert len(rep.turn.error_categories) <= MAX_DIAGNOSTIC_ERROR_CATEGORIES

    formatted = format_agent_diagnostics(rep)
    assert len(formatted) <= MAX_DIAGNOSTIC_OUTPUT_CHARS
    assert "Step 20 failed" in formatted


def test_turn2_precommit_llm_failure_and_thread_vs_turn_counts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                # Turn 1: 1 failure + recovery + 2 llm calls + 2 tool calls
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "miss.py"}, "id": "m1"}]),
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "hello.py"}, "id": "ok1"}]),
                AIMessage(content="Recovered in Turn 1."),
                # Turn 2: fails inside llm() before trace_state or failure_state commits (exhausts 2 retries)
                TimeoutError("secret raw timeout exception message"),
                TimeoutError("secret raw timeout exception message"),
                TimeoutError("secret raw timeout exception message"),
            ],
        )
        monkeypatch.setattr(agent, "_llm_sleep", lambda *_a: None)
        cfg = agent.build_run_config(thread_id="diag-turn2-fail")
        res1, _ = agent._run_agent_turn("first prompt", cfg, 0)
        assert res1 is not None

        rep1 = agent.get_thread_diagnostics(cfg)
        assert rep1.thread.has_checkpoint is True
        assert rep1.thread.retained_trace_events == 5  # llm, tool(err), llm, tool(ok), llm
        assert rep1.turn.total_failures == 1
        assert rep1.turn.llm_call_count == 3
        assert rep1.turn.tool_call_count == 2
        assert rep1.turn.tool_failure_count == 1

        res2, _ = agent._run_agent_turn("second prompt", cfg, 0)
        assert res2 is None

        rep2 = agent.get_thread_diagnostics(cfg)
        # Thread counts keep Turn 1 retained events + Turn 2 runtime error
        assert rep2.thread.retained_trace_events == 5
        assert rep2.thread.runtime_error_events == 1
        # Current-turn diagnostics reflect Turn 2 ONLY (0 tool failures, 1 llm_error)
        assert rep2.turn.has_turn_anchor is True
        assert rep2.turn.total_failures == 0
        assert rep2.turn.turn_event_count == 1
        assert rep2.turn.llm_call_count == 0
        assert rep2.turn.tool_call_count == 0
        assert rep2.turn.error_categories == (("timeout", 1),)
        assert "TimeoutError" in rep2.turn.last_error_summary
        assert "secret raw timeout exception message" not in rep2.turn.last_error_summary
    finally:
        os.chdir(orig_cwd)


def test_secret_dotenv_and_sensitive_content_non_disclosure(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    orig_cwd = Path.cwd()
    try:
        g_secret = "AIzaSyDiagSecretNeverExpose99999"
        t_secret = "tvly-DiagTavilyNeverExpose88888"
        a_secret = "UNPREFIXED_DIAG_SECRET_55555"
        prompt_secret = "USER_PROMPT_SECRET_CONTENT_XYZ"
        completion_secret = "MODEL_COMPLETION_SECRET_XYZ"
        file_secret = "SECRET_IN_DIFF_AND_FILE_12345"
        stdout_secret = "STDOUT_LEAK_MARKER_777"

        cmd = f'import sys; print("{stdout_secret}")'
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": f"bad_{a_secret}_.env.local", "args": {"secret_arg": g_secret}, "id": "bad_t"},
                        {"name": "read_file", "args": {"file_path": ".env.local"}, "id": "env_r"},
                        {"name": "write_file", "args": {"file_path": "diff_secret.txt", "text": file_secret}, "id": "wf_s"},
                        {"name": "terminal", "args": {"commands": f'python -c "{cmd}"'}, "id": "tm_s"},
                    ],
                ),
                AIMessage(content=completion_secret),
                ConnectionError(f"raw network leak {g_secret} and {a_secret}"),
            ],
            google_secret=g_secret,
            tavily_secret=t_secret,
            aai_secret=a_secret,
        )
        (workdir / ".env.local").write_text(f"API_KEY={file_secret}\n", encoding="utf-8")

        raw_tid = "diag-secret-thread-unique-id"
        cfg = agent.build_run_config(thread_id=raw_tid)
        monkeypatch.setattr(agent, "ask_permission", lambda *_a, **_kw: ["yes", "yes"])
        agent._run_agent_turn(prompt_secret, cfg, 0)
        agent._run_agent_turn("trigger connection err", cfg, 0)

        # Also test diagnostics directly via /diagnostics command
        capsys.readouterr()
        agent.show_diagnostics(cfg, tts_enabled=False, recursion_limit=30)
        diag_out = capsys.readouterr().out

        # Also verify tampered summaries/tool_names passed to collect_agent_diagnostics are sanitized
        tampered = collect_agent_diagnostics(
            process=build_process_diagnostics(model_name="m", workdir=workdir, redact_fn=agent._redact_secret_text),
            has_checkpoint=True,
            messages=[HumanMessage(content="x", id="raw_anchor_id_secret")],
            raw_trace_state={
                "turn_anchor": "0:raw_anchor_id_secret",
                "events": [
                    {
                        "seq": 1,
                        "turn_anchor": "0:raw_anchor_id_secret",
                        "event_type": "tool_executed",
                        "outcome": "error",
                        "tool_name": f"t_{a_secret}_.env.prod",
                        "summary": f"Failed reading .env.local with {g_secret} and {a_secret}",
                    }
                ],
            },
            redact_fn=agent._redact_secret_text,
        )
        tampered_out = format_agent_diagnostics(tampered)

        for rendered in (diag_out, tampered_out):
            for forbidden in (
                g_secret,
                t_secret,
                a_secret,
                prompt_secret,
                completion_secret,
                file_secret,
                stdout_secret,
                ".env.local",
                ".env.prod",
                "raw network leak",
                raw_tid,
                "raw_anchor_id_secret",
                str(workdir),
            ):
                assert forbidden not in rendered
    finally:
        os.chdir(orig_cwd)


def test_thread_isolation_clear_and_cli_diagnostics_status_integration(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, bound_model = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "create_plan", "args": {"goal": "Plan", "steps": ["S1"]}, "id": "cp_a"},
                        {"name": "write_file", "args": {"file_path": "a.txt", "text": "1"}, "id": "wa_1"},
                    ],
                ),
                AIMessage(content="Thread A finished."),
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "missing_b.py"}, "id": "rb_1"}]),
                AIMessage(content="Thread B finished."),
            ],
        )
        (workdir / "MEMORY.md").write_text("# Memory\n- keep-me\n", encoding="utf-8")

        cfg_a = agent.build_run_config(thread_id="diag-thread-a")
        cfg_b = agent.build_run_config(thread_id="diag-thread-b")

        monkeypatch.setattr(agent, "ask_permission", lambda *_a, **_kw: ["always"])
        agent._run_agent_turn("run a", cfg_a, 0)
        agent._run_agent_turn("run b", cfg_b, 0)
        assert bound_model.invoke.call_count == 4

        rep_a = agent.get_thread_diagnostics(cfg_a)
        rep_b = agent.get_thread_diagnostics(cfg_b)
        assert rep_a.thread.always_approval_count == 1
        assert rep_a.thread.has_task_plan is True
        assert rep_b.thread.always_approval_count == 0
        assert rep_b.turn.total_failures == 1

        # CLI loop: /help, /status, /diagnostics, /clear, /diagnostics, /exit
        inputs = iter(["/help", "/status", "/diagnostics", "/clear", "/diagnostics", "/exit"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))
        capsys.readouterr()
        agent.chat(thread_id="diag-thread-a", recursion_limit=33)
        cli_out = capsys.readouterr().out

        # Local slash commands must NEVER call the LLM
        assert bound_model.invoke.call_count == 4

        # /help lists /diagnostics
        assert "/diagnostics" in cli_out
        # /status retains existing fields identically
        assert "Model:" in cli_out and "Workspace:" in cli_out and "Thread ID:" in cli_out
        assert "diag-thread-a" in cli_out  # from /status panel
        assert "Recursion limit: 33" in cli_out
        assert "Web search: enabled" in cli_out
        assert "Voice STT: configured" in cli_out
        assert "Terminal mode: local subprocess (not a security sandbox)" in cli_out
        # /diagnostics sections present
        assert "Process:" in cli_out and "Thread:" in cli_out and "Current Turn:" in cli_out and "Recent Events:" in cli_out

        # After /clear on diag-thread-a: diagnostics reset to empty while diag-thread-b and MEMORY.md remain untouched
        rep_a_after = agent.get_thread_diagnostics(cfg_a)
        assert rep_a_after.thread.has_checkpoint is False
        assert rep_a_after.thread.always_approval_count == 0
        assert rep_a_after.thread.has_task_plan is False
        assert rep_a_after.thread.retained_trace_events == 0
        assert rep_a_after.thread.runtime_error_events == 0

        rep_b_after = agent.get_thread_diagnostics(cfg_b)
        assert rep_b_after.thread.has_checkpoint is True
        assert rep_b_after.turn.total_failures == 1
        assert "keep-me" in (workdir / "MEMORY.md").read_text(encoding="utf-8")

        # Also verify format_process_status compatibility directly
        proc = build_process_diagnostics(model_name="m", workdir=workdir, recursion_limit=25)
        status_body = format_process_status(proc, workspace_path=workdir, thread_id="tid-1")
        assert "tid-1" in status_body and str(workdir) in status_body
    finally:
        os.chdir(orig_cwd)


def test_process_diagnostics_provider_compatibility_and_sanitization() -> None:
    from agent.diagnostics import (
        ProcessDiagnostics,
        build_process_diagnostics,
        format_process_status,
    )

    # Positional construction without provider preserves default "gemini"
    legacy_proc = ProcessDiagnostics(
        "m",
        "ws",
        "en",
        "English",
        "English",
        False,
        25,
        False,
        False,
    )
    assert legacy_proc.provider == "gemini"

    # build_process_diagnostics sanitizes and propagates provider
    proc = build_process_diagnostics(
        model_name="gpt-4o",
        workdir="repo",
        provider="openai\nsk-secret",
        redact_fn=lambda s: s.replace("sk-secret", "[REDACTED]"),
    )
    assert "sk-secret" not in proc.provider
    assert proc.provider.startswith("openai")

    status_text = format_process_status(proc, workspace_path="repo", thread_id="t-1")
    assert "Provider:" in status_text
    assert "openai" in status_text


def test_phase14_3_derive_operation_progress_transitions_and_bounds() -> None:
    from langchain_core.messages import HumanMessage

    from agent.diagnostics import (
        MAX_PROGRESS_STAGES,
        derive_operation_progress,
        format_operation_progress,
    )
    from agent.recovery import compute_turn_anchor
    from agent.tracing import TurnTraceState

    proc = build_process_diagnostics(model_name="gemini-3.5-flash-lite", workdir="repo")

    # 1. Idle thread (no checkpoint, no events)
    idle_rep = collect_agent_diagnostics(process=proc, has_checkpoint=False)
    p_idle = derive_operation_progress(idle_rep)
    assert p_idle.stage == "idle"
    assert p_idle.status == "idle"
    assert p_idle.recent_stages == ()

    # 2. Awaiting approval
    p_wait = derive_operation_progress(idle_rep, pending_approval_count=2, next_nodes=("human_review",))
    assert p_wait.stage == "awaiting_approval"
    assert p_wait.status == "waiting"
    assert p_wait.pending_approval_count == 2

    # 3. Interrupted mid-tool execution
    p_intr = derive_operation_progress(idle_rep, next_nodes=("tools",))
    assert p_intr.stage == "interrupted"
    assert p_intr.status == "interrupted"

    # 4. Active verification & bounded recent_stages
    turn_msgs = [HumanMessage(content="run tests")]
    anchor = compute_turn_anchor(turn_msgs)
    ts = TurnTraceState(turn_anchor=anchor)
    for idx in range(12):
        ts = ts.append_event(
            idempotency_key=f"k-llm-{idx}",
            thread_id="t1",
            event_type="llm_call",
            outcome="ok",
            summary="llm",
        )
        ts = ts.append_event(
            idempotency_key=f"k-tool-{idx}",
            thread_id="t1",
            event_type="tool_executed",
            outcome="ok",
            tool_name="run_pytest" if idx == 11 else "read_file",
            summary="tool",
        )
    ver_rep = collect_agent_diagnostics(
        process=proc,
        has_checkpoint=True,
        messages=turn_msgs,
        raw_trace_state=ts.to_dict(),
    )
    p_ver = derive_operation_progress(ver_rep)
    assert p_ver.stage == "verification"
    assert p_ver.status == "active"
    assert p_ver.verification_checks_run >= 1
    assert len(p_ver.recent_stages) <= MAX_PROGRESS_STAGES

    # 5. Failed with secret redaction & formatted diagnostics inclusion
    ts_err = TurnTraceState(turn_anchor=anchor).append_event(
        idempotency_key="k-err",
        thread_id="t1",
        event_type="turn_runtime_error",
        outcome="error",
        error_category="command_failed",
        summary="Auth failed AIzaSecret12345",
    )
    err_rep = collect_agent_diagnostics(
        process=proc,
        has_checkpoint=True,
        messages=turn_msgs,
        raw_trace_state=ts_err.to_dict(),
        redact_fn=lambda s: s.replace("AIzaSecret12345", "[REDACTED]"),
    )
    p_err = derive_operation_progress(
        err_rep,
        redact_fn=lambda s: s.replace("AIzaSecret12345", "[REDACTED]"),
    )
    assert p_err.stage == "failed"
    assert p_err.status == "failed"
    assert "AIzaSecret12345" not in p_err.error_summary
    assert "[REDACTED]" in p_err.error_summary
    assert "stage=failed, status=failed" in format_operation_progress(p_err)
    assert "Progress: stage=failed, status=failed" in format_agent_diagnostics(err_rep)
