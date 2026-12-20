from __future__ import annotations

import importlib
import os
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.changes import FileChangeRecord, TurnChangeState, record_untracked_execution
from agent.reports import (
    MAX_REPORT_OUTPUT_CHARS,
    build_execution_report,
    format_execution_report,
)
from agent.tracing import make_trace_event


def _setup_agent(tmp_path: Path, monkeypatch, side_effect, *, google_secret: str = "AIzaFakeReportTestKey1234567890"):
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


def test_execution_report_empty_and_populated_unit() -> None:
    empty_cs = TurnChangeState(turn_anchor="no-human")
    empty_rep = build_execution_report(
        thread_id="t0",
        change_state=empty_cs,
        trace_events=[],
        messages=[],
    )
    assert empty_rep.has_activity is False
    assert format_execution_report(empty_rep) == "No reportable execution activity recorded for the current turn."

    cs = TurnChangeState(
        turn_anchor="0:h1",
        changes=(
            FileChangeRecord(
                rel_path="app.py",
                operation="modified",
                before_status="existing",
                after_status="existing",
                before_sha256="a",
                after_sha256="b",
                before_size=10,
                after_size=20,
                tool_names=("edit_file",),
                edit_count=1,
            ),
            FileChangeRecord(
                rel_path="new.py",
                operation="created",
                before_status="missing",
                after_status="existing",
                after_sha256="c",
                after_size=15,
                tool_names=("write_file",),
                edit_count=1,
            ),
            FileChangeRecord(
                rel_path="old.py",
                operation="rolled_back",
                before_status="existing",
                after_status="existing",
                before_sha256="d",
                after_sha256="d",
                before_size=12,
                after_size=12,
                tool_names=("edit_file",),
                edit_count=1,
            ),
        ),
    )
    cs = record_untracked_execution(cs, "terminal")
    events = [
        make_trace_event(
            seq=1, idempotency_key="k1", thread_id="t1", turn_anchor="0:h1",
            event_type="tool_executed", outcome="ok", tool_name="edit_file", tool_call_id="c1",
            summary="Executed 'edit_file' successfully.",
        ),
        make_trace_event(
            seq=2, idempotency_key="k2", thread_id="t1", turn_anchor="0:h1",
            event_type="tool_executed", outcome="error", tool_name="read_file", tool_call_id="c2",
            error_category="not_found", summary="Tool 'read_file' failed (not_found).",
        ),
        # Duplicate denied events across approval_decision + tool_blocked for same tool_call_id count once
        make_trace_event(
            seq=3, idempotency_key="k3", thread_id="t1", turn_anchor="0:h1",
            event_type="approval_decision", outcome="denied", tool_name="write_file", tool_call_id="c3",
            decision="no", summary="Approval decision 'no'.",
        ),
        make_trace_event(
            seq=4, idempotency_key="k4", thread_id="t1", turn_anchor="0:h1",
            event_type="tool_blocked", outcome="denied", tool_name="write_file", tool_call_id="c3",
            error_category="permission_denied", summary="Skipped 'write_file' because user denied.",
        ),
    ]
    msgs = [
        HumanMessage(content="run", id="h1"),
        ToolMessage(
            content=(
                "Verification Check: pytest | Kind: pytest | Outcome: failed\n"
                "Exit Code: 1 | Duration: 0.120s | Scan: complete | Digest: abc\n"
                "Files Checked: 1 | Files Skipped: 0 | Diagnostics: 1 shown of 1\n"
                "Summary: Pytest failed with 1 diagnostic(s)."
            ),
            name="run_pytest",
            tool_call_id="c4",
        ),
    ]
    rep = build_execution_report(
        thread_id="t1",
        change_state=cs,
        trace_events=events,
        messages=msgs,
    )
    assert rep.has_activity is True
    assert rep.tools_succeeded == 1
    assert rep.tools_failed == 1
    assert rep.tools_denied == 1
    assert len(rep.verification_runs) == 1
    assert rep.verification_runs[0].outcome == "failed"

    out = format_execution_report(rep)
    assert "Execution Report (Thread: t1 | Turn: 0:h1)" in out
    assert "1 modified (app.py)" in out
    assert "1 created (new.py)" in out
    assert "1 rolled back (old.py)" in out
    assert "1 successful, 1 failed, 1 denied" in out
    assert "pytest failed (Pytest failed with 1 diagnostic(s).)" in out
    assert "Failures:" in out
    assert "Potential side effects: terminal execution may have modified untracked files." in out


def test_execution_report_bounds_and_secret_redaction() -> None:
    many_files = tuple(
        FileChangeRecord(
            rel_path=f"dir/.env.prod/AIzaSecretReportKey1234567890_{i:02d}_{'x' * 100}.py",
            operation="modified",
            before_status="existing",
            after_status="existing",
            before_sha256="a",
            after_sha256="b",
            before_size=1,
            after_size=2,
            tool_names=("edit_file",),
            edit_count=1,
        )
        for i in range(25)
    )
    cs = TurnChangeState(turn_anchor="0:h1", changes=many_files)
    rep = build_execution_report(
        thread_id="t-sec",
        change_state=cs,
        trace_events=[],
        messages=[],
    )
    out = format_execution_report(rep)
    assert ".env.prod" not in out
    assert "AIzaSecretReportKey1234567890" not in out
    assert "[protected-env]" in out
    assert "[REDACTED]" in out
    assert len(out) <= MAX_REPORT_OUTPUT_CHARS


def test_cli_report_with_pytest_pass_fail_denial_rollback_and_no_llm_call(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    try:
        scripted: list[AIMessage] = []
        agent, workdir, bound_model = _setup_agent(
            tmp_path, monkeypatch, lambda *_a, **_kw: scripted.pop(0)
        )
        (workdir / "app.py").write_text("def val():\n    return 1\n", encoding="utf-8")
        (workdir / "tests").mkdir()
        (workdir / "tests" / "test_app.py").write_text(
            "from app import val\ndef test_val():\n    assert val() == 2\n",
            encoding="utf-8",
        )

        # Turn 1: run_pytest (fails), edit app.py, run_pytest (passes), denied write_file -> stops at approval_denied
        scripted[:] = [
            AIMessage(content="", tool_calls=[{"id": "p1", "name": "run_pytest", "args": {"paths": ["tests/test_app.py"]}}]),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "e1", "name": "edit_file", "args": {"file_path": "app.py", "old_text": "return 1", "new_text": "return 2"}},
                ],
            ),
            AIMessage(content="", tool_calls=[{"id": "p2", "name": "run_pytest", "args": {"paths": ["tests/test_app.py"]}}]),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "w_deny", "name": "write_file", "args": {"file_path": "skip.txt", "text": "no"}},
                ],
            ),
        ]
        decisions = iter([["yes"], ["yes"], ["yes"], ["no"]])
        monkeypatch.setattr(agent, "ask_permission", lambda _calls: next(decisions))

        cfg = agent.build_run_config("t-rep")
        res, _ = agent._run_agent_turn("fix and test", cfg, 0)
        assert res is not None
        assert res["messages"][-1].content == "I did not proceed with the action you declined. What would you like me to do next?"

        rep_before_rb = agent.get_thread_report(cfg)
        assert "1 modified (app.py)" in rep_before_rb
        assert "1 denied" in rep_before_rb
        assert "pytest failed" in rep_before_rb
        assert "pytest passed" in rep_before_rb
        assert "Potential side effects: run_pytest execution may have modified untracked files." in rep_before_rb

        # Roll back app.py via /rollback, then check /report and /changes in chat() without invoking LLM
        calls_before = bound_model.invoke.call_count
        inputs = iter(["/rollback app.py", "y", "/report", "/changes", "/exit"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))
        agent.chat(thread_id="t-rep")
        out = capsys.readouterr().out

        assert bound_model.invoke.call_count == calls_before
        assert "Execution Report" in out
        assert "1 rolled back (app.py)" in out
        assert "[rolled_back] app.py" in out
        assert (workdir / "app.py").read_text(encoding="utf-8") == "def val():\n    return 1\n"
    finally:
        os.chdir(orig_cwd)


def test_get_thread_report_reraises_persistence_error(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _workdir, _ = _setup_agent(tmp_path, monkeypatch, lambda *_a, **_kw: AIMessage(content="ok"))
        cfg = agent.build_run_config("t-rep-err")
        monkeypatch.setattr(
            agent,
            "_load_turn_change_state",
            lambda _c, *, runtime_context=None: agent.TurnChangeState(),
        )
        monkeypatch.setattr(agent, "get_thread_trace", lambda _c, **_kw: [])

        def _fail_get_state(*_a, **_kw):
            raise agent.PersistenceError("sqlite read failed")

        monkeypatch.setattr(agent.claude_code, "get_state", _fail_get_state)
        try:
            agent.get_thread_report(cfg)
            raise AssertionError("Expected PersistenceError")
        except agent.PersistenceError as exc:
            assert "sqlite read failed" in str(exc)

        agent.show_report(cfg)
        out = " ".join(capsys.readouterr().out.split())
        assert "Persistence error: sqlite read failed" in out
    finally:
        os.chdir(orig_cwd)
