"""Phase 12.4 end-to-end multi-turn, cross-provider, isolation, recovery, and verification tests."""

from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import langchain.chat_models as lcm
import pytest
from langchain_core.messages import AIMessage, HumanMessage

import config as cfg_mod
import skyre as agent
import tools.verification as tv


def _setup_mock_providers(
    tmp_path: Path,
    monkeypatch,
    repo: Path,
    *,
    gemini_secret: str = "AIzaSyE2EGeminiKey123456",
) -> tuple[dict[str, MagicMock], dict[str, list[list[object]]]]:
    """Configure an isolated workspace with per-provider mocked chat models."""
    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    monkeypatch.setattr(agent, "BASE_DIR", tmp_path)
    for key in (
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "SKYRE_PROVIDER",
        "SKYRE_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", gemini_secret)

    bound_by_provider: dict[str, MagicMock] = {}
    recorded_prompts: dict[str, list[list[object]]] = {}

    def _fake_init(model_arg: str, **kwargs):
        if kwargs.get("base_url"):
            prov = "openrouter"
        elif kwargs.get("model_provider") == "openai":
            prov = "openai"
        elif kwargs.get("model_provider") == "anthropic":
            prov = "anthropic"
        else:
            prov = "gemini"

        bound = bound_by_provider.setdefault(prov, MagicMock())
        recorded_prompts.setdefault(prov, [])

        model_mock = MagicMock()
        model_mock.bind_tools.return_value = bound
        return model_mock

    monkeypatch.setattr(lcm, "init_chat_model", _fake_init)
    monkeypatch.setattr(agent, "init_chat_model", _fake_init)
    monkeypatch.setattr(agent, "_llm_sleep", lambda *_a: None)
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo)
    return bound_by_provider, recorded_prompts


def _fake_popen_sequence(outcomes: list[tuple[bytes, int]]):
    """Build a Popen mock returning sequential (stdout_bytes, returncode) outcomes."""
    argvs: list[list[str]] = []
    kwargs_list: list[dict[str, object]] = []
    idx = 0

    def _factory(argv, *args, **kwargs):
        nonlocal idx
        argvs.append(list(argv))
        kwargs_list.append(dict(kwargs))
        stdout_bytes, rc = outcomes[idx]
        idx += 1

        proc = MagicMock()
        proc.returncode = rc
        proc.poll.return_value = rc
        proc.stdout = io.BytesIO(stdout_bytes)
        proc.stderr = io.BytesIO(b"")
        proc.wait.return_value = rc
        return proc

    return _factory, argvs, kwargs_list


def test_e2e_multi_turn_coding_cross_provider_and_verification(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "e2e_repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    if os.name == "nt":
        ws_py = repo / ".venv" / "Scripts" / "python.exe"
    else:
        ws_py = repo / ".venv" / "bin" / "python"
    ws_py.parent.mkdir(parents=True)
    ws_py.write_bytes(b"")

    gemini_secret = "AIzaSyE2EGeminiSecret111"
    openai_secret = "sk-proj-e2e-openai-secret-222"
    or_secret = "sk-or-v1-e2e-openrouter-secret-333"
    ant_secret = "sk-ant-e2e-anthropic-secret-444"

    bound_by_prov, recorded = _setup_mock_providers(
        tmp_path, monkeypatch, repo, gemini_secret=gemini_secret
    )
    thread_id = "e2e-multi-1"
    cfg = agent.build_run_config(thread_id=thread_id)

    # Script Turn 1 (Gemini): read_file -> edit_file (HITL) -> failing run_pytest (HITL) -> fix -> passing run_pytest -> summary
    gem_responses = iter(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "g_read", "name": "read_file", "args": {"file_path": "calc.py"}}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "g_edit_1",
                        "name": "edit_file",
                        "args": {
                            "file_path": "calc.py",
                            "old_text": "return a - b",
                            "new_text": "return a + b + 1",
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "g_pt_1", "name": "run_pytest", "args": {"paths": ["tests/test_calc.py"]}}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "g_edit_2",
                        "name": "edit_file",
                        "args": {
                            "file_path": "calc.py",
                            "old_text": "return a + b + 1",
                            "new_text": "return a + b",
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "g_pt_2", "name": "run_pytest", "args": {"paths": ["tests/test_calc.py"]}}],
            ),
            AIMessage(content="Fixed calc.add and verified with pytest."),
        ]
    )

    def _gem_invoke(msgs, **_kw):
        recorded["gemini"].append(list(msgs))
        return next(gem_responses)

    bound_by_prov["gemini"].invoke.side_effect = _gem_invoke

    fake_popen, popen_argvs, _ = _fake_popen_sequence(
        [
            (b"FAILED tests/test_calc.py::test_add - assert 6 == 5\n1 failed in 0.02s\n", 1),
            (b"1 passed in 0.01s\n", 0),
            (b'{"generalDiagnostics": [], "summary": {"errorCount": 0, "warningCount": 0, "informationCount": 0}}', 0),
        ]
    )

    with patch.object(subprocess, "Popen", fake_popen):
        r1 = agent.run_turn_service("Fix calc.py add() and run pytest", cfg)
        assert r1.status == "interrupted"
        assert r1.pending_approvals[0]["tool"] == "edit_file"

        r2 = agent.resume_turn_service(cfg, decisions={"g_edit_1": "yes"})
        assert r2.status == "interrupted"
        assert r2.pending_approvals[0]["tool"] == "run_pytest"

        r3 = agent.resume_turn_service(cfg, decisions={"g_pt_1": "yes"})
        assert r3.status == "interrupted"
        assert r3.pending_approvals[0]["tool"] == "edit_file"

        r4 = agent.resume_turn_service(cfg, decisions={"g_edit_2": "yes"})
        assert r4.status == "interrupted"
        assert r4.pending_approvals[0]["tool"] == "run_pytest"

        r5 = agent.resume_turn_service(cfg, decisions={"g_pt_2": "yes"})
        assert r5.status == "completed"

    assert "return a + b" in (repo / "calc.py").read_text(encoding="utf-8")
    assert Path(popen_argvs[0][0]) == ws_py.resolve()
    assert Path(popen_argvs[1][0]) == ws_py.resolve()

    # Switch Gemini -> OpenAI on the SAME thread; verify context continuity & no stale tool re-execution
    sw_openai = agent.switch_model_service("openai", "gpt-4o", api_key=openai_secret)
    assert sw_openai.provider == "openai"

    def _openai_invoke(msgs, **_kw):
        recorded["openai"].append(list(msgs))
        return AIMessage(content="OpenAI continuation confirmed calc.py fix.")

    bound_by_prov["openai"].invoke.side_effect = _openai_invoke

    with patch.object(subprocess, "Popen", fake_popen):
        r_openai = agent.run_turn_service("Summarize what we fixed in calc.py", cfg)
    assert r_openai.status == "completed"
    # Verify OpenAI received projected Turn 1 history (HumanMessage + tool/assistant context)
    openai_msgs = recorded["openai"][0]
    assert any(isinstance(m, HumanMessage) and "Fix calc.py" in str(m.content) for m in openai_msgs)
    assert any("Fixed calc.add" in str(getattr(m, "content", "")) for m in openai_msgs)
    assert len(popen_argvs) == 2  # No stale pytest re-run

    # Switch OpenAI -> OpenRouter and run Pyright verification
    sw_or = agent.switch_model_service(
        "openrouter", "meta-llama/llama-3.3-70b-instruct:free", api_key=or_secret
    )
    assert sw_or.provider == "openrouter"
    or_calls = iter(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "or_pr", "name": "run_pyright", "args": {"paths": ["calc.py"]}}],
            ),
            AIMessage(content="Pyright passed on calc.py."),
        ]
    )

    def _or_invoke(msgs, **_kw):
        recorded["openrouter"].append(list(msgs))
        return next(or_calls)

    bound_by_prov["openrouter"].invoke.side_effect = _or_invoke
    with patch.object(subprocess, "Popen", fake_popen):
        r_or = agent.run_turn_service("Run pyright on calc.py", cfg)
    assert r_or.status == "completed"
    assert len(popen_argvs) == 3
    assert "--pythonpath" in popen_argvs[2]
    pp_idx = popen_argvs[2].index("--pythonpath")
    assert Path(popen_argvs[2][pp_idx + 1]) == Path(sys.executable)
    assert Path(popen_argvs[2][pp_idx + 1]) != ws_py.resolve()

    # Switch OpenRouter -> Anthropic and verify final report, diagnostics, and zero secret leakage
    sw_ant = agent.switch_model_service(
        "anthropic", "claude-3-5-sonnet-latest", api_key=ant_secret
    )
    assert sw_ant.provider == "anthropic"
    bound_by_prov["anthropic"].invoke.side_effect = lambda msgs, **_kw: (
        recorded["anthropic"].append(list(msgs)) or AIMessage(content="Anthropic final check ok.")
    )
    r_ant = agent.run_turn_service("Final status check", cfg)
    assert r_ant.status == "completed"

    diag = agent.get_thread_diagnostics(cfg)
    assert diag.process.provider == "anthropic"
    assert diag.process.model_name == "claude-3-5-sonnet-latest"
    assert diag.thread.has_checkpoint is True

    report_text = agent.get_thread_report(cfg)
    trace_json = json.dumps(agent.get_thread_trace(cfg, current_turn_only=False))
    for secret in (gemini_secret, openai_secret, or_secret, ant_secret):
        assert secret not in report_text
        assert secret not in trace_json


def test_e2e_workspace_thread_isolation_and_approval_restart_recovery(
    tmp_path: Path, monkeypatch
) -> None:
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    if os.name == "nt":
        ws_a_py = ws_a / ".venv" / "Scripts" / "python.exe"
    else:
        ws_a_py = ws_a / ".venv" / "bin" / "python"
    ws_a_py.parent.mkdir(parents=True)
    ws_a_py.write_bytes(b"")

    bound_by_prov, _ = _setup_mock_providers(tmp_path, monkeypatch, ws_a)
    cfg_a1 = agent.build_run_config(thread_id="iso-a1")
    cfg_a2 = agent.build_run_config(thread_id="iso-a2")

    # 1. Denied write_file never writes to disk
    bound_by_prov["gemini"].invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {"id": "deny_1", "name": "write_file", "args": {"file_path": "denied.txt", "text": "no"}}
            ],
        ),
    ]
    res_pend_deny = agent.run_turn_service("create denied.txt", cfg_a1)
    assert res_pend_deny.status == "interrupted"
    res_denied = agent.resume_turn_service(cfg_a1, decisions={"deny_1": "no"})
    assert res_denied.status == "completed"
    assert not (ws_a / "denied.txt").exists()

    # 2. Approved write_file executes once, and pending approval survives restart without re-running prior write
    import tools.filesystem as tfs

    write_count = 0
    orig_atomic_write = tfs._atomic_write_text

    def _counting_atomic_write(*args, **kwargs):
        nonlocal write_count
        write_count += 1
        return orig_atomic_write(*args, **kwargs)

    monkeypatch.setattr(tfs, "_atomic_write_text", _counting_atomic_write)

    bound_by_prov["gemini"].invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {"id": "app_1", "name": "write_file", "args": {"file_path": "approved.txt", "text": "ok"}}
            ],
        ),
        AIMessage(content="Created approved.txt"),
    ]
    r_app = agent.run_turn_service("create approved.txt", cfg_a1)
    assert r_app.status == "interrupted"
    r_app_done = agent.resume_turn_service(cfg_a1, decisions={"app_1": "yes"})
    assert r_app_done.status == "completed"
    assert write_count == 1
    assert (ws_a / "approved.txt").read_text(encoding="utf-8") == "ok"

    # Pending approval left open before simulated restart
    bound_by_prov["gemini"].invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "pend_restart",
                    "name": "write_file",
                    "args": {"file_path": "after_restart.txt", "text": "restarted"},
                }
            ],
        ),
        AIMessage(content="Created after_restart.txt"),
    ]
    r_before_restart = agent.run_turn_service("create after_restart.txt", cfg_a1)
    assert r_before_restart.status == "interrupted"

    # Simulate process restart on ws_a
    agent.configure_workspace(ws_a)
    cfg_a1_restarted = agent.build_run_config(thread_id="iso-a1")
    pending = agent.get_pending_approvals_service(cfg_a1_restarted)
    assert len(pending) == 1
    assert pending[0]["id"] == "pend_restart"

    # Thread iso-a2 in same workspace remains completely isolated
    assert agent.get_pending_approvals_service(cfg_a2) == ()
    assert agent.get_thread_diagnostics(cfg_a2).thread.has_checkpoint is False

    r_after_restart = agent.resume_turn_service(cfg_a1_restarted, decisions={"pend_restart": "yes"})
    assert r_after_restart.status == "completed"
    assert write_count == 2  # approved.txt was NOT re-executed on restart recovery
    assert (ws_a / "after_restart.txt").read_text(encoding="utf-8") == "restarted"

    # 3. Switch to ws_b: isolated checkpoints + fallback interpreter for verification
    agent.configure_workspace(ws_b)
    cfg_b1 = agent.build_run_config(thread_id="iso-a1")
    assert agent.get_thread_diagnostics(cfg_b1).thread.has_checkpoint is False
    assert Path(tv.resolve_workspace_python_executable(ws_a)) == ws_a_py.resolve()
    assert tv.resolve_workspace_python_executable(ws_b) == sys.executable


def test_e2e_transient_retry_permanent_error_cancel_and_continuation(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "e2e_retry_repo"
    repo.mkdir()
    bound_by_prov, _ = _setup_mock_providers(tmp_path, monkeypatch, repo)
    cfg = agent.build_run_config(thread_id="e2e-retry-t1")

    class _HttpErr(Exception):
        def __init__(self, msg: str, status_code: int):
            super().__init__(msg)
            self.status_code = status_code

    # Turn 1 succeeds
    bound_by_prov["gemini"].invoke.side_effect = [AIMessage(content="Turn 1 ok.")]
    assert agent.run_turn_service("turn 1", cfg).status == "completed"

    # Turn 2 hits transient 429 then recovers
    bound_by_prov["gemini"].invoke.side_effect = [
        _HttpErr("rate limit", status_code=429),
        AIMessage(content="Turn 2 recovered."),
    ]
    r2 = agent.run_turn_service("turn 2", cfg)
    assert r2.status == "completed"
    assert "Turn 2 recovered." in str(r2.messages[-1].content)

    # Turn 3 hits permanent 401 -> no retry, clean error, checkpoint intact
    bound_by_prov["gemini"].invoke.side_effect = [_HttpErr("unauthorized", status_code=401)]
    r3 = agent.run_turn_service("turn 3", cfg)
    assert r3.status == "error"
    assert r3.error is not None and "Authentication or permission failed" in r3.error

    # CancelledError propagates without retry
    bound_by_prov["gemini"].invoke.side_effect = [asyncio.CancelledError()]
    with pytest.raises(asyncio.CancelledError):
        agent._invoke_model_with_retry(
            bound_by_prov["gemini"].invoke,
            [],
            ts=agent.sync_turn_trace_state(None, []),
            thread_id="e2e-retry-t1",
            msg_idx=0,
        )

    # Turn 4 continues cleanly on the same thread after permanent error & cancellation
    bound_by_prov["gemini"].invoke.side_effect = [AIMessage(content="Turn 4 continued cleanly.")]
    r4 = agent.run_turn_service("turn 4", cfg)
    assert r4.status == "completed"
    assert "Turn 4 continued cleanly." in str(r4.messages[-1].content)
