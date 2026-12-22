from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from tools.terminal import (
    build_restricted_env,
    create_terminal_tool,
    run_terminal_command,
)


def test_terminal_successful_execution(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    term = create_terminal_tool(workdir)

    res = term.invoke({"commands": f'"{sys.executable}" -c "print(123)"'})
    assert "Status: success" in res
    assert "Exit code: 0" in res
    assert "123" in res


def test_terminal_nonzero_exit_code(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    res = run_terminal_command(
        workdir,
        f'"{sys.executable}" -c "import sys; print(\'oops\', file=sys.stderr); sys.exit(3)"',
    )
    assert "Status: failed" in res
    assert "Exit code: 3" in res
    assert "oops" in res


def test_terminal_missing_executable(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    res = run_terminal_command(workdir, "definitely_missing_executable_xyz_999 --version")
    assert "Status: launch_error" in res
    assert "Exit code: N/A" in res
    assert "executable not found" in res.lower()


def test_terminal_timeout_handling_and_process_termination(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    res = run_terminal_command(
        workdir,
        f'"{sys.executable}" -c "import time; print(\'started\', flush=True); time.sleep(10)"',
        timeout_seconds=1,
    )
    assert "Status: timeout" in res
    assert "timed out after 1s" in res


def test_terminal_timeout_terminates_mocked_process(tmp_path: Path, monkeypatch) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    fake_proc = MagicMock()
    fake_proc.pid = 999999
    fake_proc.stdout = None
    fake_proc.stderr = None
    fake_proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="x", timeout=1), -9]
    fake_proc.poll.side_effect = [None, -9]

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: fake_proc)
    killed = {"called": False}

    def fake_kill():
        killed["called"] = True

    fake_proc.kill.side_effect = fake_kill

    # Avoid calling OS taskkill on a fake PID
    import tools.terminal as term_mod

    monkeypatch.setattr(term_mod.shutil, "which", lambda name: None if name == "taskkill" else name)

    res = run_terminal_command(workdir, "python -c pass", timeout_seconds=1)
    assert "Status: timeout" in res
    assert killed["called"] is True


def test_terminal_working_dir_validation(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    sub = workdir / "sub"
    sub.mkdir(parents=True)
    (workdir / "file.txt").write_text("hi", encoding="utf-8")

    ok = run_terminal_command(
        workdir,
        f'"{sys.executable}" -c "import os; print(os.getcwd())"',
        working_dir="sub",
    )
    assert "Status: success" in ok
    assert "Working directory: sub" in ok

    missing_dir = run_terminal_command(workdir, "python --version", working_dir="no_such_dir")
    assert "Status: error" in missing_dir
    assert "does not exist" in missing_dir

    not_a_dir = run_terminal_command(workdir, "python --version", working_dir="file.txt")
    assert "Status: error" in not_a_dir
    assert "not a directory" in not_a_dir


def test_terminal_rejects_working_dir_outside_workspace(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    outside = (tmp_path / "outside").resolve()
    outside.mkdir()

    for bad_dir in ("..", "../outside", str(outside), "C:\\Windows"):
        res = run_terminal_command(workdir, "python --version", working_dir=bad_dir)
        assert "Status: error" in res
        assert "Exit code: N/A" in res


def test_environment_filtering_removes_secrets() -> None:
    fake_parent = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "GOOGLE_API_KEY": "secret-google",
        "TAVILY_API_KEY": "secret-tavily",
        "tavilyAPI": "secret-tavily-legacy",
        "ASSEMBLYAI_API_KEY": "secret-aai",
        "CUSTOM_SECRET_TOKEN": "should-not-leak",
    }
    filtered = build_restricted_env(fake_parent)

    assert "GOOGLE_API_KEY" not in filtered
    assert "TAVILY_API_KEY" not in filtered
    assert "tavilyAPI" not in filtered
    assert "ASSEMBLYAI_API_KEY" not in filtered
    assert "CUSTOM_SECRET_TOKEN" not in filtered
    assert filtered["PYTHONUTF8"] == "1"
    assert filtered["PYTHONIOENCODING"] == "utf-8"


def test_subprocess_does_not_receive_application_secrets(
    tmp_path: Path, monkeypatch
) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    monkeypatch.setenv("GOOGLE_API_KEY", "SECRET_G_999")
    monkeypatch.setenv("TAVILY_API_KEY", "SECRET_T_999")
    monkeypatch.setenv("tavilyAPI", "SECRET_TL_999")
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "SECRET_A_999")

    res = run_terminal_command(
        workdir,
        f'"{sys.executable}" -c "import os; keys=[k for k in (\'GOOGLE_API_KEY\',\'TAVILY_API_KEY\',\'tavilyAPI\',\'ASSEMBLYAI_API_KEY\') if k in os.environ]; print(\'FOUND:\', keys)"',
    )
    assert "Status: success" in res
    assert "FOUND: []" in res
    assert "SECRET_G_999" not in res
    assert "SECRET_T_999" not in res
    assert "SECRET_TL_999" not in res
    assert "SECRET_A_999" not in res


def test_terminal_output_truncation(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    res = run_terminal_command(
        workdir,
        f'"{sys.executable}" -c "import sys; print(\'A\' * 500); print(\'B\' * 500, file=sys.stderr)"',
        max_output_bytes=64,
    )
    assert "Status: success" in res
    assert "[truncated at 64 bytes]" in res
    assert "A" * 200 not in res
    assert "B" * 200 not in res


def test_terminal_invalid_utf8_output(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    res = run_terminal_command(
        workdir,
        f'"{sys.executable}" -c "import sys; sys.stdout.buffer.write(b\'ok-\\xff\\xfe-end\\n\')"',
    )
    assert "Status: success" in res
    assert "ok-\ufffd\ufffd-end" in res


def test_terminal_shell_operators_with_quoted_executable(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    res = run_terminal_command(
        workdir,
        f'"{sys.executable}" -c "print(\'step1\')" && "{sys.executable}" -c "print(\'step2\')"',
    )
    assert "Status: success" in res
    assert "step1" in res and "step2" in res


def test_approval_integration_and_denied_command_not_executed(
    tmp_path: Path, monkeypatch
) -> None:
    import langchain.chat_models as lcm

    import config as cfg_mod

    workdir = tmp_path / "my_project"
    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=workdir,
        google_api_key="test-google-key",
        tavily_api_key="",
        assemblyai_api_key="",
    )
    monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: fake_cfg)

    marker = workdir / "should_not_exist.txt"
    cmd = f'"{sys.executable}" -c "open(\'should_not_exist.txt\', \'w\').write(\'ran\')"'

    fake_model = MagicMock()
    bound_model = MagicMock()
    bound_model.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[{"name": "terminal", "args": {"commands": cmd}, "id": "call_term_1"}],
        ),
        AIMessage(content="Command was denied and not executed."),
    ]
    fake_model.bind_tools.return_value = bound_model
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)

    orig_cwd = Path.cwd()
    try:
        import skyre

        importlib.reload(skyre)
        skyre.ALLOWED_THIS_SESSION.clear()

        cfg: RunnableConfig = {"configurable": {"thread_id": "test-term-approval"}}
        paused = skyre.claude_code.invoke(
            {"messages": [HumanMessage(content="Run command")]},
            cfg,
        )
        assert "__interrupt__" in paused
        assert paused["__interrupt__"][0].value == [
            {"tool": "terminal", "args": {"commands": cmd}}
        ]
        assert not marker.exists()

        resumed = skyre.claude_code.invoke(Command(resume="no"), cfg)
        assert "__interrupt__" not in resumed
        assert not marker.exists()
        assert any(
            getattr(m, "type", None) == "tool" and "said no" in str(m.content).lower()
            for m in resumed["messages"]
        )
    finally:
        os.chdir(orig_cwd)


def test_terminal_secret_redaction_and_default_no_redactor(tmp_path: Path) -> None:
    from agent.approval_preview import default_redact_text

    ws = tmp_path / "term_redact_ws"
    ws.mkdir()

    # 1. Default redact_fn=None preserves backward-compatible raw output
    raw_tool = create_terminal_tool(ws)
    raw_out = raw_tool.invoke(
        {"commands": f'"{sys.executable}" -c "print(\'api_key=RAW_SECRET_123456\'); print(\'hello_world\')"'}
    )
    assert "RAW_SECRET_123456" in raw_out
    assert "hello_world" in raw_out

    # 2. With redact_fn provided, secrets in stdout/stderr are redacted while normal output stays intact
    redacted_tool = create_terminal_tool(ws, redact_fn=default_redact_text)
    safe_out = redacted_tool.invoke(
        {"commands": f'"{sys.executable}" -c "import sys; print(\'api_key=RAW_SECRET_123456\'); print(\'hello_world\'); print(\'token=ghp_1234567890abcdefghijklmnop\', file=sys.stderr)"'}
    )
    assert "RAW_SECRET_123456" not in safe_out
    assert "ghp_1234567890abcdefghijklmnop" not in safe_out
    assert "[REDACTED]" in safe_out
    assert "hello_world" in safe_out

    # 3. Error text is also redacted when redact_fn is provided
    err_out = redacted_tool.invoke(
        {"commands": "echo ok", "working_dir": "missing_api_key=TOPSECRET999"}
    )
    assert "TOPSECRET999" not in err_out
    assert "[REDACTED]" in err_out


def test_phase15_2_terminal_rejects_newlines_and_unbalanced_quotes(tmp_path: Path) -> None:
    ws = tmp_path / "term_integrity_ws"
    ws.mkdir()

    # Embedded LF and CR are rejected
    for bad_cmd in ("echo hi\necho pwn", "echo hi\recho pwn", ["echo ok", "echo\nbad"]):
        res = run_terminal_command(ws, bad_cmd)
        assert "Status: error" in res
        assert "newline or carriage-return" in res

    # Unbalanced quotes rejected on Windows
    if os.name == "nt":
        unbal = run_terminal_command(ws, 'echo "unclosed && whoami')
        assert "Status: error" in unbal
        assert "unbalanced quotes" in unbal

    # Balanced shell operators still work cleanly
    ok = run_terminal_command(ws, "echo hello && echo world")
    assert "Status: success" in ok
    assert "hello" in ok and "world" in ok
