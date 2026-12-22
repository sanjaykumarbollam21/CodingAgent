from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import api
import skyre
from agent.changes import RollbackPlan
from agent.persistence import PersistenceError, WorkspaceIsolationError


def _setup_api_workspace(
    tmp_path: Path,
    monkeypatch,
    responses: list[AIMessage],
) -> tuple[Path, MagicMock]:
    import langchain.chat_models as lcm

    fake_model = MagicMock()
    bound_model = MagicMock()
    bound_model.invoke.side_effect = list(responses)
    fake_model.bind_tools.return_value = bound_model

    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyApiTestGoogleKey12345678901234")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-ApiTestTavilyKey12345678")
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)
    monkeypatch.setattr(skyre, "init_chat_model", lambda *_a, **_kw: fake_model)
    monkeypatch.setattr(skyre, "model", None)

    repo = tmp_path / "api_repo"
    repo.mkdir(exist_ok=True)
    skyre.configure_workspace(repo)
    return repo, bound_model


def test_api_health_validation_and_lifecycle_ownership(
    tmp_path: Path, monkeypatch
) -> None:
    repo, _ = _setup_api_workspace(tmp_path, monkeypatch, [AIMessage(content="ok")])
    ctx = skyre.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None

    # manage_lifecycle=False must NOT close the shared runtime on shutdown
    close_calls = 0
    orig_close = skyre._close_active_checkpointer

    def _spy_close() -> None:
        nonlocal close_calls
        close_calls += 1

    monkeypatch.setattr(skyre, "_close_active_checkpointer", _spy_close)
    with TestClient(api.create_app(manage_lifecycle=False)) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["workspace_id"] == ctx.workspace_id
        assert body["workdir"] == str(repo.resolve())

        # Whitespace-only prompt and rollback path rejected with 422
        assert client.post("/threads/t1/turns", json={"prompt": "   "}).status_code == 422
        assert client.post("/threads/t1/rollback/preview", json={"file_path": "  \t "}).status_code == 422
        assert client.post("/threads/t1/rollback/execute", json={"file_path": ""}).status_code == 422

        # Recursion limit bounds
        assert client.post("/threads/t1/turns", json={"prompt": "hi", "recursion_limit": 0}).status_code == 422
        assert client.post("/threads/t1/turns", json={"prompt": "hi", "recursion_limit": 201}).status_code == 422

        # Invalid thread_id rejected with 400
        assert client.post("/threads/%20/turns", json={"prompt": "hi"}).status_code == 400
        assert client.get("/threads/-bad/approvals").status_code == 400

    assert close_calls == 0
    assert getattr(ctx.checkpointer, "_closed", False) is False

    # manage_lifecycle=True calls _close_active_checkpointer on shutdown (spied, real runtime preserved)
    with TestClient(api.create_app(workdir=repo, manage_lifecycle=True)) as client_owned:
        assert client_owned.get("/health").status_code == 200
    assert close_calls == 1
    assert getattr(skyre.CURRENT_RUNTIME_CONTEXT.checkpointer, "_closed", False) is False  # type: ignore[union-attr]

    # Uninitialized and closed checkpointer health checks return 503
    monkeypatch.setattr(skyre, "_close_active_checkpointer", orig_close)
    saved_ctx = skyre.CURRENT_RUNTIME_CONTEXT
    monkeypatch.setattr(skyre, "CURRENT_RUNTIME_CONTEXT", None)
    with TestClient(api.create_app()) as client_uninit:
        assert client_uninit.get("/health").status_code == 503
    monkeypatch.setattr(skyre, "CURRENT_RUNTIME_CONTEXT", saved_ctx)

    monkeypatch.setattr(saved_ctx.checkpointer, "_closed", True)  # type: ignore[union-attr]
    with TestClient(api.create_app()) as client_closed:
        assert client_closed.get("/health").status_code == 503


def test_api_turn_approval_resume_duplicate_and_rollback_flow(
    tmp_path: Path, monkeypatch
) -> None:
    repo, _ = _setup_api_workspace(
        tmp_path,
        monkeypatch,
        [
            AIMessage(content="hello api"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "api_c1",
                        "name": "edit_file",
                        "args": {"file_path": "app.py", "old_text": "v = 1", "new_text": "v = 2"},
                    }
                ],
            ),
            AIMessage(content="edit applied"),
        ],
    )
    (repo / "app.py").write_text("v = 1\n", encoding="utf-8")

    with TestClient(api.create_app()) as client:
        # 1. Completed turn
        r_ok = client.post("/threads/api-t1/turns", json={"prompt": "say hi", "recursion_limit": 25})
        assert r_ok.status_code == 200
        d_ok = r_ok.json()
        assert d_ok["status"] == "completed"
        assert d_ok["pending_approvals"] == []
        assert d_ok["message_count"] >= 2

        # 2. Interrupted turn + approval retrieval
        r_int = client.post("/threads/api-t1/turns", json={"prompt": "edit app.py"})
        assert r_int.status_code == 200
        d_int = r_int.json()
        assert d_int["status"] == "interrupted"
        assert len(d_int["pending_approvals"]) == 1
        assert d_int["pending_approvals"][0]["id"] == "api_c1"

        r_app = client.get("/threads/api-t1/approvals")
        assert r_app.status_code == 200
        assert r_app.json()["pending_approvals"][0]["id"] == "api_c1"

        # 3. Resume approval succeeds
        r_res = client.post("/threads/api-t1/resume", json={"decisions": {"api_c1": "yes"}})
        assert r_res.status_code == 200
        assert r_res.json()["status"] == "completed"
        assert (repo / "app.py").read_text(encoding="utf-8") == "v = 2\n"

        # 4. Duplicate resume returns HTTP 409
        r_dup = client.post("/threads/api-t1/resume", json={"decisions": {"api_c1": "yes"}})
        assert r_dup.status_code == 409

        # 5. Rollback preview & execute
        r_prev = client.post("/threads/api-t1/rollback/preview", json={"file_path": "app.py"})
        assert r_prev.status_code == 200
        assert r_prev.json()["allowed"] is True
        assert (repo / "app.py").read_text(encoding="utf-8") == "v = 2\n"

        r_exec = client.post("/threads/api-t1/rollback/execute", json={"file_path": "app.py"})
        assert r_exec.status_code == 200
        assert r_exec.json()["ok"] is True
        assert r_exec.json()["checkpoint_updated"] is True
        assert (repo / "app.py").read_text(encoding="utf-8") == "v = 1\n"


def test_api_error_mapping_secret_redaction_and_port_validation(
    tmp_path: Path, monkeypatch
) -> None:
    _setup_api_workspace(tmp_path, monkeypatch, [AIMessage(content="ok")])
    secret = "AIzaSyApiTestGoogleKey12345678901234"
    tvly = "tvly-ApiTestTavilyKey12345678"

    with TestClient(api.create_app()) as client:
        # Secret redaction in TurnResponse messages, tool_calls, pending_approvals, and errors
        monkeypatch.setattr(
            skyre,
            "run_turn_service",
            lambda *_a, **_kw: skyre.TurnResult(
                status="interrupted",
                messages=(
                    HumanMessage(content=f"use {secret}"),
                    AIMessage(
                        content=f"key {tvly}",
                        tool_calls=[{"id": "c1", "name": "terminal", "args": {"commands": f"echo {secret}"}}],
                    ),
                    ToolMessage(content=f"out {tvly}", tool_call_id="c1", name="terminal"),
                ),
                pending_approvals=({"id": "c1", "tool": "terminal", "args": {"commands": secret}, "preview": tvly},),
                message_count=3,
                error=f"warn {secret}",
                error_category="runtime_error",
            ),
        )
        r_red = client.post("/threads/red-t1/turns", json={"prompt": "check"})
        assert r_red.status_code == 200
        raw_text = r_red.text
        assert secret not in raw_text
        assert tvly not in raw_text
        assert "[REDACTED]" in raw_text

        # Secret redaction in rollback preview/execute
        monkeypatch.setattr(
            skyre,
            "preview_rollback_service",
            lambda *_a, **_kw: RollbackPlan(
                allowed=True,
                rel_path="a.py",
                action="restore",
                preview=f"-{secret}",
                reason=f"ok {tvly}",
            ),
        )
        r_rp = client.post("/threads/red-t1/rollback/preview", json={"file_path": "a.py"})
        assert r_rp.status_code == 200
        assert secret not in r_rp.text and tvly not in r_rp.text

        monkeypatch.setattr(
            skyre,
            "execute_rollback_service",
            lambda *_a, **_kw: skyre.RollbackExecutionResult(
                ok=True,
                message=f"done {secret}",
                checkpoint_updated=False,
                warning=f"warn {tvly}",
            ),
        )
        r_re = client.post("/threads/red-t1/rollback/execute", json={"file_path": "a.py"})
        assert r_re.status_code == 200
        assert secret not in r_re.text and tvly not in r_re.text

        # HTTP error mapping & redacted HTTPException details
        monkeypatch.setattr(
            skyre,
            "run_turn_service",
            lambda *_a, **_kw: (_ for _ in ()).throw(ValueError(f"bad {secret}")),
        )
        r_400 = client.post("/threads/red-t1/turns", json={"prompt": "x"})
        assert r_400.status_code == 400
        assert secret not in r_400.text and "[REDACTED]" in r_400.text

        monkeypatch.setattr(
            skyre,
            "run_turn_service",
            lambda *_a, **_kw: (_ for _ in ()).throw(WorkspaceIsolationError(f"iso {secret}")),
        )
        r_409 = client.post("/threads/red-t1/turns", json={"prompt": "x"})
        assert r_409.status_code == 409
        assert secret not in r_409.text

        monkeypatch.setattr(
            skyre,
            "get_pending_approvals_service",
            lambda *_a, **_kw: (_ for _ in ()).throw(PersistenceError(f"db {tvly}")),
        )
        r_503 = client.get("/threads/red-t1/approvals")
        assert r_503.status_code == 503
        assert tvly not in r_503.text

        monkeypatch.setattr(
            skyre,
            "resume_turn_service",
            lambda *_a, **_kw: skyre.TurnResult(
                status="error",
                messages=(),
                pending_approvals=(),
                message_count=0,
                error=f"db {secret}",
                error_category="persistence_error",
            ),
        )
        r_res_503 = client.post("/threads/red-t1/resume", json={"decisions": {"c1": "yes"}})
        assert r_res_503.status_code == 503
        assert secret not in r_res_503.text

    # Port validation in api.main()
    for bad_port in ("0", "-1", "65536"):
        with pytest.raises(SystemExit):
            api.main(["--port", bad_port])

    called: dict[str, object] = {}

    def _fake_uvicorn_run(app, *, host: str, port: int, workers: int) -> None:
        called["host"] = host
        called["port"] = port
        called["workers"] = workers

    monkeypatch.setattr(api.uvicorn, "run", _fake_uvicorn_run)
    assert api.main(["--port", "8123"]) == 0
    assert called == {"host": "127.0.0.1", "port": 8123, "workers": 1}


def test_api_http_concurrency_interrupted_tools_conflict_and_invalid_workdir(
    tmp_path: Path, monkeypatch
) -> None:
    import threading

    repo, bound_model = _setup_api_workspace(
        tmp_path,
        monkeypatch,
        [
            AIMessage(content="same 1"),
            AIMessage(content="same 2"),
            AIMessage(content="ind 1"),
            AIMessage(content="ind 2"),
        ],
    )
    ctx = skyre.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None
    orig_invoke = ctx.graph.invoke

    with TestClient(api.create_app()) as client:
        # 1. Conflicting resume request returns HTTP 400
        r_conflict = client.post(
            "/threads/http-c1/resume",
            json={"decisions": {"c1": "yes"}, "resume_interrupted_tools": True},
        )
        assert r_conflict.status_code == 400

        # 2. HTTP-layer concurrency on the same thread serializes
        active_same = 0
        max_same = 0
        same_entered = threading.Event()
        second_arrived_at_service = threading.Event()
        same_release = threading.Event()
        count_lock = threading.Lock()
        orig_run_turn_service = skyre.run_turn_service

        def _spy_run_turn_service(prompt_text, config, *args, **kwargs):
            if prompt_text == "t2":
                second_arrived_at_service.set()
            return orig_run_turn_service(prompt_text, config, *args, **kwargs)

        def _controlled_invoke(inp, config, *args, **kwargs):
            nonlocal active_same, max_same
            with count_lock:
                active_same += 1
                max_same = max(max_same, active_same)
                first_call = active_same == 1 and not same_entered.is_set()
                if first_call:
                    same_entered.set()
            try:
                if first_call:
                    assert same_release.wait(timeout=5.0)
                return orig_invoke(inp, config, *args, **kwargs)
            finally:
                with count_lock:
                    active_same -= 1

        monkeypatch.setattr(skyre, "run_turn_service", _spy_run_turn_service)
        monkeypatch.setattr(ctx.graph, "invoke", _controlled_invoke)
        same_statuses: list[int] = []
        t1 = threading.Thread(
            target=lambda: same_statuses.append(
                client.post("/threads/http-same/turns", json={"prompt": "t1"}).status_code
            )
        )
        t2 = threading.Thread(
            target=lambda: same_statuses.append(
                client.post("/threads/http-same/turns", json={"prompt": "t2"}).status_code
            )
        )
        started_same: list[tuple[str, threading.Thread]] = []
        try:
            t1.start()
            started_same.append(("t1", t1))
            assert same_entered.wait(timeout=5.0), "First request did not block inside service"
            t2.start()
            started_same.append(("t2", t2))
            assert second_arrived_at_service.wait(timeout=5.0), (
                "Second request did not reach service boundary while first was blocked"
            )
            same_release.set()
        finally:
            same_release.set()
            for _label, thr in started_same:
                thr.join(timeout=5.0)
            for label, thr in started_same:
                assert not thr.is_alive(), f"Thread '{label}' did not terminate"
        monkeypatch.setattr(skyre, "run_turn_service", orig_run_turn_service)
        assert max_same == 1
        assert same_statuses == [200, 200]

        # 3. Independent thread requests run concurrently
        barrier = threading.Barrier(2, timeout=5.0)

        def _barrier_invoke(inp, config, *args, **kwargs):
            barrier.wait()
            return orig_invoke(inp, config, *args, **kwargs)

        monkeypatch.setattr(ctx.graph, "invoke", _barrier_invoke)
        ind_statuses: list[int] = []
        ta = threading.Thread(
            target=lambda: ind_statuses.append(
                client.post("/threads/http-ind-a/turns", json={"prompt": "a"}).status_code
            )
        )
        tb = threading.Thread(
            target=lambda: ind_statuses.append(
                client.post("/threads/http-ind-b/turns", json={"prompt": "b"}).status_code
            )
        )
        try:
            ta.start()
            tb.start()
        finally:
            for thr in (ta, tb):
                if thr.is_alive():
                    thr.join(timeout=5.0)
            for label, thr in (("ta", ta), ("tb", tb)):
                assert not thr.is_alive(), f"Thread '{label}' did not terminate"
        assert ind_statuses == [200, 200]

        # 4. Interrupted-tool resume through HTTP endpoint
        monkeypatch.setattr(ctx.graph, "invoke", orig_invoke)
        cfg_tools = skyre.build_run_config(thread_id="http-tools")
        ctx.graph.update_state(
            cfg_tools,
            {
                "messages": [
                    HumanMessage(content="write tool_out.txt"),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "ht_1",
                                "name": "write_file",
                                "args": {"file_path": "tool_out.txt", "text": "via http"},
                            }
                        ],
                    ),
                ]
            },
            as_node="human_review",
        )
        bound_model.invoke.side_effect = [AIMessage(content="tool resumed via http")]
        r_tools = client.post(
            "/threads/http-tools/resume",
            json={"resume_interrupted_tools": True},
        )
        assert r_tools.status_code == 200
        assert r_tools.json()["status"] == "completed"
        assert (repo / "tool_out.txt").read_text(encoding="utf-8") == "via http"

    # 5. Invalid workspace startup fails cleanly without corrupting active runtime
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(ValueError), TestClient(api.create_app(workdir=missing_dir)):
        pass
    assert skyre.CURRENT_RUNTIME_CONTEXT is ctx
    assert getattr(ctx.checkpointer, "_closed", False) is False
    with TestClient(api.create_app()) as client_after:
        assert client_after.get("/health").status_code == 200


def test_api_main_startup_error_handling_and_help_without_key(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import os
    import subprocess
    import sys

    # 1. Invalid --workdir returns nonzero exit code with clear stderr message
    missing = tmp_path / "no_such_workdir"
    rc_bad_dir = api.main(["--workdir", str(missing)])
    assert rc_bad_dir == 2
    assert "Startup error: invalid --workdir" in capsys.readouterr().err

    # 2. Port conflict (OSError or SystemExit(1) from uvicorn.run) returns nonzero exit code
    monkeypatch.setattr(
        api.uvicorn,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("Address already in use")),
    )
    rc_os = api.main(["--port", "8124"])
    assert rc_os == 1
    assert "unable to bind to 127.0.0.1:8124" in capsys.readouterr().err

    monkeypatch.setattr(
        api.uvicorn,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(SystemExit(1)),
    )
    rc_sys = api.main(["--port", "8125"])
    assert rc_sys == 1
    assert "failed to start on 127.0.0.1:8125" in capsys.readouterr().err

    # 3. --help works without GOOGLE_API_KEY
    env = os.environ.copy()
    env.pop("GOOGLE_API_KEY", None)
    help_res = subprocess.run(
        [sys.executable, "api.py", "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    assert help_res.returncode == 0
    assert "usage: skyre-api" in help_res.stdout


def test_api_main_lifespan_startup_failure_returns_nonzero(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import asyncio

    ws = tmp_path / "lifespan_fail_ws"
    ws.mkdir()

    def _boom(_workdir: Path) -> None:
        raise RuntimeError("Simulated configure_workspace failure")

    monkeypatch.setattr(skyre, "configure_workspace", _boom)

    # 1. Real uvicorn.run() exits nonzero (STARTUP_FAILURE=3 in Uvicorn 0.58.0)
    rc_real = api.main(["--workdir", str(ws), "--port", "8126"])
    assert rc_real != 0
    assert "Startup error: API server failed during application startup." in capsys.readouterr().err

    # 2. Even if uvicorn.run() swallows the lifespan exception and returns normally,
    #    main() must still return nonzero.
    def _swallowing_uvicorn_run(app, *, host: str, port: int, workers: int) -> None:
        assert host == "127.0.0.1"
        assert port == 8127
        assert workers == 1

        async def _run_lifespan() -> None:
            try:
                async with app.router.lifespan_context(app):
                    pass
            except RuntimeError:
                pass

        asyncio.run(_run_lifespan())

    monkeypatch.setattr(api.uvicorn, "run", _swallowing_uvicorn_run)
    rc_swallowed = api.main(["--workdir", str(ws), "--port", "8127"])
    assert rc_swallowed == 1
    assert "Startup error: API server failed during application startup." in capsys.readouterr().err

    # 3. Normal startup + graceful shutdown returns 0 and does not report startup failure.
    closed: list[bool] = []
    monkeypatch.setattr(skyre, "configure_workspace", lambda _workdir: None)
    monkeypatch.setattr(skyre, "_close_active_checkpointer", lambda: closed.append(True))

    def _normal_uvicorn_run(app, *, host: str, port: int, workers: int) -> None:
        async def _run_lifespan() -> None:
            async with app.router.lifespan_context(app):
                pass

        asyncio.run(_run_lifespan())

    monkeypatch.setattr(api.uvicorn, "run", _normal_uvicorn_run)
    rc_ok = api.main(["--workdir", str(ws), "--port", "8128"])
    assert rc_ok == 0
    assert closed == [True]
    assert capsys.readouterr().err == ""


def test_api_live_uvicorn_localhost_health_smoke(tmp_path: Path) -> None:
    import os
    import socket
    import subprocess
    import sys
    import threading
    import time

    import httpx

    smoke_ws = tmp_path / "live_smoke_ws"
    smoke_ws.mkdir()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    env = os.environ.copy()
    env.setdefault("GOOGLE_API_KEY", "AIzaSySmokeTestDummyKey12345678901234")
    proc = subprocess.Popen(
        [sys.executable, "api.py", "--workdir", str(smoke_ws), "--port", str(port)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    wait_ev = threading.Event()
    try:
        deadline = time.monotonic() + 15.0
        last_err: Exception | None = None
        health_data: dict[str, object] | None = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2.0)
                raise AssertionError(f"uvicorn exited early ({proc.returncode}): {out}\n{err}")
            try:
                resp = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
                if resp.status_code == 200:
                    health_data = resp.json()
                    break
            except httpx.HTTPError as exc:
                last_err = exc
            wait_ev.wait(0.1)

        assert health_data is not None, f"Timed out waiting for /health: {last_err}"
        assert health_data["status"] == "ok"
        assert Path(str(health_data["workdir"])) == smoke_ws.resolve()
        assert str(health_data["workspace_id"]).startswith("ws-")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        assert proc.poll() is not None, "Live uvicorn smoke process did not terminate"


def test_api_inspection_endpoints_empty_and_populated_state(
    tmp_path: Path, monkeypatch
) -> None:
    repo, _bound_model = _setup_api_workspace(
        tmp_path,
        monkeypatch,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_plan",
                        "args": {
                            "goal": "Create greeting module",
                            "steps": ["Write hello.py"],
                        },
                        "id": "call_plan_1",
                        "type": "tool_call",
                    },
                    {
                        "name": "write_file",
                        "args": {"file_path": "hello.py", "text": "print('hi')\n"},
                        "id": "call_write_1",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="Created hello.py."),
            AIMessage(content="Second turn done."),
        ],
    )
    ctx = skyre.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None

    with TestClient(api.create_app()) as client:
        # 1. Empty thread inspection
        r_plan_empty = client.get("/threads/empty-t1/plan")
        assert r_plan_empty.status_code == 200
        assert r_plan_empty.json()["has_plan"] is False
        assert r_plan_empty.json()["plan"] is None

        r_changes_empty = client.get("/threads/empty-t1/changes")
        assert r_changes_empty.status_code == 200
        assert r_changes_empty.json()["changes"] == []
        assert r_changes_empty.json()["untracked_exec_tools"] == []
        assert "No files were modified" in r_changes_empty.json()["summary"]

        r_report_empty = client.get("/threads/empty-t1/report")
        assert r_report_empty.status_code == 200
        assert r_report_empty.json()["thread_id"] == "empty-t1"
        assert r_report_empty.json()["report"]

        r_diag_empty = client.get("/threads/empty-t1/diagnostics")
        assert r_diag_empty.status_code == 200
        diag_empty = r_diag_empty.json()
        assert diag_empty["thread"]["has_checkpoint"] is False
        assert diag_empty["thread"]["message_count"] == 0
        assert diag_empty["process"]["workspace_display_name"] == repo.name
        assert str(repo) not in r_diag_empty.text

        r_trace_empty = client.get("/threads/empty-t1/trace")
        assert r_trace_empty.status_code == 200
        assert r_trace_empty.json() == {
            "thread_id": "empty-t1",
            "current_turn_only": True,
            "events": [],
        }

        # 2. Populate Turn 1 (plan + approved file write)
        r_t1 = client.post("/threads/insp-t1/turns", json={"prompt": "Create hello.py"})
        assert r_t1.status_code == 200
        assert r_t1.json()["status"] == "interrupted"

        r_res = client.post(
            "/threads/insp-t1/resume",
            json={"decisions": {"call_write_1": "yes"}},
        )
        assert r_res.status_code == 200
        assert r_res.json()["status"] == "completed"

        r_plan = client.get("/threads/insp-t1/plan")
        assert r_plan.status_code == 200
        plan_body = r_plan.json()
        assert plan_body["has_plan"] is True
        assert plan_body["plan"]["goal"] == "Create greeting module"
        assert "Create greeting module" in plan_body["formatted"]

        r_changes = client.get("/threads/insp-t1/changes")
        assert r_changes.status_code == 200
        changes_body = r_changes.json()
        assert len(changes_body["changes"]) == 1
        assert changes_body["changes"][0]["rel_path"] == "hello.py"
        assert changes_body["changes"][0]["operation"] == "created"
        assert "hello.py" in changes_body["summary"]

        r_report = client.get("/threads/insp-t1/report")
        assert r_report.status_code == 200
        assert "hello.py" in r_report.json()["report"]

        r_diag = client.get("/threads/insp-t1/diagnostics")
        assert r_diag.status_code == 200
        diag_body = r_diag.json()
        assert diag_body["thread"]["has_checkpoint"] is True
        assert diag_body["thread"]["has_task_plan"] is True
        assert diag_body["thread"]["plan_total_steps"] == 1
        assert diag_body["thread"]["message_count"] > 0
        assert str(repo) not in r_diag.text

        # 3. Turn 2 + runtime trace event to verify current_turn_only vs all-turn trace
        r_t2 = client.post("/threads/insp-t1/turns", json={"prompt": "Follow up"})
        assert r_t2.status_code == 200
        assert r_t2.json()["status"] == "completed"

        ctx.runtime_trace_store.record(
            "insp-t1",
            turn_anchor="human-runtime",
            event_type="llm_error",
            outcome="error",
            summary="Synthetic runtime trace note",
            workspace_id=ctx.workspace_id,
        )

        r_trace_cur = client.get("/threads/insp-t1/trace?current_turn_only=true")
        r_trace_all = client.get("/threads/insp-t1/trace?current_turn_only=false")
        assert r_trace_cur.status_code == 200
        assert r_trace_all.status_code == 200
        cur_events = r_trace_cur.json()["events"]
        all_events = r_trace_all.json()["events"]
        assert len(all_events) >= len(cur_events)
        assert any(ev.get("summary") == "Synthetic runtime trace note" for ev in all_events)


def test_api_inspection_endpoints_redaction_and_error_mapping(
    tmp_path: Path, monkeypatch
) -> None:
    from dataclasses import replace

    repo, _bound_model = _setup_api_workspace(
        tmp_path,
        monkeypatch,
        [AIMessage(content="ok")],
    )
    ctx = skyre.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None
    secret_google = "AIzaSySecretGoogleKey1234567890"
    secret_tavily = "tvly-SecretTavilyKey987654321"
    secret_aai = "aai-SecretAssemblyKey555666777"
    redacted_cfg = replace(
        ctx.config,
        google_api_key=secret_google,
        tavily_api_key=secret_tavily,
        assemblyai_api_key=secret_aai,
    )
    monkeypatch.setattr(
        skyre,
        "CURRENT_RUNTIME_CONTEXT",
        skyre.RuntimeContext(
            config=redacted_cfg,
            workdir=ctx.workdir,
            workspace_id=ctx.workspace_id,
            model=ctx.model,
            tools=ctx.tools,
            known_tool_names=ctx.known_tool_names,
            tool_node=ctx.tool_node,
            claude_md=ctx.claude_md,
            memory_md=ctx.memory_md,
            permission_store=ctx.permission_store,
            runtime_trace_store=ctx.runtime_trace_store,
            checkpointer=ctx.checkpointer,
            graph=ctx.graph,
        ),
    )

    ctx.runtime_trace_store.record(
        "red-insp",
        turn_anchor="human-1",
        event_type="llm_error",
        outcome="error",
        summary=f"Leaked {secret_aai}",
        workspace_id=ctx.workspace_id,
    )

    with TestClient(api.create_app()) as client:
        with monkeypatch.context() as mp:
            mp.setattr(
                skyre,
                "get_thread_plan",
                lambda _cfg: {
                    "goal": f"Use {secret_google}",
                    "steps": [{"id": "s1", "title": f"Check {secret_tavily}", "status": "pending"}],
                },
            )
            for path in (
                "/threads/red-insp/plan",
                "/threads/red-insp/changes",
                "/threads/red-insp/report",
                "/threads/red-insp/diagnostics",
                "/threads/red-insp/trace?current_turn_only=false",
            ):
                resp = client.get(path)
                assert resp.status_code == 200
                for secret in (secret_google, secret_tavily, secret_aai):
                    assert secret not in resp.text
                assert str(repo) not in resp.text

        # Invalid thread ID -> 400
        for bad_path in (
            "/threads/%20%20/plan",
            "/threads/%20%20/changes",
            "/threads/%20%20/report",
            "/threads/%20%20/diagnostics",
            "/threads/%20%20/trace",
        ):
            assert client.get(bad_path).status_code == 400

        # WorkspaceIsolationError -> 409
        def _raise_iso(*_a, **_kw):
            raise skyre.WorkspaceIsolationError("workspace mismatch")

        with monkeypatch.context() as mp:
            mp.setattr(skyre, "_assert_active_workspace_config", _raise_iso)
            for iso_path in (
                "/threads/red-insp/plan",
                "/threads/red-insp/changes",
                "/threads/red-insp/report",
                "/threads/red-insp/diagnostics",
                "/threads/red-insp/trace",
            ):
                assert client.get(iso_path).status_code == 409

    # PersistenceError -> 503 (including get_thread_diagnostics)
    pers_dir = tmp_path / "pers"
    pers_dir.mkdir()
    _setup_api_workspace(pers_dir, monkeypatch, [AIMessage(content="ok")])
    active = skyre.CURRENT_RUNTIME_CONTEXT
    assert active is not None

    def _raise_persist(*_a, **_kw):
        raise skyre.PersistenceError("db read failed")

    monkeypatch.setattr(active.graph, "get_state", _raise_persist)
    monkeypatch.setattr(active.checkpointer, "get_tuple", _raise_persist)
    with TestClient(api.create_app()) as client_p:
        for p_path in (
            "/threads/p-t1/plan",
            "/threads/p-t1/changes",
            "/threads/p-t1/report",
            "/threads/p-t1/diagnostics",
            "/threads/p-t1/trace",
        ):
            assert client_p.get(p_path).status_code == 503


@pytest.mark.parametrize(
    "endpoint",
    ["approvals", "plan", "changes", "report", "diagnostics", "trace"],
)
def test_api_inspection_endpoints_per_thread_lock_serialization_and_independence(
    tmp_path: Path, monkeypatch, endpoint: str
) -> None:
    import threading
    from contextlib import contextmanager

    _setup_api_workspace(
        tmp_path,
        monkeypatch,
        [AIMessage(content="ok")],
    )
    ctx = skyre.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None
    orig_invoke = ctx.graph.invoke
    orig_acquire = skyre._THREAD_LOCK_REGISTRY.acquire

    turn_entered = threading.Event()
    turn_release = threading.Event()
    get_waiting = threading.Event()
    get_entered = threading.Event()
    get_finished = threading.Event()
    order_lock = threading.Lock()
    order: list[str] = []
    get_statuses: list[int] = []
    exec_statuses: list[int] = []

    def _controlled_invoke(state, config=None, *args, **kwargs):
        tid = skyre.get_thread_id(config) if config else ""
        if tid == "lock-t1":
            with order_lock:
                order.append("exec_acquired")
            turn_entered.set()
            try:
                assert turn_release.wait(timeout=5.0)
            finally:
                with order_lock:
                    order.append("exec_releasing")
        return orig_invoke(state, config, *args, **kwargs)

    @contextmanager
    def _controlled_acquire(workspace_id, thread_id):
        is_second = (
            thread_id == "lock-t1"
            and turn_entered.is_set()
            and not get_waiting.is_set()
        )
        if is_second:
            get_waiting.set()
        with orig_acquire(workspace_id, thread_id):
            if is_second:
                with order_lock:
                    order.append("get_acquired")
                get_entered.set()
            yield

    monkeypatch.setattr(ctx.graph, "invoke", _controlled_invoke)
    monkeypatch.setattr(skyre._THREAD_LOCK_REGISTRY, "acquire", _controlled_acquire)
    with TestClient(api.create_app()) as client:
        t_exec = None
        t_get = None
        try:
            def _run_exec() -> None:
                resp = client.post(
                    "/threads/lock-t1/turns",
                    json={"prompt": f"hold lock for {endpoint}"},
                )
                exec_statuses.append(resp.status_code)

            def _run_get() -> None:
                resp = client.get(f"/threads/lock-t1/{endpoint}")
                get_statuses.append(resp.status_code)
                with order_lock:
                    order.append("get_completed")
                get_finished.set()

            t_exec = threading.Thread(target=_run_exec)
            t_exec.start()
            assert turn_entered.wait(timeout=5.0)

            # Independent thread is not blocked by lock-t1
            ind_resp = client.get(f"/threads/other-t2/{endpoint}")
            assert ind_resp.status_code == 200

            # Same-thread GET reaches lock acquisition and blocks until lock-t1 releases
            t_get = threading.Thread(target=_run_get)
            t_get.start()
            assert get_waiting.wait(timeout=5.0)
            assert not get_entered.is_set()
            assert not get_finished.is_set()

            turn_release.set()
            assert get_entered.wait(timeout=5.0)
            assert get_finished.wait(timeout=5.0)
        finally:
            turn_release.set()
            for worker in (t_exec, t_get):
                if worker is not None:
                    worker.join(timeout=5.0)
            for label, worker in (("t_exec", t_exec), ("t_get", t_get)):
                if worker is not None:
                    assert not worker.is_alive(), f"{label} did not finish"

        assert exec_statuses == [200]
        assert get_statuses == [200]
        assert order == ["exec_acquired", "exec_releasing", "get_acquired", "get_completed"]


def test_api_clear_thread_functional_idempotency_and_isolation(
    tmp_path: Path, monkeypatch
) -> None:
    repo, _bound_model = _setup_api_workspace(
        tmp_path,
        monkeypatch,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_plan",
                        "args": {"goal": "Write note", "steps": ["Create note.txt"]},
                        "id": "call_clear_plan",
                        "type": "tool_call",
                    },
                    {
                        "name": "write_file",
                        "args": {"file_path": "note.txt", "text": "hello\n"},
                        "id": "call_clear_write",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="Done note."),
            AIMessage(content="Keep thread 2."),
        ],
    )
    ctx = skyre.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None

    with TestClient(api.create_app()) as client:
        r_t1 = client.post("/threads/clear-t1/turns", json={"prompt": "Write note.txt"})
        assert r_t1.status_code == 200
        assert r_t1.json()["status"] == "interrupted"

        r_res = client.post(
            "/threads/clear-t1/resume",
            json={"decisions": {"call_clear_write": "yes"}},
        )
        assert r_res.status_code == 200
        assert r_res.json()["status"] == "completed"

        ctx.permission_store.allow("clear-t1", ("read_file", "{}"), workspace_id=ctx.workspace_id)
        ctx.runtime_trace_store.record(
            "clear-t1",
            turn_anchor="h-clear",
            event_type="llm_error",
            outcome="error",
            summary="err before clear",
            workspace_id=ctx.workspace_id,
        )

        # Populate independent thread keep-t2
        r_t2 = client.post("/threads/keep-t2/turns", json={"prompt": "Keep me"})
        assert r_t2.status_code == 200

        # Clear clear-t1
        r_clr = client.post("/threads/clear-t1/clear")
        assert r_clr.status_code == 200
        clr_body = r_clr.json()
        assert clr_body["ok"] is True
        assert clr_body["thread_id"] == "clear-t1"
        assert "clear-t1" in clr_body["message"]

        # Subsequent inspection reflects cleared state
        assert client.get("/threads/clear-t1/plan").json()["has_plan"] is False
        assert client.get("/threads/clear-t1/approvals").json()["pending_approvals"] == []
        diag = client.get("/threads/clear-t1/diagnostics").json()
        assert diag["thread"]["has_checkpoint"] is False
        assert diag["thread"]["always_approval_count"] == 0
        assert diag["thread"]["runtime_error_events"] == 0
        assert client.get("/threads/clear-t1/trace?current_turn_only=false").json()["events"] == []

        # Other thread & workspace files remain intact
        assert client.get("/threads/keep-t2/diagnostics").json()["thread"]["has_checkpoint"] is True
        assert (repo / "note.txt").read_text(encoding="utf-8") == "hello\n"

        # Idempotent clear on empty/already-cleared thread
        r_clr_again = client.post("/threads/clear-t1/clear")
        assert r_clr_again.status_code == 200
        assert r_clr_again.json()["ok"] is True


def test_api_clear_thread_error_mapping_and_redaction(
    tmp_path: Path, monkeypatch
) -> None:
    from dataclasses import replace

    _setup_api_workspace(tmp_path, monkeypatch, [AIMessage(content="ok")])
    ctx = skyre.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None
    secret = "AIzaSyClearSecretKey1234567890"
    redacted_cfg = replace(ctx.config, google_api_key=secret)
    monkeypatch.setattr(
        skyre,
        "CURRENT_RUNTIME_CONTEXT",
        skyre.RuntimeContext(
            config=redacted_cfg,
            workdir=ctx.workdir,
            workspace_id=ctx.workspace_id,
            model=ctx.model,
            tools=ctx.tools,
            known_tool_names=ctx.known_tool_names,
            tool_node=ctx.tool_node,
            claude_md=ctx.claude_md,
            memory_md=ctx.memory_md,
            permission_store=ctx.permission_store,
            runtime_trace_store=ctx.runtime_trace_store,
            checkpointer=ctx.checkpointer,
            graph=ctx.graph,
        ),
    )

    with TestClient(api.create_app()) as client:
        # 400 for invalid thread ID
        assert client.post("/threads/%20%20/clear").status_code == 400

        # Redaction in ClearThreadResponse.message
        with monkeypatch.context() as mp:
            mp.setattr(
                skyre,
                "clear_thread_service",
                lambda _cfg: skyre.ClearThreadResult(
                    ok=True,
                    thread_id="clr-red",
                    message=f"Cleared {secret}",
                ),
            )
            r_red = client.post("/threads/clr-red/clear")
            assert r_red.status_code == 200
            assert secret not in r_red.text
            assert "[REDACTED]" in r_red.json()["message"]

        # 409 for WorkspaceIsolationError
        with monkeypatch.context() as mp:
            mp.setattr(
                skyre,
                "_assert_active_workspace_config",
                lambda *_a, **_kw: (_ for _ in ()).throw(
                    skyre.WorkspaceIsolationError("workspace mismatch")
                ),
            )
            assert client.post("/threads/clr-red/clear").status_code == 409

        # 503 for PersistenceError with secret redaction
        with monkeypatch.context() as mp:
            mp.setattr(
                skyre.CURRENT_RUNTIME_CONTEXT.checkpointer,  # type: ignore[union-attr]
                "delete_thread",
                lambda _tid: (_ for _ in ()).throw(skyre.PersistenceError(f"db error {secret}")),
            )
            r_503 = client.post("/threads/clr-red/clear")
            assert r_503.status_code == 503
            assert secret not in r_503.text

        # 503 for uninitialized runtime
        with monkeypatch.context() as mp:
            mp.setattr(skyre, "CURRENT_RUNTIME_CONTEXT", None)
            assert client.post("/threads/clr-red/clear").status_code == 503


def test_api_clear_thread_concurrency_and_inspection_serialization(
    tmp_path: Path, monkeypatch
) -> None:
    import threading
    from contextlib import contextmanager

    _setup_api_workspace(tmp_path, monkeypatch, [AIMessage(content="ok")])
    ctx = skyre.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None
    orig_invoke = ctx.graph.invoke
    orig_delete = ctx.checkpointer.delete_thread
    orig_acquire = skyre._THREAD_LOCK_REGISTRY.acquire

    # 1. Clear serializes behind active same-thread execution while different thread runs freely
    turn_entered = threading.Event()
    turn_release = threading.Event()
    clear_waiting = threading.Event()
    clear_entered = threading.Event()
    clear_finished = threading.Event()
    order_lock = threading.Lock()
    order: list[str] = []
    clear_statuses: list[int] = []
    exec_statuses: list[int] = []

    def _controlled_invoke(state, config=None, *args, **kwargs):
        tid = skyre.get_thread_id(config) if config else ""
        if tid == "lock-t1":
            with order_lock:
                order.append("exec_acquired")
            turn_entered.set()
            try:
                assert turn_release.wait(timeout=5.0)
            finally:
                with order_lock:
                    order.append("exec_releasing")
        return orig_invoke(state, config, *args, **kwargs)

    @contextmanager
    def _controlled_acquire_clear(workspace_id, thread_id):
        is_second = (
            thread_id == "lock-t1"
            and turn_entered.is_set()
            and not clear_waiting.is_set()
        )
        if is_second:
            clear_waiting.set()
        with orig_acquire(workspace_id, thread_id):
            if is_second:
                with order_lock:
                    order.append("clear_acquired")
                clear_entered.set()
            yield

    with monkeypatch.context() as mp:
        mp.setattr(ctx.graph, "invoke", _controlled_invoke)
        mp.setattr(skyre._THREAD_LOCK_REGISTRY, "acquire", _controlled_acquire_clear)
        with TestClient(api.create_app()) as client:
            t_exec = None
            t_clear = None
            try:
                def _run_exec() -> None:
                    resp = client.post("/threads/lock-t1/turns", json={"prompt": "hold lock"})
                    exec_statuses.append(resp.status_code)

                def _run_clear() -> None:
                    resp = client.post("/threads/lock-t1/clear")
                    clear_statuses.append(resp.status_code)
                    with order_lock:
                        order.append("clear_completed")
                    clear_finished.set()

                t_exec = threading.Thread(target=_run_exec)
                t_exec.start()
                assert turn_entered.wait(timeout=5.0)

                # Different thread clear is not blocked
                assert client.post("/threads/other-t2/clear").status_code == 200

                # Same-thread clear reaches lock acquisition and blocks until turn releases lock
                t_clear = threading.Thread(target=_run_clear)
                t_clear.start()
                assert clear_waiting.wait(timeout=5.0)
                assert not clear_entered.is_set()
                assert not clear_finished.is_set()

                turn_release.set()
                assert clear_entered.wait(timeout=5.0)
                assert clear_finished.wait(timeout=5.0)
            finally:
                turn_release.set()
                for worker in (t_exec, t_clear):
                    if worker is not None:
                        worker.join(timeout=5.0)
                for label, worker in (("t_exec", t_exec), ("t_clear", t_clear)):
                    if worker is not None:
                        assert not worker.is_alive(), f"{label} did not finish"

            assert exec_statuses == [200]
            assert clear_statuses == [200]
            assert order == ["exec_acquired", "exec_releasing", "clear_acquired", "clear_completed"]

    # 2. Inspection GET waits while same-thread clear holds the per-thread lock
    clr_entered = threading.Event()
    clr_release = threading.Event()
    insp_waiting = threading.Event()
    insp_entered = threading.Event()
    insp_finished = threading.Event()
    insp_order: list[str] = []
    insp_statuses: list[int] = []
    clr2_statuses: list[int] = []

    def _controlled_delete(thread_id: str) -> None:
        if thread_id == "lock-t1":
            with order_lock:
                insp_order.append("clear_entered")
            clr_entered.set()
            try:
                assert clr_release.wait(timeout=5.0)
            finally:
                with order_lock:
                    insp_order.append("clear_releasing")
        return orig_delete(thread_id)

    @contextmanager
    def _controlled_acquire_insp(workspace_id, thread_id):
        is_second = (
            thread_id == "lock-t1"
            and clr_entered.is_set()
            and not insp_waiting.is_set()
        )
        if is_second:
            insp_waiting.set()
        with orig_acquire(workspace_id, thread_id):
            if is_second:
                with order_lock:
                    insp_order.append("plan_acquired")
                insp_entered.set()
            yield

    with monkeypatch.context() as mp:
        mp.setattr(ctx.checkpointer, "delete_thread", _controlled_delete)
        mp.setattr(skyre._THREAD_LOCK_REGISTRY, "acquire", _controlled_acquire_insp)
        with TestClient(api.create_app()) as client:
            t_clr2 = None
            t_insp = None
            try:
                def _run_clr2() -> None:
                    resp = client.post("/threads/lock-t1/clear")
                    clr2_statuses.append(resp.status_code)

                def _run_insp() -> None:
                    resp = client.get("/threads/lock-t1/plan")
                    insp_statuses.append(resp.status_code)
                    with order_lock:
                        insp_order.append("plan_completed")
                    insp_finished.set()

                t_clr2 = threading.Thread(target=_run_clr2)
                t_clr2.start()
                assert clr_entered.wait(timeout=5.0)

                t_insp = threading.Thread(target=_run_insp)
                t_insp.start()
                assert insp_waiting.wait(timeout=5.0)
                assert not insp_entered.is_set()
                assert not insp_finished.is_set()

                clr_release.set()
                assert insp_entered.wait(timeout=5.0)
                assert insp_finished.wait(timeout=5.0)
            finally:
                clr_release.set()
                for worker in (t_clr2, t_insp):
                    if worker is not None:
                        worker.join(timeout=5.0)
                for label, worker in (("t_clr2", t_clr2), ("t_insp", t_insp)):
                    if worker is not None:
                        assert not worker.is_alive(), f"{label} did not finish"

            assert clr2_statuses == [200]
            assert insp_statuses == [200]
            assert insp_order == ["clear_entered", "clear_releasing", "plan_acquired", "plan_completed"]


def test_api_health_and_diagnostics_provider_parity_after_switch(
    tmp_path: Path, monkeypatch
) -> None:
    import langchain.chat_models as lcm

    _setup_api_workspace(tmp_path, monkeypatch, [AIMessage(content="ok")])
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(skyre, "init_chat_model", lambda *_a, **_kw: MagicMock())

    with TestClient(api.create_app(manage_lifecycle=False)) as client:
        h1 = client.get("/health")
        assert h1.status_code == 200
        h1_json = h1.json()
        assert h1_json["provider"] == "gemini"
        assert h1_json["model"] == "google_genai:gemini-3.5-flash-lite"

        d1 = client.get("/threads/parity-t1/diagnostics")
        assert d1.status_code == 200
        d1_proc = d1.json()["process"]
        assert d1_proc["provider"] == "gemini"
        assert d1_proc["model_name"] == "google_genai:gemini-3.5-flash-lite"

        secret = "sk-proj-parity-secret-555"
        skyre.switch_model_service("openai", "gpt-4o", api_key=secret)

        h2 = client.get("/health")
        assert h2.status_code == 200
        h2_json = h2.json()
        assert h2_json["provider"] == "openai"
        assert h2_json["model"] == "gpt-4o"
        assert secret not in h2.text

        d2 = client.get("/threads/parity-t1/diagnostics")
        assert d2.status_code == 200
        d2_proc = d2.json()["process"]
        assert d2_proc["provider"] == "openai"
        assert d2_proc["model_name"] == "gpt-4o"
        assert secret not in d2.text


def test_phase14_2_request_bounds_resume_decision_validation_and_openapi(
    tmp_path: Path, monkeypatch
) -> None:
    _setup_api_workspace(tmp_path, monkeypatch, [AIMessage(content="ok")])

    with TestClient(api.create_app(manage_lifecycle=False)) as client:
        # Length bounds on TurnRequest.prompt and RollbackRequest.file_path
        r_long_prompt = client.post(
            "/threads/val-t1/turns",
            json={"prompt": "a" * (api.MAX_PROMPT_CHARS + 1)},
        )
        assert r_long_prompt.status_code == 422

        r_long_path = client.post(
            "/threads/val-t1/rollback/preview",
            json={"file_path": "a" * (api.MAX_FILE_PATH_CHARS + 1)},
        )
        assert r_long_path.status_code == 422

        # Empty decisions dict and blank decision call IDs rejected
        r_empty_dec = client.post("/threads/val-t1/resume", json={"decisions": {}})
        assert r_empty_dec.status_code == 422

        r_blank_key = client.post(
            "/threads/val-t1/resume",
            json={"decisions": {"   ": "yes"}},
        )
        assert r_blank_key.status_code == 422

        # OpenAPI schema includes ErrorResponse and endpoint metadata
        r_schema = client.get("/openapi.json")
        assert r_schema.status_code == 200
        schema = r_schema.json()
        assert "ErrorResponse" in schema["components"]["schemas"]
        assert any(t["name"] == "inspection" for t in schema.get("tags", []))
        assert schema["paths"]["/health"]["get"]["summary"] == "Check API and runtime health"


def test_phase14_2_provider_model_startup_flags_and_redacted_startup_errors(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    captured: dict[str, object] = {}
    orig_create_app = api.create_app

    def _spy_create_app(*, workdir=None, provider=None, model_name=None, port=None, manage_lifecycle=False):
        captured["workdir"] = workdir
        captured["provider"] = provider
        captured["model_name"] = model_name
        captured["port"] = port
        captured["manage_lifecycle"] = manage_lifecycle
        return orig_create_app(
            workdir=workdir,
            provider=provider,
            model_name=model_name,
            port=port,
            manage_lifecycle=manage_lifecycle,
        )

    monkeypatch.setattr(api, "create_app", _spy_create_app)
    monkeypatch.setattr(api.uvicorn, "run", lambda *_a, **_kw: None)

    rc = api.main(
        ["--workdir", str(tmp_path), "--provider", "openai", "--model", "gpt-4o"]
    )
    assert rc == 0
    assert captured["provider"] == "openai"
    assert captured["model_name"] == "gpt-4o"
    assert captured["manage_lifecycle"] is True

    # Redact secrets if startup raises synchronously
    secret = "sk-proj-StartupSecretValue987654321"

    def _fail_run(*_a, **_kw):
        raise RuntimeError(f"bad auth {secret}")

    monkeypatch.setattr(api.uvicorn, "run", _fail_run)
    rc_err = api.main(["--workdir", str(tmp_path)])
    assert rc_err == 1
    err = capsys.readouterr().err
    assert "Startup error:" in err
    assert secret not in err
    assert "[REDACTED]" in err


def test_phase14_3_progress_endpoint_lifecycle_isolation_and_redaction(
    tmp_path: Path, monkeypatch
) -> None:
    scripted = [
        AIMessage(
            content="",
            tool_calls=[{"id": "c-prog-1", "name": "write_file", "args": {"file_path": "p.txt", "text": "hi"}}],
        ),
        AIMessage(content="Done writing p.txt."),
    ]
    _setup_api_workspace(tmp_path, monkeypatch, scripted)

    with TestClient(api.create_app(manage_lifecycle=False)) as client:
        # 1. Idle before any turn
        r_idle = client.get("/threads/prog-t1/progress")
        assert r_idle.status_code == 200
        assert r_idle.json()["stage"] == "idle"
        assert r_idle.json()["status"] == "idle"

        # 2. Turn pauses for approval -> awaiting_approval
        r_turn = client.post("/threads/prog-t1/turns", json={"prompt": "write p.txt"})
        assert r_turn.status_code == 200
        assert r_turn.json()["status"] == "interrupted"

        r_wait = client.get("/threads/prog-t1/progress")
        assert r_wait.status_code == 200
        w_json = r_wait.json()
        assert w_json["stage"] == "awaiting_approval"
        assert w_json["status"] == "waiting"
        assert w_json["pending_approval_count"] == 1

        # 3. Other thread stays isolated as idle
        r_other = client.get("/threads/prog-t2/progress")
        assert r_other.status_code == 200
        assert r_other.json()["stage"] == "idle"

        # 4. Resume completes -> completed
        r_res = client.post("/threads/prog-t1/resume", json={"decisions": {"c-prog-1": "yes"}})
        assert r_res.status_code == 200
        assert r_res.json()["status"] == "completed"

        r_done = client.get("/threads/prog-t1/progress")
        assert r_done.status_code == 200
        d_json = r_done.json()
        assert d_json["stage"] == "completed"
        assert d_json["status"] == "completed"
        assert d_json["tool_call_count"] >= 1
        assert len(d_json["recent_stages"]) <= 10

        # 5. Error mapping & secret redaction
        secret = "AIzaSyProgressSecretKey9876543210"
        monkeypatch.setattr(
            skyre,
            "get_thread_progress",
            lambda *_a, **_kw: (_ for _ in ()).throw(WorkspaceIsolationError(f"iso {secret}")),
        )
        r_409 = client.get("/threads/prog-t1/progress")
        assert r_409.status_code == 409
        assert secret not in r_409.text


def test_phase14_3_live_progress_nonblocking_during_active_turn(
    tmp_path: Path, monkeypatch
) -> None:
    import threading

    entered_llm = threading.Event()
    release_llm = threading.Event()
    turn_errors: list[Exception] = []
    turn_results: list[tuple[int, dict[str, object]]] = []

    def _blocking_invoke(_msgs, *_a, **_kw):
        entered_llm.set()
        assert release_llm.wait(timeout=5.0), "Timed out waiting for test to release LLM"
        return AIMessage(content="Finished after live progress check.")

    _, bound_model = _setup_api_workspace(tmp_path, monkeypatch, [AIMessage(content="ok")])
    bound_model.invoke.side_effect = _blocking_invoke

    with TestClient(api.create_app(manage_lifecycle=False)) as client:
        def _run_turn() -> None:
            try:
                resp = client.post("/threads/live-t1/turns", json={"prompt": "work"})
                turn_results.append((resp.status_code, resp.json()))
            except Exception as exc:  # noqa: BLE001 - pragma: no cover
                turn_errors.append(exc)

        t = threading.Thread(target=_run_turn, daemon=True)
        t.start()
        try:
            assert entered_llm.wait(timeout=5.0), "LLM never started"

            # Progress endpoint MUST return immediately while turn holds per-thread lock
            r_live = client.get("/threads/live-t1/progress")
            assert r_live.status_code == 200
            live_json = r_live.json()
            assert live_json["stage"] == "model_execution"
            assert live_json["status"] == "active"
            assert live_json["llm_call_count"] >= 1

            # Different thread remains isolated
            r_other = client.get("/threads/live-t2/progress")
            assert r_other.status_code == 200
            assert r_other.json()["stage"] == "idle"
        finally:
            release_llm.set()
            t.join(timeout=5.0)
            assert not t.is_alive(), "Turn thread did not exit cleanly"

        assert not turn_errors
        assert len(turn_results) == 1
        assert turn_results[0][0] == 200
        assert turn_results[0][1]["status"] == "completed"

        r_done = client.get("/threads/live-t1/progress")
        assert r_done.status_code == 200
        assert r_done.json()["stage"] == "completed"
        assert r_done.json()["status"] == "completed"

        # Clear resets live progress back to idle
        r_clr = client.post("/threads/live-t1/clear")
        assert r_clr.status_code == 200
        r_after_clear = client.get("/threads/live-t1/progress")
        assert r_after_clear.status_code == 200
        assert r_after_clear.json()["stage"] == "idle"


def test_phase15_3_host_validation_and_forwarded_header_rejection(
    tmp_path: Path, monkeypatch
) -> None:
    _setup_api_workspace(tmp_path, monkeypatch, [AIMessage(content="ok")])

    # Real network socket (allow_testserver=False) rejects 'testserver'
    assert api._parse_local_host_header("testserver", allow_testserver=False) is None
    assert api._parse_local_host_header("127.0.0.1:8000", expected_port=8000) == ("127.0.0.1", 8000)

    with TestClient(api.create_app(port=8000, manage_lifecycle=False)) as client:
        for good_host in ("127.0.0.1:8000", "localhost:8000", "[::1]:8000"):
            r_ok = client.get("/health", headers={"Host": good_host})
            assert r_ok.status_code == 200

        for bad_host in (
            "evil.com",
            "127.0.0.1.nip.io:8000",
            "evil.localhost:8000",
            "127.0.0.1:9999",
            "127.0.0.1:99999",
            "127.0.0.1/path",
            "user@127.0.0.1:8000",
            "[::1",
        ):
            r_bad = client.get("/health", headers={"Host": bad_host})
            assert r_bad.status_code == 400
            assert "Host" in r_bad.json()["detail"]

        for fwd_hdr in (
            {"Host": "127.0.0.1:8000", "X-Forwarded-Host": "evil.com"},
            {"Host": "127.0.0.1:8000", "Forwarded": "host=evil.com"},
        ):
            r_fwd = client.get("/health", headers=fwd_hdr)
            assert r_fwd.status_code == 400
            assert "forwarded" in r_fwd.json()["detail"].lower()


def test_phase15_3_csrf_origin_and_fetch_metadata_across_all_mutating_routes(
    tmp_path: Path, monkeypatch
) -> None:
    _setup_api_workspace(
        tmp_path,
        monkeypatch,
        [AIMessage(content="ok"), AIMessage(content="ok2")],
    )

    mutating_routes: list[tuple[str, dict[str, object] | None]] = [
        ("/threads/sec-t1/turns", {"prompt": "hello"}),
        ("/threads/sec-t1/resume", {"decisions": {"c1": "yes"}}),
        ("/threads/sec-t1/rollback/preview", {"file_path": "a.py"}),
        ("/threads/sec-t1/rollback/execute", {"file_path": "a.py"}),
        ("/threads/sec-t1/clear", None),
    ]

    with TestClient(api.create_app(port=8000, manage_lifecycle=False)) as client:
        local_headers = {"Host": "127.0.0.1:8000"}

        # Every mutating route rejects cross-origin Origin, Origin: null, cross-port Origin,
        # Sec-Fetch-Site: cross-site, and Sec-Fetch-Site: same-site
        bad_header_sets = [
            {**local_headers, "Origin": "https://evil.com"},
            {**local_headers, "Origin": "null"},
            {**local_headers, "Origin": "http://127.0.0.1:3000"},
            {**local_headers, "Origin": "http://localhost:8000"},
            {**local_headers, "Sec-Fetch-Site": "cross-site"},
            {**local_headers, "Sec-Fetch-Site": "same-site"},
        ]
        for route, payload in mutating_routes:
            for hdrs in bad_header_sets:
                resp = client.post(route, json=payload, headers=hdrs) if payload is not None else client.post(route, headers=hdrs)
                assert resp.status_code == 403, f"Expected 403 on {route} with {hdrs}, got {resp.status_code}"

        # Legitimate same-origin browser request succeeds
        same_origin_hdrs = {
            "Host": "127.0.0.1:8000",
            "Origin": "http://127.0.0.1:8000",
            "Sec-Fetch-Site": "same-origin",
        }
        r_browser = client.post("/threads/sec-t1/turns", json={"prompt": "hi"}, headers=same_origin_hdrs)
        assert r_browser.status_code == 200

        # Legitimate programmatic client without Origin/Sec-Fetch-Site succeeds
        r_prog = client.post("/threads/sec-t1/clear", headers=local_headers)
        assert r_prog.status_code == 200

        # Read-only endpoints work programmatically and reject cross-origin Origin
        assert client.get("/health", headers=local_headers).status_code == 200
        assert client.get("/threads/sec-t1/progress", headers=local_headers).status_code == 200
        assert client.get("/health", headers={**local_headers, "Origin": "https://evil.com"}).status_code == 403
