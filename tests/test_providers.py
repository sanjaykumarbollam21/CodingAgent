from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import langchain.chat_models as lcm
import pytest

from agent.providers import (
    OPENROUTER_BASE_URL,
    create_chat_model,
    normalize_provider,
    resolve_provider_and_model,
    validate_provider_api_key,
)


def test_provider_normalization_and_model_resolution() -> None:
    assert normalize_provider(None) == "gemini"
    assert normalize_provider("google_genai") == "gemini"
    assert normalize_provider("OpenRouter") == "openrouter"
    assert normalize_provider("claude") == "anthropic"

    assert resolve_provider_and_model(None, None) == ("gemini", "google_genai:gemini-3.5-flash-lite")
    assert resolve_provider_and_model(None, "openai:gpt-4o") == ("openai", "openai:gpt-4o")
    assert resolve_provider_and_model("openrouter", "anthropic/claude-3.5-sonnet") == (
        "openrouter",
        "anthropic/claude-3.5-sonnet",
    )

    with pytest.raises(ValueError, match="Unsupported provider"):
        normalize_provider("bogus")

    # Mismatched explicit provider vs prefixed model must be rejected
    with pytest.raises(ValueError, match="conflicts with selected provider"):
        resolve_provider_and_model("openai", "google_genai:gemini-3.5-flash-lite")
    with pytest.raises(ValueError, match="conflicts with selected provider"):
        resolve_provider_and_model("gemini", "openai:gpt-4o")

    # Matching explicit prefix and unprefixed model names remain valid
    assert resolve_provider_and_model("openai", "openai:gpt-4o") == ("openai", "openai:gpt-4o")
    assert resolve_provider_and_model("openai", "gpt-4o") == ("openai", "gpt-4o")


def test_create_chat_model_dispatches_all_providers(monkeypatch) -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    fake_model = MagicMock()

    def _fake_init(*args, **kwargs):
        calls.append((args, kwargs))
        return fake_model

    monkeypatch.setattr(lcm, "init_chat_model", _fake_init)

    assert create_chat_model("gemini", None, "AIzaSyTest123456789012345") is fake_model
    assert calls[-1] == (
        ("google_genai:gemini-3.5-flash-lite",),
        {"api_key": "AIzaSyTest123456789012345", "timeout": 60.0, "max_retries": 0},
    )

    assert create_chat_model("openai", "gpt-4o", "sk-openai-123") is fake_model
    assert calls[-1] == (
        ("gpt-4o",),
        {
            "model_provider": "openai",
            "api_key": "sk-openai-123",
            "request_timeout": 60.0,
            "max_retries": 0,
        },
    )

    assert create_chat_model("openrouter", "meta-llama/llama-3.3-70b-instruct:free", "sk-or-123") is fake_model
    assert calls[-1] == (
        ("meta-llama/llama-3.3-70b-instruct:free",),
        {
            "model_provider": "openai",
            "api_key": "sk-or-123",
            "base_url": OPENROUTER_BASE_URL,
            "request_timeout": 60.0,
            "max_retries": 0,
            "max_tokens": 8192,
        },
    )

    assert create_chat_model("anthropic", "claude-3-5-sonnet-latest", "sk-ant-123") is fake_model
    assert calls[-1] == (
        ("claude-3-5-sonnet-latest",),
        {
            "model_provider": "anthropic",
            "api_key": "sk-ant-123",
            "default_request_timeout": 60.0,
            "max_retries": 0,
        },
    )

    with pytest.raises(ValueError, match="timeout_seconds"):
        create_chat_model("gemini", None, "AIzaSyTest123456789012345", timeout_seconds=0)
    with pytest.raises(ValueError, match="max_retries"):
        create_chat_model("gemini", None, "AIzaSyTest123456789012345", max_retries=-1)

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY is missing"):
        validate_provider_api_key("anthropic", "   ")


def test_dynamic_secret_redaction_covers_late_provider_keys(tmp_path: Path, monkeypatch) -> None:
    import skyre as agent

    repo = tmp_path / "dyn_red_repo"
    repo.mkdir()
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyInitGeminiKey1234567890")
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(agent, "init_chat_model", lambda *_a, **_kw: MagicMock())
    agent.configure_workspace(repo)
    ctx = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None

    late_or_key = "or_custom_nonpattern_secret_99887766"
    late_ant_key = "ant_custom_nonpattern_secret_55443322"
    updated_cfg = replace(
        ctx.config,
        openrouter_api_key=late_or_key,
        anthropic_api_key=late_ant_key,
    )
    monkeypatch.setattr(
        agent,
        "CURRENT_RUNTIME_CONTEXT",
        replace(ctx, config=updated_cfg),
    )

    redacted = agent._redact_secret_text(f"keys: {late_or_key} and {late_ant_key}")
    assert late_or_key not in redacted
    assert late_ant_key not in redacted
    assert redacted == "keys: [REDACTED] and [REDACTED]"

    # save_memory tool also dynamically rejects late keys
    mem_res = agent.save_memory.invoke({"note": f"remember {late_or_key}"})
    assert "secret or credential" in mem_res


def test_real_provider_models_construct_and_bind_tools_offline(
    tmp_path: Path, monkeypatch
) -> None:
    from langchain_anthropic import ChatAnthropic
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_openai import ChatOpenAI

    import skyre as agent

    repo = tmp_path / "bind_tools_repo"
    repo.mkdir()
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyBindToolsGeminiKey123456")
    with monkeypatch.context() as mp:
        mp.setattr(lcm, "init_chat_model", lambda *_a, **_kw: MagicMock())
        mp.setattr(agent, "init_chat_model", lambda *_a, **_kw: MagicMock())
        agent.configure_workspace(repo)
    assert agent.TOOLS

    gemini_model = create_chat_model("gemini", None, "AIzaSyBindToolsGeminiKey123456")
    assert isinstance(gemini_model, ChatGoogleGenerativeAI)
    assert gemini_model.timeout == 60.0
    assert gemini_model.max_retries == 0
    assert gemini_model.bind_tools(agent.TOOLS) is not None

    openai_model = create_chat_model("openai", "gpt-4o-mini", "sk-openai-offline-123456")
    assert isinstance(openai_model, ChatOpenAI)
    assert openai_model.request_timeout == 60.0
    assert openai_model.max_retries == 0
    assert openai_model.bind_tools(agent.TOOLS) is not None

    or_model = create_chat_model(
        "openrouter",
        "meta-llama/llama-3.3-70b-instruct:free",
        "sk-or-v1-offline-123456",
    )
    assert isinstance(or_model, ChatOpenAI)
    assert or_model.model_name == "meta-llama/llama-3.3-70b-instruct:free"
    assert or_model.openai_api_base == OPENROUTER_BASE_URL
    assert or_model.request_timeout == 60.0
    assert or_model.max_retries == 0
    assert or_model.bind_tools(agent.TOOLS) is not None

    anth_model = create_chat_model(
        "anthropic",
        "claude-3-5-sonnet-latest",
        "sk-ant-offline-123456",
    )
    assert isinstance(anth_model, ChatAnthropic)
    assert anth_model.default_request_timeout == 60.0
    assert anth_model.max_retries == 0
    assert anth_model.bind_tools(agent.TOOLS) is not None


def test_missing_credentials_and_auth_error_redaction(
    tmp_path: Path, monkeypatch
) -> None:
    import skyre as agent

    for prov, expected_env in (
        ("gemini", "GOOGLE_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
        ("openrouter", "OPENROUTER_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
    ):
        with pytest.raises(ValueError, match=expected_env):
            create_chat_model(prov, None, "")

    repo = tmp_path / "auth_err_repo"
    repo.mkdir()
    secret = "sk-openai-auth-fail-secret-987654"
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyGeminiKey1234567890")
    monkeypatch.setenv("OPENAI_API_KEY", secret)

    fake_model = MagicMock()
    fake_model.bind_tools.return_value = fake_model
    fake_model.invoke.side_effect = RuntimeError(f"401 Unauthorized: invalid key {secret}")
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)
    monkeypatch.setattr(agent, "init_chat_model", lambda *_a, **_kw: fake_model)

    agent.configure_workspace(repo)
    monkeypatch.setattr(agent, "model", fake_model)
    ctx = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None
    monkeypatch.setattr(
        agent,
        "CURRENT_RUNTIME_CONTEXT",
        replace(ctx, config=replace(ctx.config, provider="openai", openai_api_key=secret)),
    )

    cfg = agent.build_run_config(thread_id="auth-err-t1")
    res = agent.run_turn_service("hello", cfg)
    assert res.status == "error"
    assert res.error is not None
    assert secret not in res.error
    redacted_auth = agent._redact_secret_text(f"401 Unauthorized: invalid key {secret}")
    assert secret not in redacted_auth
    assert "[REDACTED]" in redacted_auth


def test_cli_startup_provider_and_model_options(tmp_path: Path, monkeypatch) -> None:
    import config as cfg_mod
    import skyre as agent

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo = tmp_path / "cli_opts_repo"
    repo.mkdir()

    # 1. Defaults & 2-tuple parse_cli_args backward compatibility
    opts_default = agent.parse_cli_options([])
    assert opts_default.workdir is None
    assert opts_default.provider is None
    assert opts_default.model is None
    wd, tid = agent.parse_cli_args(["--workdir", str(repo), "--thread", "cli-t1"])
    assert wd == repo.resolve()
    assert tid == "cli-t1"

    # 2. Explicit --provider and --model parsing
    opts_exp = agent.parse_cli_options(
        ["--workdir", str(repo), "--thread", "cli-t2", "--provider", "openai", "--model", "gpt-4o"]
    )
    assert opts_exp.workdir == repo.resolve()
    assert opts_exp.thread_id == "cli-t2"
    assert opts_exp.provider == "openai"
    assert opts_exp.model == "gpt-4o"

    # 3. Invalid provider & conflicting prefix rejected via parser.error (SystemExit)
    with pytest.raises(SystemExit):
        agent.parse_cli_options(["--provider", "bogus"])
    with pytest.raises(SystemExit):
        agent.parse_cli_options(["--provider", "openai", "--model", "google_genai:gemini-3.5-flash-lite"])

    # 4. main() propagates --provider/--model into CONFIG without requiring GOOGLE_API_KEY
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(agent, "init_chat_model", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(agent, "chat", lambda **_kw: None)
    for k in ("GOOGLE_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "SKYRE_PROVIDER", "SKYRE_MODEL"):
        monkeypatch.delenv(k, raising=False)

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-cli-test-123456")
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    rc_or = agent.main(
        [
            "--workdir",
            str(repo),
            "--thread",
            "cli-or",
            "--provider",
            "openrouter",
            "--model",
            "meta-llama/llama-3.3-70b-instruct:free",
        ]
    )
    assert rc_or == 0
    assert agent.CONFIG is not None
    assert agent.CONFIG.provider == "openrouter"
    assert agent.CONFIG.model_name == "meta-llama/llama-3.3-70b-instruct:free"

    # 5. Omitting --provider/--model preserves SKYRE_PROVIDER/SKYRE_MODEL env config
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("SKYRE_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-cli-test-123456")
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    rc_env = agent.main(["--workdir", str(repo), "--thread", "cli-ant"])
    assert rc_env == 0
    assert agent.CONFIG is not None
    assert agent.CONFIG.provider == "anthropic"

    # 6. Gemini remains default when neither CLI options nor SKYRE_PROVIDER are set
    monkeypatch.delenv("SKYRE_PROVIDER", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyCliDefaultGeminiKey123456")
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    rc_gem = agent.main(["--workdir", str(repo), "--thread", "cli-gem"])
    assert rc_gem == 0
    assert agent.CONFIG is not None
    assert agent.CONFIG.provider == "gemini"
    assert agent.CONFIG.model_name == "google_genai:gemini-3.5-flash-lite"


def test_switch_model_service_across_all_providers_preserves_state_and_temp_keys(
    tmp_path: Path, monkeypatch
) -> None:
    from langchain_core.messages import AIMessage

    import config as cfg_mod
    import skyre as agent

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo = tmp_path / "switch_repo"
    repo.mkdir()
    (repo / "keep.txt").write_text("keep\n", encoding="utf-8")

    for k in (
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "SKYRE_PROVIDER",
        "SKYRE_MODEL",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSySwitchGeminiKey123456")

    created_models: dict[str, MagicMock] = {}

    def _fake_init(model_arg, **kwargs):
        m = MagicMock(name=f"model:{model_arg}")
        m.bind_tools.return_value = m
        m.invoke.return_value = AIMessage(content="ok")
        created_models[f"{kwargs.get('model_provider', 'gemini')}:{model_arg}"] = m
        return m

    monkeypatch.setattr(lcm, "init_chat_model", _fake_init)
    monkeypatch.setattr(agent, "init_chat_model", _fake_init)
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo)

    ctx0 = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx0 is not None
    orig_checkpointer = ctx0.checkpointer

    cfg = agent.build_run_config(thread_id="sw-t1")
    assert agent.run_turn_service("t1", cfg).status == "completed"
    assert agent.run_turn_service("t2", cfg).status == "completed"
    ctx0.permission_store.allow("sw-t1", ("read_file", "{}"), workspace_id=ctx0.workspace_id)
    ctx0.runtime_trace_store.record(
        "sw-t1",
        turn_anchor="h1",
        event_type="llm_error",
        outcome="error",
        summary="trace 1",
        workspace_id=ctx0.workspace_id,
    )

    temp_openai = "temp_openai_nonpattern_secret_1122"
    temp_or = "temp_openrouter_nonpattern_secret_3344"
    temp_anth = "temp_anthropic_nonpattern_secret_5566"

    r1 = agent.switch_model_service("openai", "gpt-4o", api_key=temp_openai)
    assert r1.ok is True and r1.provider == "openai" and r1.previous_provider == "gemini"
    assert agent.CONFIG is not None and agent.CONFIG.provider == "openai"

    r2 = agent.switch_model_service(
        "openrouter", "meta-llama/llama-3.3-70b-instruct:free", api_key=temp_or
    )
    assert r2.ok is True and r2.provider == "openrouter" and r2.previous_provider == "openai"

    r3 = agent.switch_model_service("anthropic", "claude-3-5-sonnet-latest", api_key=temp_anth)
    assert r3.ok is True and r3.provider == "anthropic" and r3.previous_provider == "openrouter"

    r4 = agent.switch_model_service("gemini")
    assert r4.ok is True and r4.provider == "gemini" and r4.previous_provider == "anthropic"
    assert agent.CONFIG.model_name == "google_genai:gemini-3.5-flash-lite"

    ctx_after = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx_after is not None
    assert ctx_after.checkpointer is orig_checkpointer
    assert getattr(ctx_after.checkpointer, "_closed", False) is False
    diag = agent.get_thread_diagnostics(cfg)
    assert diag.thread.has_checkpoint is True
    assert diag.thread.always_approval_count == 1
    assert diag.thread.runtime_error_events == 1
    assert (repo / "keep.txt").read_text(encoding="utf-8") == "keep\n"
    assert not (repo / ".env").exists()

    # Temporary keys remain redacted in memory and were not persisted to env
    for secret in (temp_openai, temp_or, temp_anth):
        assert secret not in agent._redact_secret_text(f"leaked {secret}")


def test_switch_model_service_validation_and_failed_construction_leaves_runtime_untouched(
    tmp_path: Path, monkeypatch
) -> None:
    import config as cfg_mod
    import skyre as agent

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo = tmp_path / "switch_fail_repo"
    repo.mkdir()
    for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSySwitchFailGeminiKey123456")

    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(agent, "init_chat_model", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo)

    orig_cfg = agent.CONFIG
    orig_model = agent.model
    orig_ctx = agent.CURRENT_RUNTIME_CONTEXT

    with pytest.raises(ValueError, match="OPENAI_API_KEY is missing"):
        agent.switch_model_service("openai")
    with pytest.raises(ValueError, match="Unsupported provider"):
        agent.switch_model_service("bogus")
    with pytest.raises(ValueError, match="conflicts with selected provider"):
        agent.switch_model_service("openai", "google_genai:gemini-3.5-flash-lite", api_key="sk-123")

    def _boom_init(*_a, **_kw):
        raise RuntimeError("provider init exploded")

    monkeypatch.setattr(agent, "init_chat_model", _boom_init)
    with pytest.raises(RuntimeError, match="provider init exploded"):
        agent.switch_model_service("openai", "gpt-4o", api_key="sk-temp-123")

    assert agent.CONFIG is orig_cfg
    assert agent.model is orig_model
    assert agent.CURRENT_RUNTIME_CONTEXT is orig_ctx


def test_switch_model_service_pending_operations_multiple_checkpoints_and_fail_closed(
    tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage

    import config as cfg_mod
    import skyre as agent
    from agent.persistence import PersistenceError

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo = tmp_path / "switch_guard_repo"
    repo.mkdir()
    (repo / "a.py").write_text("v = 1\n", encoding="utf-8")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSySwitchGuardKey123456")

    fake_model = MagicMock()
    fake_model.bind_tools.return_value = fake_model
    fake_model.invoke.side_effect = [
        AIMessage(content="ok 1"),
        AIMessage(content="ok 2"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "sw_c1",
                    "name": "edit_file",
                    "args": {"file_path": "a.py", "old_text": "v = 1", "new_text": "v = 2"},
                }
            ],
        ),
    ]
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)
    monkeypatch.setattr(agent, "init_chat_model", lambda *_a, **_kw: fake_model)
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo)
    ctx = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None

    # 1. Multiple checkpoints for one thread are inspected once per distinct thread
    cfg_multi = agent.build_run_config(thread_id="sw-multi")
    assert agent.run_turn_service("m1", cfg_multi).status == "completed"
    assert agent.run_turn_service("m2", cfg_multi).status == "completed"

    orig_get_state = ctx.graph.get_state
    inspected_threads: list[str | None] = []

    def _counting_get_state(config, *args, **kwargs):
        inspected_threads.append(agent.get_thread_id(config))
        return orig_get_state(config, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(ctx.graph, "get_state", _counting_get_state)
        res = agent.switch_model_service("openai", "gpt-4o", api_key="sk-ok-123")
        assert res.ok is True
        assert inspected_threads.count("sw-multi") == 1

    # 2. Pending HITL interrupt blocks switching
    cfg_int = agent.build_run_config(thread_id="sw-int")
    assert agent.run_turn_service("edit a", cfg_int).status == "interrupted"
    with pytest.raises(RuntimeError, match="pending approval or interrupted operation"):
        agent.switch_model_service("gemini")

    # Clear the interrupt so we can test non-empty snapshot.next independently
    agent.clear_thread_service(cfg_int)

    # 3. Non-empty snapshot.next (even non-tools/non-human_review node) blocks switching
    with monkeypatch.context() as mp:
        mp.setattr(
            ctx.graph,
            "get_state",
            lambda *_a, **_kw: SimpleNamespace(tasks=(), next=("custom_pending_node",)),
        )
        with pytest.raises(RuntimeError, match="pending approval or interrupted operation"):
            agent.switch_model_service("gemini")

    # 4. Checkpoint enumeration failure fails closed with PersistenceError
    with monkeypatch.context() as mp:
        mp.setattr(ctx.checkpointer, "list", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("io fail")))
        with pytest.raises(PersistenceError, match="Failed to inspect workspace threads"):
            agent.switch_model_service("gemini")

    # 5. State inspection failure fails closed with PersistenceError
    with monkeypatch.context() as mp:
        mp.setattr(ctx.graph, "get_state", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("state fail")))
        with pytest.raises(PersistenceError, match="Failed to inspect thread"):
            agent.switch_model_service("gemini")


def test_switch_model_service_waits_for_active_turn_lifecycle_gate(
    tmp_path: Path, monkeypatch
) -> None:
    import threading

    from langchain_core.messages import AIMessage

    import config as cfg_mod
    import skyre as agent

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo = tmp_path / "switch_conc_repo"
    repo.mkdir()
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSySwitchConcKey123456")

    fake_model = MagicMock()
    fake_model.bind_tools.return_value = fake_model
    fake_model.invoke.return_value = AIMessage(content="ok")
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)
    monkeypatch.setattr(agent, "init_chat_model", lambda *_a, **_kw: fake_model)
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo)
    ctx = agent.CURRENT_RUNTIME_CONTEXT
    assert ctx is not None

    orig_invoke = ctx.graph.invoke
    turn_entered = threading.Event()
    turn_release = threading.Event()
    switch_done = threading.Event()
    order_lock = threading.Lock()
    order: list[str] = []

    def _slow_invoke(state, config=None, *args, **kwargs):
        with order_lock:
            order.append("turn_entered")
        turn_entered.set()
        try:
            assert turn_release.wait(timeout=5.0)
        finally:
            with order_lock:
                order.append("turn_releasing")
        return orig_invoke(state, config, *args, **kwargs)

    monkeypatch.setattr(ctx.graph, "invoke", _slow_invoke)
    cfg = agent.build_run_config(thread_id="conc-sw-1")
    t_turn = None
    t_switch = None
    switch_results: list[agent.ModelSwitchResult] = []
    try:
        t_turn = threading.Thread(target=lambda: agent.run_turn_service("hold gate", cfg))
        t_turn.start()
        assert turn_entered.wait(timeout=5.0)

        def _do_switch() -> None:
            res = agent.switch_model_service("openai", "gpt-4o", api_key="sk-conc-123")
            switch_results.append(res)
            with order_lock:
                order.append("switch_completed")
            switch_done.set()

        t_switch = threading.Thread(target=_do_switch)
        t_switch.start()

        # Wait until switch thread is actually queued as a waiting writer on the lifecycle gate
        deadline = 5.0
        import time

        start_t = time.monotonic()
        while time.monotonic() - start_t < deadline:
            if agent._RUNTIME_LIFECYCLE_GATE._waiting_writers > 0:
                break
            time.sleep(0.01)
        assert agent._RUNTIME_LIFECYCLE_GATE._waiting_writers > 0
        assert not switch_done.is_set()

        turn_release.set()
        assert switch_done.wait(timeout=5.0)
    finally:
        turn_release.set()
        for worker in (t_turn, t_switch):
            if worker is not None:
                worker.join(timeout=5.0)
        for label, worker in (("t_turn", t_turn), ("t_switch", t_switch)):
            if worker is not None:
                assert not worker.is_alive(), f"{label} did not finish"

    assert len(switch_results) == 1 and switch_results[0].provider == "openai"
    assert order == ["turn_entered", "turn_releasing", "switch_completed"]


def test_configure_workspace_and_switch_model_service_race_consistency(
    tmp_path: Path, monkeypatch
) -> None:
    import threading
    import time

    import config as cfg_mod
    import skyre as agent

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo_a = tmp_path / "race_a"
    repo_b = tmp_path / "race_b"
    repo_a.mkdir()
    repo_b.mkdir()
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyRaceGeminiKey123456")

    gemini_model = MagicMock(name="gemini_model")
    openai_model = MagicMock(name="openai_model")
    switch_entered = threading.Event()
    switch_release = threading.Event()
    cfg_done = threading.Event()

    def _controlled_init(model_arg, **kwargs):
        if kwargs.get("model_provider") == "openai":
            switch_entered.set()
            assert switch_release.wait(timeout=5.0)
            return openai_model
        return gemini_model

    monkeypatch.setattr(lcm, "init_chat_model", _controlled_init)
    monkeypatch.setattr(agent, "init_chat_model", _controlled_init)
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo_a)

    t_switch = None
    t_cfg = None
    try:
        t_switch = threading.Thread(
            target=lambda: agent.switch_model_service("openai", "gpt-4o", api_key="sk-race-123")
        )
        t_switch.start()
        assert switch_entered.wait(timeout=5.0)

        def _do_cfg() -> None:
            agent.configure_workspace(repo_b)
            cfg_done.set()

        t_cfg = threading.Thread(target=_do_cfg)
        t_cfg.start()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if agent._RUNTIME_LIFECYCLE_GATE._waiting_writers > 0:
                break
            time.sleep(0.01)
        assert agent._RUNTIME_LIFECYCLE_GATE._waiting_writers > 0
        assert not cfg_done.is_set()

        switch_release.set()
        assert cfg_done.wait(timeout=5.0)
    finally:
        switch_release.set()
        for worker in (t_switch, t_cfg):
            if worker is not None:
                worker.join(timeout=5.0)
        for label, worker in (("t_switch", t_switch), ("t_cfg", t_cfg)):
            if worker is not None:
                assert not worker.is_alive(), f"{label} did not finish"

    assert agent.CONFIG is not None
    assert agent.CONFIG.provider == "openai"
    assert agent.CONFIG.model_name == "gpt-4o"
    assert agent.CONFIG.workdir == repo_b.resolve()
    assert agent.model is openai_model
    assert agent.CURRENT_RUNTIME_CONTEXT is not None
    assert agent.CURRENT_RUNTIME_CONTEXT.config == agent.CONFIG
    assert agent.CURRENT_RUNTIME_CONTEXT.model is openai_model


def test_switch_model_service_rejects_stale_runtime_context(
    tmp_path: Path, monkeypatch
) -> None:
    import config as cfg_mod
    import skyre as agent
    from agent.persistence import WorkspaceIsolationError

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo_a = tmp_path / "stale_a"
    repo_b = tmp_path / "stale_b"
    repo_a.mkdir()
    repo_b.mkdir()
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyStaleGeminiKey123456")

    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(agent, "init_chat_model", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)

    agent.configure_workspace(repo_a)
    stale_ctx = agent.CURRENT_RUNTIME_CONTEXT
    assert stale_ctx is not None

    agent.configure_workspace(repo_b)
    active_cfg = agent.CONFIG
    active_model = agent.model
    active_ctx = agent.CURRENT_RUNTIME_CONTEXT

    with pytest.raises(WorkspaceIsolationError):
        agent.switch_model_service(
            "openai",
            "gpt-4o",
            api_key="sk-stale-123",
            runtime_context=stale_ctx,
        )

    assert agent.CONFIG is active_cfg
    assert agent.model is active_model
    assert agent.CURRENT_RUNTIME_CONTEXT is active_ctx


def test_cli_provider_and_model_commands_switching_prompts_and_preservation(
    tmp_path: Path, monkeypatch
) -> None:
    from rich.console import Console

    import config as cfg_mod
    import skyre as agent

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo = tmp_path / "cli_provider_repo"
    repo.mkdir()
    (repo / ".env").write_text("GOOGLE_API_KEY=AIzaSyEnvGeminiKey123456\n", encoding="utf-8")

    for k in (
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "SKYRE_PROVIDER",
        "SKYRE_MODEL",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyEnvGeminiKey123456")
    # Pre-configure Anthropic key in env to verify existing credentials avoid prompting
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-env-configured-123456")

    created_calls: list[tuple[str, dict[str, object]]] = []

    def _fake_init(model_arg, **kwargs):
        created_calls.append((model_arg, dict(kwargs)))
        m = MagicMock()
        m.bind_tools.return_value = m
        return m

    monkeypatch.setattr(lcm, "init_chat_model", _fake_init)
    monkeypatch.setattr(agent, "init_chat_model", _fake_init)
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo, load_env_file=False)

    test_console = Console(record=True, width=120)
    monkeypatch.setattr(agent, "console", test_console)

    prompt_calls: list[tuple[str, bool]] = []
    temp_openai_key = "sk-proj-temp-openai-secret-999"
    temp_openrouter_key = "sk-or-v1-temp-openrouter-secret-888"
    secret_responses = iter([temp_openai_key, temp_openrouter_key])

    def _fake_prompt_ask(prompt_text: str, *, password: bool = False, console=None, **_kw):
        prompt_calls.append((prompt_text, password))
        assert password is True
        return next(secret_responses)

    monkeypatch.setattr(agent.Prompt, "ask", _fake_prompt_ask)

    inputs = iter(
        [
            "/help",
            "/provider",
            "/provider openai",
            "/model gpt-4o",
            "/provider openrouter meta-llama/llama-3.3-70b-instruct:free",
            "/provider anthropic",
            "/provider gemini",
            "/status",
            "/exit",
        ]
    )
    monkeypatch.setattr(test_console, "input", lambda _prompt="": next(inputs))

    agent.chat(thread_id="cli-prov-t1")

    output = test_console.export_text()
    # 1. /help and /provider output
    assert "/provider" in output
    assert "/model" in output
    assert "Active provider: gemini" in output
    assert "google_genai:gemini-3.5-flash-lite" in output

    # 2. Masked prompts only for missing credentials (openai, openrouter), NOT anthropic or gemini
    assert len(prompt_calls) == 2
    assert "OPENAI_API_KEY" in prompt_calls[0][0]
    assert "OPENROUTER_API_KEY" in prompt_calls[1][0]
    assert all(pwd is True for _, pwd in prompt_calls)

    # 3. Temporary keys never displayed in CLI output or written to .env
    assert temp_openai_key not in output
    assert temp_openrouter_key not in output
    env_text = (repo / ".env").read_text(encoding="utf-8")
    assert temp_openai_key not in env_text
    assert temp_openrouter_key not in env_text

    # 4. Verify all four providers & /model switches occurred via switch_model_service
    assert any(m == "gpt-4o-mini" and kw.get("model_provider") == "openai" for m, kw in created_calls)
    assert any(m == "gpt-4o" and kw.get("model_provider") == "openai" for m, kw in created_calls)
    assert any(
        m == "meta-llama/llama-3.3-70b-instruct:free"
        and kw.get("base_url") == "https://openrouter.ai/api/v1"
        for m, kw in created_calls
    )
    assert any(
        m == "claude-3-5-sonnet-latest" and kw.get("model_provider") == "anthropic"
        for m, kw in created_calls
    )
    assert agent.CONFIG is not None
    assert agent.CONFIG.provider == "gemini"
    assert agent.CONFIG.model_name == "google_genai:gemini-3.5-flash-lite"


def test_cli_provider_error_handling_cancellation_and_pending_approvals(
    tmp_path: Path, monkeypatch
) -> None:
    from langchain_core.messages import AIMessage
    from rich.console import Console

    import config as cfg_mod
    import skyre as agent

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo = tmp_path / "cli_provider_err_repo"
    repo.mkdir()

    for k in (
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "SKYRE_PROVIDER",
        "SKYRE_MODEL",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyErrGeminiKey123456")

    auth_secret = "sk-proj-bad-auth-secret-777"

    def _fake_init(model_arg, **kwargs):
        if kwargs.get("api_key") == auth_secret:
            raise RuntimeError(f"401 Unauthorized for key {auth_secret}")
        m = MagicMock()
        m.bind_tools.return_value = m
        return m

    monkeypatch.setattr(lcm, "init_chat_model", _fake_init)
    monkeypatch.setattr(agent, "init_chat_model", _fake_init)
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo)

    test_console = Console(record=True, width=120)
    monkeypatch.setattr(agent, "console", test_console)

    # Sequence of Prompt.ask outcomes: empty, KeyboardInterrupt, bad auth key
    prompt_outcomes: list[object] = ["   ", KeyboardInterrupt(), auth_secret]

    def _fake_prompt_ask(*_args, **_kwargs):
        outcome = prompt_outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(agent.Prompt, "ask", _fake_prompt_ask)

    # 1. Invalid commands, missing /model arg, empty key, cancellation, and auth error
    agent.handle_model_command("", active_thread_id="cli-err-t1")
    agent.handle_provider_command("bogus_provider", active_thread_id="cli-err-t1")
    agent.handle_provider_command("openai google_genai:gemini-3.5-flash-lite", active_thread_id="cli-err-t1")
    agent.handle_provider_command("openai", active_thread_id="cli-err-t1")  # empty key
    agent.handle_provider_command("openai", active_thread_id="cli-err-t1")  # KeyboardInterrupt
    agent.handle_provider_command("openai", active_thread_id="cli-err-t1")  # auth error

    assert agent.CONFIG is not None
    assert agent.CONFIG.provider == "gemini"
    assert agent.CONFIG.model_name == "google_genai:gemini-3.5-flash-lite"

    out_1 = test_console.export_text()
    assert "Usage: /model <model>" in out_1
    assert "Unsupported provider" in out_1
    assert "conflicts with selected provider" in out_1
    assert "Empty API key; provider switch cancelled." in out_1
    assert "Provider switch cancelled." in out_1
    assert auth_secret not in out_1
    assert "[REDACTED]" in out_1

    # 2. Pending approval on active thread blocks /provider switch
    bound_model = agent.model.bind_tools.return_value
    bound_model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {"name": "write_file", "args": {"path": "blocked.txt", "content": "x"}, "id": "c_pend"}
        ],
    )
    cfg = agent.build_run_config(thread_id="cli-err-t1")
    pending_res = agent.run_turn_service("create blocked.txt", cfg)
    assert pending_res.status == "interrupted"
    assert pending_res.pending_approvals

    from dataclasses import replace

    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-valid-env-123456")
    # Re-read env into config without clearing checkpoint
    agent.CONFIG = cfg_mod.load_config(repo)
    assert agent.CURRENT_RUNTIME_CONTEXT is not None
    agent.CURRENT_RUNTIME_CONTEXT = replace(
        agent.CURRENT_RUNTIME_CONTEXT,
        config=agent.CONFIG,
    )

    agent.handle_provider_command("openai", active_thread_id="cli-err-t1")
    out_2 = test_console.export_text()
    assert "pending approval" in out_2.lower()
    assert agent.CONFIG.provider == "gemini"


def test_cli_provider_prompt_toctou_fails_closed_on_workspace_or_provider_change(
    tmp_path: Path, monkeypatch
) -> None:
    import threading

    from rich.console import Console

    import config as cfg_mod
    import skyre as agent

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo_a = tmp_path / "toctou_repo_a"
    repo_b = tmp_path / "toctou_repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    for k in (
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "SKYRE_PROVIDER",
        "SKYRE_MODEL",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyToctouGeminiKey123456")

    def _fake_init(_model_arg, **_kwargs):
        m = MagicMock()
        m.bind_tools.return_value = m
        return m

    monkeypatch.setattr(lcm, "init_chat_model", _fake_init)
    monkeypatch.setattr(agent, "init_chat_model", _fake_init)
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo_a, load_env_file=False)

    test_console = Console(record=True, width=120)
    monkeypatch.setattr(agent, "console", test_console)

    # Scenario 1: Workspace changes from repo_a to repo_b while Prompt.ask is blocked
    prompt_entered_1 = threading.Event()
    prompt_release_1 = threading.Event()
    temp_key_1 = "sk-proj-toctou-ws-secret-111"

    def _prompt_ws_race(*_args, **_kwargs):
        prompt_entered_1.set()
        assert prompt_release_1.wait(timeout=5.0), "Prompt release 1 timed out"
        return temp_key_1

    monkeypatch.setattr(agent.Prompt, "ask", _prompt_ws_race)

    t_cli_1 = threading.Thread(
        target=lambda: agent.handle_provider_command("openai", active_thread_id="toctou-t1")
    )
    try:
        t_cli_1.start()
        assert prompt_entered_1.wait(timeout=5.0), "Prompt 1 never entered"
        agent.configure_workspace(repo_b)
        cfg_b = agent.CONFIG
        model_b = agent.model
        ctx_b = agent.CURRENT_RUNTIME_CONTEXT
    finally:
        prompt_release_1.set()
        t_cli_1.join(timeout=5.0)
        assert not t_cli_1.is_alive(), "CLI thread 1 did not terminate"

    out_1 = test_console.export_text()
    assert "stale runtime context" in out_1.lower()
    assert temp_key_1 not in out_1
    assert agent.CONFIG is cfg_b
    assert agent.model is model_b
    assert agent.CURRENT_RUNTIME_CONTEXT is ctx_b
    assert agent.CONFIG is not None
    assert agent.CONFIG.provider == "gemini"
    assert agent.CONFIG.openai_api_key == ""

    # Scenario 2: Same-workspace concurrent switch_model_service while Prompt.ask is blocked
    prompt_entered_2 = threading.Event()
    prompt_release_2 = threading.Event()
    temp_key_2 = "sk-or-v1-toctou-prov-secret-222"

    def _prompt_prov_race(*_args, **_kwargs):
        prompt_entered_2.set()
        assert prompt_release_2.wait(timeout=5.0), "Prompt release 2 timed out"
        return temp_key_2

    monkeypatch.setattr(agent.Prompt, "ask", _prompt_prov_race)

    t_cli_2 = threading.Thread(
        target=lambda: agent.handle_provider_command("openrouter", active_thread_id="toctou-t2")
    )
    try:
        t_cli_2.start()
        assert prompt_entered_2.wait(timeout=5.0), "Prompt 2 never entered"
        agent.switch_model_service(
            "anthropic",
            "claude-3-5-sonnet-latest",
            api_key="sk-ant-winner-secret-333",
        )
        cfg_ant = agent.CONFIG
        model_ant = agent.model
        ctx_ant = agent.CURRENT_RUNTIME_CONTEXT
    finally:
        prompt_release_2.set()
        t_cli_2.join(timeout=5.0)
        assert not t_cli_2.is_alive(), "CLI thread 2 did not terminate"

    out_2 = test_console.export_text()
    assert "stale runtime context" in out_2.lower()
    assert temp_key_2 not in out_2
    assert agent.CONFIG is cfg_ant
    assert agent.model is model_ant
    assert agent.CURRENT_RUNTIME_CONTEXT is ctx_ant
    assert agent.CONFIG is not None
    assert agent.CONFIG.provider == "anthropic"
    assert agent.CONFIG.model_name == "claude-3-5-sonnet-latest"
    assert agent.CONFIG.openrouter_api_key == ""


def test_provider_error_normalization_and_trace_classification(
    tmp_path: Path, monkeypatch
) -> None:
    import config as cfg_mod
    import skyre as agent
    from agent.tracing import classify_runtime_exception_safe

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo = tmp_path / "err_norm_repo"
    repo.mkdir()
    secret = "sk-proj-err-norm-secret-999"
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyErrNormGemini123456")
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(agent, "init_chat_model", lambda *_a, **_kw: MagicMock())
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo)

    # 1. Authentication & permission errors normalized without secret leakage
    auth_exc = RuntimeError(f"401 Unauthorized: invalid_api_key {secret}")
    auth_msg = agent.format_runtime_error(auth_exc)
    assert "Authentication or permission failed" in auth_msg
    assert secret not in auth_msg

    perm_exc = RuntimeError(f"403 PermissionDenied for key {secret}")
    perm_msg = agent.format_runtime_error(perm_exc)
    assert "Authentication or permission failed" in perm_msg
    assert secret not in perm_msg

    ev_type, ev_outcome, ev_cat, ev_summary = classify_runtime_exception_safe(auth_exc, stage="invoke")
    assert ev_type == "llm_error"
    assert ev_outcome == "error"
    assert ev_cat == "network_or_api"
    assert "authentication" in ev_summary.lower()
    assert secret not in ev_summary

    # 2. Model-not-found errors normalized without overbroad substring matching
    mnf_exc = RuntimeError("404 The model `gpt-99-unknown` does not exist (model_not_found)")
    mnf_msg = agent.format_runtime_error(mnf_exc)
    assert "Requested model is unavailable or not found" in mnf_msg

    # Non-model "not found" must NOT be misclassified as model-not-found
    file_nf_exc = ValueError("File not found: missing.txt")
    file_nf_msg = agent.format_runtime_error(file_nf_exc)
    assert "Invalid response or input" in file_nf_msg
    assert "Requested model is unavailable" not in file_nf_msg


def test_llm_transient_retry_backoff_trace_and_exhaustion(
    tmp_path: Path, monkeypatch
) -> None:
    from langchain_core.messages import AIMessage

    import config as cfg_mod
    import skyre as agent

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo = tmp_path / "retry_repo"
    repo.mkdir()
    secret = "AIzaSyRetryTestSecret123456"
    monkeypatch.setenv("GOOGLE_API_KEY", secret)

    bound_mock = MagicMock()
    model_mock = MagicMock()
    model_mock.bind_tools.return_value = bound_mock
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: model_mock)
    monkeypatch.setattr(agent, "init_chat_model", lambda *_a, **_kw: model_mock)
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo)

    sleep_delays: list[float] = []
    monkeypatch.setattr(agent, "_llm_sleep", lambda sec: sleep_delays.append(sec))

    # 1. First-attempt success (no sleep, no retries)
    bound_mock.invoke.side_effect = [AIMessage(content="ok-first")]
    cfg = agent.build_run_config(thread_id="retry-t1")
    res_1 = agent.run_turn_service("hi", cfg)
    assert res_1.status == "completed"
    assert sleep_delays == []

    # 2. Transient 429, ConnectionError, TimeoutError, and 503 followed by success
    transient_cases = [
        ("retry-t2", RuntimeError(f"429 Too Many Requests for key {secret}")),
        ("retry-t3", ConnectionError("Temporary connection reset")),
        ("retry-t4", TimeoutError("Request timed out")),
        ("retry-t5", RuntimeError("503 Service Unavailable")),
    ]
    for tid, exc in transient_cases:
        sleep_delays.clear()
        bound_mock.invoke.side_effect = [exc, AIMessage(content=f"ok-{tid}")]
        t_cfg = agent.build_run_config(thread_id=tid)
        res = agent.run_turn_service("hello", t_cfg)
        assert res.status == "completed"
        assert sleep_delays == [0.5]
        events = agent.get_thread_trace(t_cfg, current_turn_only=True)
        assert any(
            ev.get("event_type") == "llm_error" and ev.get("decision") == "retry"
            for ev in events
        )
        assert all(secret not in str(ev.get("summary", "")) for ev in events)

    # 3. Exhaustion after MAX_LLM_TRANSIENT_RETRIES (2 retries = 3 total attempts)
    sleep_delays.clear()
    bound_mock.invoke.side_effect = [
        RuntimeError(f"429 quota exceeded {secret}"),
        RuntimeError(f"429 quota exceeded {secret}"),
        RuntimeError(f"429 quota exceeded {secret}"),
    ]
    exh_cfg = agent.build_run_config(thread_id="retry-exhausted")
    res_exh = agent.run_turn_service("fail", exh_cfg)
    assert res_exh.status == "error"
    assert sleep_delays == [0.5, 1.5]
    assert res_exh.error is not None
    assert secret not in res_exh.error
    exh_events = agent.get_thread_trace(exh_cfg, current_turn_only=True)
    assert any(
        ev.get("event_type") == "llm_error"
        and ev.get("outcome") == "error"
        and ev.get("error_category") == "rate_limit"
        for ev in exh_events
    )
    assert all(secret not in str(ev.get("summary", "")) for ev in exh_events)


def test_llm_permanent_errors_not_retried_and_tools_not_reexecuted(
    tmp_path: Path, monkeypatch
) -> None:
    from langchain_core.messages import AIMessage

    import config as cfg_mod
    import skyre as agent
    from agent.persistence import PersistenceError, WorkspaceIsolationError

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo = tmp_path / "perm_retry_repo"
    repo.mkdir()
    (repo / "sample.txt").write_text("hello world\n", encoding="utf-8")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyPermRetryGemini123456")

    bound_mock = MagicMock()
    model_mock = MagicMock()
    model_mock.bind_tools.return_value = bound_mock
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: model_mock)
    monkeypatch.setattr(agent, "init_chat_model", lambda *_a, **_kw: model_mock)
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo)

    sleep_delays: list[float] = []
    monkeypatch.setattr(agent, "_llm_sleep", lambda sec: sleep_delays.append(sec))

    # 1. Permanent errors must fail on first attempt with 0 retries
    permanent_errors: list[BaseException] = [
        RuntimeError("401 Unauthorized: invalid_api_key"),
        RuntimeError("403 PermissionDenied"),
        RuntimeError("400 Bad Request: invalid_request_error"),
        RuntimeError("404 The model `gpt-99` does not exist (model_not_found)"),
        PersistenceError("sqlite failure"),
        KeyboardInterrupt(),
    ]
    for idx, exc in enumerate(permanent_errors):
        sleep_delays.clear()
        bound_mock.invoke.reset_mock()
        bound_mock.invoke.side_effect = [exc]
        t_cfg = agent.build_run_config(thread_id=f"perm-t{idx}")
        res = agent.run_turn_service("test", t_cfg)
        assert res.status == "error"
        assert bound_mock.invoke.call_count == 1
        assert sleep_delays == []

    # WorkspaceIsolationError propagates without retry
    sleep_delays.clear()
    bound_mock.invoke.reset_mock()
    bound_mock.invoke.side_effect = [WorkspaceIsolationError("workspace mismatch")]
    with pytest.raises(WorkspaceIsolationError):
        agent.run_turn_service("test", agent.build_run_config(thread_id="perm-ws"))
    assert bound_mock.invoke.call_count == 1
    assert sleep_delays == []

    # 2. Tool execution runs once; transient retry on the follow-up llm() call does NOT re-run tools
    sleep_delays.clear()
    read_calls = 0
    orig_read_func = next(t for t in agent.TOOLS if t.name == "read_file")

    def _record_and_read(**kwargs):
        nonlocal read_calls
        read_calls += 1
        return (repo / str(kwargs["file_path"])).read_text(encoding="utf-8")

    monkeypatch.setattr(orig_read_func, "func", _record_and_read)

    bound_mock.invoke.reset_mock()
    bound_mock.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[{"id": "c_read_1", "name": "read_file", "args": {"file_path": "sample.txt"}}],
        ),
        RuntimeError("429 Rate limit during follow-up"),
        AIMessage(content="Read complete."),
    ]
    tool_cfg = agent.build_run_config(thread_id="tool-no-dup")
    res_tool = agent.run_turn_service("read sample.txt", tool_cfg)
    assert res_tool.status == "completed"
    assert read_calls == 1
    assert sleep_delays == [0.5]
    assert bound_mock.invoke.call_count == 3


def test_llm_retry_classifier_structured_http_incidental_digits_billing_and_cancel(
    tmp_path: Path, monkeypatch
) -> None:
    import asyncio
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage

    import config as cfg_mod
    import skyre as agent

    class _StatusError(Exception):
        def __init__(self, msg: str, *, status_code: int | None = None, resp_code: int | None = None, code: str | None = None):
            super().__init__(msg)
            if status_code is not None:
                self.status_code = status_code
            if resp_code is not None:
                self.response = SimpleNamespace(status_code=resp_code)
            if code is not None:
                self.code = code

    class APITimeoutError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    # 1. Structured HTTP transient vs permanent classification
    assert agent._classify_transient_llm_error(_StatusError("rate limited", status_code=429)) == (True, "rate_limit")
    assert agent._classify_transient_llm_error(_StatusError("server busy", resp_code=503)) == (True, "network_or_api")
    assert agent._classify_transient_llm_error(_StatusError("unauthorized", status_code=401)) == (False, "internal_error")
    assert agent._classify_transient_llm_error(_StatusError("bad request", resp_code=400)) == (False, "internal_error")

    # 2. Permanent quota / billing failures must NOT retry even on 429
    assert agent._classify_transient_llm_error(
        _StatusError("quota", status_code=429, code="insufficient_quota")
    ) == (False, "internal_error")
    assert agent._classify_transient_llm_error(
        RuntimeError("You exceeded your current quota, please check your plan and billing details.")
    ) == (False, "internal_error")

    # 3. Incidental digits in unrelated error text must NOT trigger retry
    assert agent._classify_transient_llm_error(
        RuntimeError("Request req-429-503 failed on item 401 with offset 400")
    ) == (False, "internal_error")
    assert agent._classify_transient_llm_error(
        RuntimeError("Processed 500 items before failing at line 502")
    ) == (False, "internal_error")

    # 4. Genuine timeout and connection errors remain retryable
    assert agent._classify_transient_llm_error(APITimeoutError("deadline")) == (True, "timeout")
    assert agent._classify_transient_llm_error(APIConnectionError("reset")) == (True, "network_or_api")

    # 5. End-to-end invoke behavior: structured 429/503 retry, 401/400/incidental/billing do not, CancelledError propagates
    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo = tmp_path / "hardened_cls_repo"
    repo.mkdir()
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyHardenedClsKey123456")

    bound_mock = MagicMock()
    model_mock = MagicMock()
    model_mock.bind_tools.return_value = bound_mock
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: model_mock)
    monkeypatch.setattr(agent, "init_chat_model", lambda *_a, **_kw: model_mock)
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo)

    sleep_delays: list[float] = []
    monkeypatch.setattr(agent, "_llm_sleep", lambda sec: sleep_delays.append(sec))

    # Structured 429 + 503 recover cleanly
    for tid, err in (
        ("h-429", _StatusError("rate limited", status_code=429)),
        ("h-503", _StatusError("unavailable", resp_code=503)),
    ):
        sleep_delays.clear()
        bound_mock.invoke.reset_mock()
        bound_mock.invoke.side_effect = [err, AIMessage(content="ok")]
        res = agent.run_turn_service("go", agent.build_run_config(thread_id=tid))
        assert res.status == "completed"
        assert sleep_delays == [0.5]
        assert bound_mock.invoke.call_count == 2

    # Structured 401, 400, billing 429, and incidental digits do not retry
    for tid, err in (
        ("h-401", _StatusError("auth failed", status_code=401)),
        ("h-400", _StatusError("bad input", resp_code=400)),
        ("h-bill", _StatusError("quota", status_code=429, code="insufficient_quota")),
        ("h-inc", RuntimeError("Request req-429-503 failed on item 500")),
    ):
        sleep_delays.clear()
        bound_mock.invoke.reset_mock()
        bound_mock.invoke.side_effect = [err]
        res = agent.run_turn_service("go", agent.build_run_config(thread_id=tid))
        assert res.status == "error"
        assert sleep_delays == []
        assert bound_mock.invoke.call_count == 1

    # asyncio.CancelledError propagates from _invoke_model_with_retry without retry
    sleep_delays.clear()
    bound_mock.invoke.reset_mock()
    bound_mock.invoke.side_effect = [asyncio.CancelledError()]
    with pytest.raises(asyncio.CancelledError):
        agent._invoke_model_with_retry(
            bound_mock.invoke,
            [],
            ts=agent.sync_turn_trace_state(None, []),
            thread_id="h-cancel",
            msg_idx=0,
        )
    assert sleep_delays == []
    assert bound_mock.invoke.call_count == 1


def test_phase15_2_secret_patterns_and_session_retained_byok_redaction(
    tmp_path: Path, monkeypatch
) -> None:
    import config as cfg_mod
    import skyre as agent

    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    repo = tmp_path / "sec_repo"
    repo.mkdir()
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyBaseGoogleKey1234567890")

    bound_mock = MagicMock()
    model_mock = MagicMock()
    model_mock.bind_tools.return_value = bound_mock
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: model_mock)
    monkeypatch.setattr(agent, "init_chat_model", lambda *_a, **_kw: model_mock)
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo)

    # 1. GitHub fine-grained PAT and Slack tokens are redacted
    gh_pat = "github_pat_11ABCDEFG0123456789_abcdefghijklmnop"
    slack_tok = "xoxb-1234567890-1234567890-abcdef123456"
    redacted = agent._redact_secret_text(f"gh={gh_pat} slack={slack_tok}")
    assert gh_pat not in redacted
    assert slack_tok not in redacted
    assert redacted.count("[REDACTED]") == 2

    # 2. Temporary BYOK key remains redacted even after switching to another provider
    temp_openai_key = "custom-nonprefix-openai-temp-key-9999"
    agent.switch_model_service("openai", "gpt-4o", api_key=temp_openai_key)

    temp_anthropic_key = "custom-nonprefix-anthropic-temp-key-8888"
    agent.switch_model_service("anthropic", "claude-3-5-sonnet-latest", api_key=temp_anthropic_key)

    # Even though CONFIG is now anthropic with temp_anthropic_key, old temp_openai_key is still redacted
    assert temp_openai_key not in agent._redact_secret_text(f"leaked {temp_openai_key}")
    assert "[REDACTED]" in agent._redact_secret_text(f"leaked {temp_openai_key}")

    # API redaction also masks the old temporary key
    import api

    assert temp_openai_key not in api._redact_text(f"api leak {temp_openai_key}")
    assert "[REDACTED]" in api._redact_text(f"api leak {temp_openai_key}")

    # Session-only secret retained in memory is redacted until _close_active_checkpointer()
    ephemeral = "ephemeral-session-secret-7777"
    agent._remember_session_secret(ephemeral)
    assert ephemeral not in agent._redact_secret_text(f"leaked {ephemeral}")
    agent._close_active_checkpointer()
    assert ephemeral in agent._redact_secret_text(f"after close {ephemeral}")
