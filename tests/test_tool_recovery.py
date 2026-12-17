from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import ToolException
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from agent.errors import (
    MAX_ERROR_MESSAGE_CHARS,
    MAX_TOOL_ARG_DEPTH,
    VALID_ERROR_CATEGORIES,
    build_tool_error_handler,
    classify_tool_output,
    normalize_tavily_error_response,
    sanitize_tool_exception,
    validate_tool_call,
)
from agent.planning import PlanValidationError
from tools.filesystem import PathSecurityError, StaleFileError


def _setup_agent(
    tmp_path: Path,
    monkeypatch,
    side_effect,
    *,
    google_secret: str = "FAKE_GOOGLE_KEY_999",
    tavily_secret: str = "tvly-FakeConfiguredKey999",
):
    import config as cfg_mod
    import langchain.chat_models as lcm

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
    CodingAgent.CURRENT_LANGUAGE = "en"
    CodingAgent.PERMISSION_STORE.clear()
    return CodingAgent, workdir, bound_model


def test_error_category_and_recoverability_classification() -> None:
    cases = [
        ("Error: missing.py does not exist.", "read_file", None, "not_found", True),
        ("Error: old_text not found in app.py.", "edit_file", None, "edit_mismatch", True),
        ("Error: start_line (99) exceeds file length (10 lines).", "read_file", None, "invalid_arguments", True),
        ("SyntaxError in app.py at line 2, column 5: invalid syntax", "python_outline", None, "syntax_error", True),
        ("Status: failed\nExit code: 1\nStdout:\nfail", "terminal", None, "command_failed", True),
        ("Status: timeout\nExit code: N/A\nError: command timed out after 5s and was terminated.", "terminal", None, "timeout", True),
        ("Status: launch_error\nExit code: N/A\nError: executable not found: nope", "terminal", None, "not_found", True),
        ("No search results found for 'xyz'.", "tavily_search", "error", "search_empty", True),
        ("Error: app.py changed on disk after approval preview; nothing was modified.", "write_file", None, "stale_file", True),
        ("Error: ../outside.txt resolves outside the workspace.", "read_file", None, "path_security", False),
        ("The user said no, so this tool call was not run. Ask what to do instead.", "terminal", None, "permission_denied", False),
        ("Error: conflicting mutations target 'a.py' in the same batch.", "write_file", None, "batch_conflict", False),
        ("Error [dependency_failed]: Skipped 'terminal' because earlier edit failed.", "terminal", "error", "dependency_failed", False),
        ("Error [retry_exhausted]: Identical call already failed 2 times.", "read_file", "error", "retry_exhausted", False),
        ("Error: ConnectionError unreachable", "tavily_search", "error", "network_or_api", False),
        ("Error: 429 ResourceExhausted quota exceeded", "tavily_search", "error", "rate_limit", False),
        ("Error: memory note appears to contain a secret and was not saved.", "save_memory", None, "memory_policy", False),
        ("Unrecognized failure payload", "custom", "error", "internal_error", False),
    ]
    seen_cats: set[str] = set()
    for text, tool_name, status, exp_cat, exp_rec in cases:
        res = classify_tool_output(text, tool_name=tool_name, status=status)
        assert res is not None, f"Expected error classification for: {text}"
        assert res.category == exp_cat
        assert res.is_recoverable is exp_rec
        seen_cats.add(res.category)

    assert seen_cats == VALID_ERROR_CATEGORIES

    # Conservative non-error checks: normal file text or successful terminal stdout containing "Error:" must NOT misclassify
    assert classify_tool_output('print("Error: sample log line")', tool_name="read_file") is None
    assert (
        classify_tool_output(
            "Status: success\nExit code: 0\nStdout:\nError: timed out in fixture\nStderr:\n(empty)",
            tool_name="terminal",
        )
        is None
    )


def test_exception_redaction_and_unknown_exception_sanitization() -> None:
    configured = "CONF_SECRET_VALUE_ABC123"
    redact = lambda s: s.replace(configured, "[REDACTED]")  # noqa: E731

    # Known ToolException with URL query token, Google/Tavily keys, Authorization header, and traceback
    exc = ToolException(
        f"HTTP 401 https://api.example.com?api_key=RAW_QUERY_SECRET&x=1 "
        f"Authorization: Bearer HeaderTokenValue123456 "
        f"AIzaFakeGoogleSecret1234567890abcd {configured}\n"
        "Traceback (most recent call last):\n  File 'secret_internal.py', line 9"
    )
    sanitized = sanitize_tool_exception(exc, tool_name="tavily_search", redact_fn=redact)
    assert sanitized.category == "network_or_api"
    assert sanitized.is_recoverable is False
    assert "RAW_QUERY_SECRET" not in sanitized.message
    assert "HeaderTokenValue123456" not in sanitized.message
    assert "AIzaFakeGoogleSecret1234567890abcd" not in sanitized.message
    assert configured not in sanitized.message
    assert "Traceback" not in sanitized.message
    assert len(sanitized.message) <= MAX_ERROR_MESSAGE_CHARS

    # PathSecurityError, StaleFileError, PlanValidationError stay classified cleanly
    assert sanitize_tool_exception(PathSecurityError("Error: path traversal")).category == "path_security"
    assert sanitize_tool_exception(StaleFileError("Error: changed on disk")).category == "stale_file"
    assert sanitize_tool_exception(PlanValidationError("Error: empty goal")).category == "invalid_arguments"

    # Unknown exception must NEVER leak raw message text
    secret_runtime = RuntimeError("RAW_SECRET_PATH C:\\private\\token=XYZ_123456")
    unknown = sanitize_tool_exception(secret_runtime, tool_name="write_file", redact_fn=redact)
    assert unknown.category == "internal_error"
    assert unknown.is_recoverable is False
    assert unknown.uncertain_mutation is True
    assert "RAW_SECRET_PATH" not in unknown.message
    assert "XYZ_123456" not in unknown.message
    assert "RuntimeError" in unknown.message


def test_toolnode_custom_handler_and_tavily_error_dict_normalization() -> None:
    secret = "AIzaFakeSecretInsideTool1234567890"
    redact = lambda s: s.replace(secret, "[REDACTED]")  # noqa: E731

    @tool
    def typed_tool(count: int) -> str:
        """typed tool"""
        return str(count)

    @tool
    def api_fail() -> str:
        """api fail"""
        raise ToolException(f"HTTP 403 failed with {secret}")

    @tool
    def crash_tool() -> str:
        """crash tool"""
        raise RuntimeError(f"internal crash {secret}")

    handler = build_tool_error_handler(redact_fn=redact)
    tn = ToolNode([typed_tool, api_fail, crash_tool], handle_tool_errors=handler)
    g = StateGraph(MessagesState)
    g.add_node("tools", tn)
    g.add_edge(START, "tools")
    app = g.compile()

    res = app.invoke(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "typed_tool", "args": {"count": "not_an_int"}, "id": "c_val"},
                        {"name": "api_fail", "args": {}, "id": "c_api"},
                        {"name": "crash_tool", "args": {}, "id": "c_crash"},
                    ],
                )
            ]
        }
    )
    tmsgs = [m for m in res["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tmsgs] == ["c_val", "c_api", "c_crash"]
    assert all(m.status == "error" for m in tmsgs)
    assert "Invalid arguments" in str(tmsgs[0].content)
    assert secret not in str(tmsgs[1].content) and "[REDACTED]" in str(tmsgs[1].content)
    assert secret not in str(tmsgs[2].content) and "internal_error" in str(tmsgs[2].content)

    # Tavily error dict and stringified dict normalization
    class FakeHTTPError(OSError):
        pass

    FakeHTTPError.__name__ = "HTTPError"

    tav_dict_err = normalize_tavily_error_response(
        {"error": FakeHTTPError("HTTP 401 tvly-FakeTavilySecret987654")},
        redact_fn=redact,
    )
    assert tav_dict_err is not None
    assert tav_dict_err.category == "network_or_api"
    assert "tvly-FakeTavilySecret987654" not in tav_dict_err.message

    tav_dict_unknown = normalize_tavily_error_response(
        {"error": RuntimeError("RAW_INTERNAL_SECRET tvly-FakeTavilySecret987654")},
        redact_fn=redact,
    )
    assert tav_dict_unknown is not None
    assert tav_dict_unknown.category == "internal_error"
    assert "RAW_INTERNAL_SECRET" not in tav_dict_unknown.message
    assert "tvly-FakeTavilySecret987654" not in tav_dict_unknown.message

    tav_str_rate = normalize_tavily_error_response(
        "{'error': RuntimeError('429 rate limit tvly-FakeTavilySecret987654')}",
        redact_fn=redact,
    )
    assert tav_str_rate is not None
    assert tav_str_rate.category == "rate_limit"
    assert "tvly-FakeTavilySecret987654" not in tav_str_rate.message

    tav_str_unknown = normalize_tavily_error_response(
        "{'error': CustomWeird('PRIVATE_RAW_INFO')}",
        redact_fn=redact,
    )
    assert tav_str_unknown is not None
    assert tav_str_unknown.category == "internal_error"
    assert "PRIVATE_RAW_INFO" not in tav_str_unknown.message


def test_validate_tool_call_rejects_malformed_structures() -> None:
    known = {"read_file", "write_file"}
    seen: set[str] = set()

    assert validate_tool_call("not-a-dict", known_tools=known, seen_ids=seen).has_usable_id is False
    assert validate_tool_call({"name": "read_file", "args": {}}, known_tools=known, seen_ids=seen).has_usable_id is False
    assert validate_tool_call({"id": "  ", "name": "read_file", "args": {}}, known_tools=known, seen_ids=seen).has_usable_id is False

    ok = validate_tool_call({"id": "c1", "name": "read_file", "args": {"file_path": "a.py"}}, known_tools=known, seen_ids=seen)
    assert ok.is_valid is True and ok.call_id == "c1"

    dup = validate_tool_call({"id": "c1", "name": "read_file", "args": {}}, known_tools=known, seen_ids=seen)
    assert dup.has_usable_id is False

    empty_name = validate_tool_call({"id": "c2", "name": "", "args": {}}, known_tools=known, seen_ids=seen)
    assert empty_name.has_usable_id is True and empty_name.is_valid is False

    unknown = validate_tool_call({"id": "c3", "name": "bogus", "args": {}}, known_tools=known, seen_ids=seen)
    assert unknown.has_usable_id is True and unknown.is_valid is False

    non_dict = validate_tool_call({"id": "c4", "name": "write_file", "args": ["bad"]}, known_tools=known, seen_ids=seen)
    assert non_dict.has_usable_id is True and non_dict.is_valid is False

    deep: dict = {"x": 1}
    for _ in range(MAX_TOOL_ARG_DEPTH + 2):
        deep = {"nested": deep}
    too_deep = validate_tool_call({"id": "c5", "name": "read_file", "args": deep}, known_tools=known, seen_ids=seen)
    assert too_deep.has_usable_id is True and too_deep.is_valid is False


def test_graph_handles_non_dict_args_empty_name_unknown_tool_and_missing_id(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        # Part 1: valid IDs with non-dict args, empty name, and unknown tool produce ToolMessages without crashing
        malformed_ai = AIMessage.model_construct(
            content="",
            tool_calls=[
                {"name": "write_file", "args": ["bad-list"], "id": "bad_args_1"},
                {"name": "", "args": {}, "id": "empty_name_2"},
                {"name": "unknown_tool_xyz", "args": {"a": 1}, "id": "unknown_3"},
            ],
        )
        agent, _wd, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [malformed_ai, AIMessage(content="Recovered from malformed calls.")],
        )
        cfg: RunnableConfig = {"configurable": {"thread_id": "malformed-valid-ids"}}
        res = agent.claude_code.invoke({"messages": [HumanMessage(content="test")]}, cfg)
        assert "__interrupt__" not in res
        tmsgs = [m for m in res["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tmsgs] == ["bad_args_1", "empty_name_2", "unknown_3"]
        assert all(m.status == "error" for m in tmsgs)
        assert "Recovered from malformed calls." in str(res["messages"][-1].content)

        # Part 2: missing or duplicate call ID routes safely to tool_call_error without inventing IDs
        missing_id_ai = AIMessage.model_construct(
            content="",
            tool_calls=[{"name": "write_file", "args": {"file_path": "x.txt", "text": "no"}, "id": ""}],
        )
        agent2, wd2, _ = _setup_agent(tmp_path, monkeypatch, [missing_id_ai])
        res2 = agent2.claude_code.invoke(
            {"messages": [HumanMessage(content="bad id")]},
            {"configurable": {"thread_id": "missing-id-thread"}},
        )
        assert "__interrupt__" not in res2
        assert not (wd2 / "x.txt").exists()
        assert not any(isinstance(m, ToolMessage) for m in res2["messages"])
        assert "malformed tool call" in str(res2["messages"][-1].content).lower()
    finally:
        os.chdir(orig_cwd)


def test_batch_preserves_earlier_success_planning_snapshots_and_halts_on_uncertain_failure(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        # Subtest 1: deterministic safe failure (missing file) preserves all calls & planning Command
        agent, wd, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "create_plan", "args": {"goal": "Fix", "steps": ["Inspect", "Done"]}, "id": "p1"},
                        {"name": "read_file", "args": {"file_path": "does_not_exist.py"}, "id": "r_miss"},
                        {"name": "glob_search", "args": {"pattern": "*.py"}, "id": "g_ok"},
                    ],
                ),
                AIMessage(content="Handled partial deterministic failure."),
            ],
        )
        cfg1: RunnableConfig = {"configurable": {"thread_id": "batch-det-fail"}}
        res1 = agent.claude_code.invoke({"messages": [HumanMessage(content="go")]}, cfg1)
        tmsgs1 = [m for m in res1["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tmsgs1] == ["p1", "r_miss", "g_ok"]
        assert tmsgs1[1].status == "error"
        assert "add.py" in str(tmsgs1[2].content)
        assert res1["task_plan"]["goal"] == "Fix"

        # Subtest 2: uncertain partial mutation (write_file crash) preserves prior plan/write & aborts trailing call
        agent2, wd2, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "create_plan", "args": {"goal": "Edit safely", "steps": ["Write", "Run"]}, "id": "pl_1"},
                        {"name": "write_file", "args": {"file_path": "first.txt", "text": "ok"}, "id": "wf_1"},
                        {"name": "write_file", "args": {"file_path": "second.txt", "text": "boom"}, "id": "wf_2"},
                        {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "rf_3"},
                    ],
                ),
                AIMessage(content="Stopped after uncertain mutation."),
            ],
        )
        orig_write = agent2.write_file.func
        seen_snaps = []

        def flaky_write(*a, **kw):
            from tools.filesystem import _BOUND_EXPECTED_SNAPSHOT

            seen_snaps.append(_BOUND_EXPECTED_SNAPSHOT.get())
            if len(seen_snaps) == 2:
                raise RuntimeError("DISK_SECRET_RAW_FAILURE")
            return orig_write(*a, **kw)

        monkeypatch.setattr(agent2.write_file, "func", flaky_write)

        cfg2: RunnableConfig = {"configurable": {"thread_id": "batch-uncertain"}}
        paused = agent2.claude_code.invoke({"messages": [HumanMessage(content="run")]}, cfg2)
        assert "__interrupt__" in paused
        res2 = agent2.claude_code.invoke(Command(resume=["yes", "yes"]), cfg2)

        assert (wd2 / "first.txt").read_text(encoding="utf-8") == "ok"
        assert not (wd2 / "second.txt").exists()
        assert res2["task_plan"]["goal"] == "Edit safely"
        assert len(seen_snaps) == 2 and all(s is not None for s in seen_snaps)

        tmsgs2 = [m for m in res2["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tmsgs2] == ["pl_1", "wf_1", "wf_2", "rf_3"]
        assert "Created first.txt" in str(tmsgs2[1].content)
        assert tmsgs2[2].status == "error"
        assert "DISK_SECRET_RAW_FAILURE" not in str(tmsgs2[2].content)
        assert tmsgs2[3].status == "error"
        assert "uncertain partial mutation" in str(tmsgs2[3].content).lower()
    finally:
        os.chdir(orig_cwd)


def test_hitl_denial_and_tavily_checkpoint_secret_redaction(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        tav_secret = "tvly-SuperSecretCheckpoint12345"
        google_secret = "AIzaSuperSecretCheckpoint1234567"
        cmd = f'"{sys.executable}" -c "open(\'denied.txt\', \'w\').write(\'nope\')"'
        agent, wd, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "tavily_search", "args": {"query": "python"}, "id": "t_err"},
                        {"name": "terminal", "args": {"commands": cmd}, "id": "term_deny"},
                        {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "r_safe"},
                    ],
                ),
                AIMessage(content="Handled search error and denied terminal."),
            ],
            google_secret=google_secret,
            tavily_secret=tav_secret,
        )

        # Ensure ToolNode calls the patched error path via api_wrapper
        assert agent.web_search is not None
        monkeypatch.setattr(
            type(agent.web_search.api_wrapper),
            "raw_results",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                RuntimeError(f"HTTP 401 {tav_secret} {google_secret}")
            ),
        )

        cfg: RunnableConfig = {"configurable": {"thread_id": "tavily-hitl-redact"}}
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="search and run")]}, cfg)
        assert "__interrupt__" in paused
        assert [c["tool"] for c in paused["__interrupt__"][0].value] == ["tavily_search", "terminal"]

        resumed = agent.claude_code.invoke(Command(resume=["yes", "no"]), cfg)
        assert "__interrupt__" not in resumed
        assert not (wd / "denied.txt").exists()

        tmsgs = [m for m in resumed["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tmsgs] == ["t_err", "term_deny", "r_safe"]
        assert tmsgs[0].status == "error"
        assert "said no" in str(tmsgs[1].content).lower()
        assert "Hello, World!" in str(tmsgs[2].content)

        # Verify checkpoint state itself contains no unredacted secrets
        snap = agent.claude_code.get_state(cfg)
        serialized_state = str(snap.values)
        assert tav_secret not in serialized_state
        assert google_secret not in serialized_state
    finally:
        os.chdir(orig_cwd)


def test_quoted_dict_headers_redacted_in_tool_exceptions() -> None:
    header_cases = [
        ("HTTP 401 {'Authorization': 'Basic dXNlcjpzZWNyZXQ=', 'detail': 'denied'}", "dXNlcjpzZWNyZXQ="),
        ('HTTP 401 {"Authorization": "Bearer ShortOrLongTok998877", "ok": true}', "ShortOrLongTok998877"),
        ("HTTP 403 {'x-api-key': 'SingleQuotedXApi123', 'status': 403}", "SingleQuotedXApi123"),
        ('HTTP 403 {"X-API-Key": "DoubleQuotedXApi456", "status": 403}', "DoubleQuotedXApi456"),
        ("HTTP 403 {'x-custom-api-key': 'CustomVariantKey789', 'region': 'us'}", "CustomVariantKey789"),
    ]
    for payload, secret_val in header_cases:
        sanitized = sanitize_tool_exception(ToolException(payload), tool_name="tavily_search")
        assert sanitized.category == "network_or_api"
        assert secret_val not in sanitized.message
        assert "[REDACTED]" in sanitized.message
        # Ensure unrelated trailing context is not wiped out
        assert "HTTP" in sanitized.message


def test_explicit_error_categories_and_save_memory_precedence() -> None:
    # Explicit [invalid_arguments] on save_memory must stay invalid_arguments / recoverable
    explicit_invalid = classify_tool_output(
        "Error [invalid_arguments]: Invalid arguments for 'save_memory': note: Input should be a valid string",
        tool_name="save_memory",
        status="error",
    )
    assert explicit_invalid is not None
    assert explicit_invalid.category == "invalid_arguments"
    assert explicit_invalid.is_recoverable is True

    # Explicit [memory_policy] on save_memory stays memory_policy / non_recoverable
    explicit_policy = classify_tool_output(
        "Error [memory_policy]: Memory note rejected by policy.",
        tool_name="save_memory",
        status="error",
    )
    assert explicit_policy is not None
    assert explicit_policy.category == "memory_policy"
    assert explicit_policy.is_recoverable is False

    # Unknown bracketed category must NOT be trusted blindly
    unknown_tag = classify_tool_output(
        "Error [not_a_real_category]: Unexpected failure occurred.",
        tool_name="read_file",
        status="error",
    )
    assert unknown_tag is not None
    assert unknown_tag.category == "internal_error"
    assert unknown_tag.is_recoverable is False

    # Untagged save_memory policy fallback still resolves to memory_policy
    untagged_memory = classify_tool_output(
        "Error: memory note appears to contain a secret and was not saved.",
        tool_name="save_memory",
        status=None,
    )
    assert untagged_memory is not None
    assert untagged_memory.category == "memory_policy"
    assert untagged_memory.is_recoverable is False


def test_timeout_uncertain_mutation_classification_and_batch_behavior(
    tmp_path: Path, monkeypatch
) -> None:
    # Mutating tools classify TimeoutError as uncertain_mutation=True
    wf_exc = sanitize_tool_exception(TimeoutError("write stall"), tool_name="write_file")
    assert wf_exc.category == "timeout" and wf_exc.uncertain_mutation is True

    wf_out = classify_tool_output(wf_exc.message, tool_name="write_file", status="error")
    assert wf_out is not None
    assert wf_out.category == "timeout" and wf_out.uncertain_mutation is True

    ef_out = classify_tool_output(
        "Error [timeout]: Operation timed out (TimeoutError).",
        tool_name="edit_file",
        status="error",
    )
    assert ef_out is not None
    assert ef_out.category == "timeout" and ef_out.uncertain_mutation is True

    # Non-mutating tool timeout is NOT an uncertain mutation
    rf_exc = sanitize_tool_exception(TimeoutError("read stall"), tool_name="read_file")
    assert rf_exc.category == "timeout" and rf_exc.uncertain_mutation is False

    rf_out = classify_tool_output(rf_exc.message, tool_name="read_file", status="error")
    assert rf_out is not None
    assert rf_out.category == "timeout" and rf_out.uncertain_mutation is False

    # Existing terminal timeout preserves uncertain_mutation=True
    term_out = classify_tool_output(
        "Status: timeout\nExit code: N/A\nError: command timed out after 1s and was terminated.",
        tool_name="terminal",
    )
    assert term_out is not None
    assert term_out.category == "timeout" and term_out.uncertain_mutation is True

    orig_cwd = Path.cwd()
    try:
        # Graph-level: terminal timeout aborts trailing runnable call with batch_aborted
        sleep_cmd = f'"{sys.executable}" -c "import time; time.sleep(5)"'
        agent1, _wd1, _ = _setup_agent(
            tmp_path / "term_to",
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "terminal", "args": {"commands": sleep_cmd, "timeout_seconds": 1}, "id": "term_to_1"},
                        {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "trail_read_2"},
                    ],
                ),
                AIMessage(content="Terminal timed out cleanly."),
            ],
        )
        cfg1: RunnableConfig = {"configurable": {"thread_id": "term-timeout-batch"}}
        paused1 = agent1.claude_code.invoke({"messages": [HumanMessage(content="run")]}, cfg1)
        assert "__interrupt__" in paused1
        res1 = agent1.claude_code.invoke(Command(resume=["yes"]), cfg1)
        tmsgs1 = [m for m in res1["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tmsgs1] == ["term_to_1", "trail_read_2"]
        assert tmsgs1[0].status == "error" and "Status: timeout" in str(tmsgs1[0].content)
        assert tmsgs1[1].status == "error" and "batch_aborted" in str(tmsgs1[1].content)

        # Graph-level: write_file raising TimeoutError aborts trailing call, whereas read_file TimeoutError allows trailing call
        agent2, _wd2, _ = _setup_agent(
            tmp_path / "wf_to",
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "a.txt", "text": "hi"}, "id": "wf_to_1"},
                        {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "trail_read_3"},
                    ],
                ),
                AIMessage(content="Stopped after write timeout."),
            ],
        )
        monkeypatch.setattr(
            agent2.write_file,
            "func",
            lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("disk write timeout")),
        )
        cfg2: RunnableConfig = {"configurable": {"thread_id": "wf-timeout-batch"}}
        paused2 = agent2.claude_code.invoke({"messages": [HumanMessage(content="write")]}, cfg2)
        res2 = agent2.claude_code.invoke(Command(resume=["yes"]), cfg2)
        tmsgs2 = [m for m in res2["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tmsgs2] == ["wf_to_1", "trail_read_3"]
        assert tmsgs2[0].status == "error" and "timeout" in str(tmsgs2[0].content).lower()
        assert tmsgs2[1].status == "error" and "batch_aborted" in str(tmsgs2[1].content)
    finally:
        os.chdir(orig_cwd)


def test_human_review_all_denied_normalizes_whitespace_id_and_invalid_entries_fail_safely(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        # 1. Valid ID with surrounding whitespace normalized in all-denied HITL branch
        ws_ai = AIMessage.model_construct(
            content="",
            tool_calls=[
                {
                    "name": "write_file",
                    "args": {"file_path": "denied_ws.txt", "text": "no"},
                    "id": "  ws_deny_1  ",
                }
            ],
        )
        agent1, wd1, _ = _setup_agent(
            tmp_path / "ws_deny",
            monkeypatch,
            [ws_ai, AIMessage(content="Denied whitespace ID call.")],
        )
        cfg1: RunnableConfig = {"configurable": {"thread_id": "ws-id-deny"}}
        paused = agent1.claude_code.invoke({"messages": [HumanMessage(content="write")]}, cfg1)
        assert "__interrupt__" in paused
        assert paused["__interrupt__"][0].value[0]["id"] == "ws_deny_1"

        resumed = agent1.claude_code.invoke(Command(resume=["no"]), cfg1)
        assert not (wd1 / "denied_ws.txt").exists()
        tmsgs = [m for m in resumed["messages"] if isinstance(m, ToolMessage)]
        assert len(tmsgs) == 1
        assert tmsgs[0].tool_call_id == "ws_deny_1"
        assert "said no" in str(tmsgs[0].content).lower()

        # 2. Non-mapping tool_call entry reaches safe tool_call_error path
        nonmap_ai = AIMessage.model_construct(content="", tool_calls=["not-a-dict"])
        agent2, _wd2, _ = _setup_agent(tmp_path / "nonmap", monkeypatch, [nonmap_ai])
        res_nonmap = agent2.claude_code.invoke(
            {"messages": [HumanMessage(content="nonmap")]},
            {"configurable": {"thread_id": "nonmap-thread"}},
        )
        assert "__interrupt__" not in res_nonmap
        assert not any(isinstance(m, ToolMessage) for m in res_nonmap["messages"])
        assert "malformed tool call" in str(res_nonmap["messages"][-1].content).lower()

        # 3. Duplicate call IDs do not execute tools or bypass HITL
        dup_ai = AIMessage.model_construct(
            content="",
            tool_calls=[
                {"name": "write_file", "args": {"file_path": "dup.txt", "text": "1"}, "id": "dup_1"},
                {"name": "read_file", "args": {"file_path": "hello.py"}, "id": "dup_1"},
            ],
        )
        agent3, wd3, _ = _setup_agent(tmp_path / "dup", monkeypatch, [dup_ai])
        res_dup = agent3.claude_code.invoke(
            {"messages": [HumanMessage(content="dup")]},
            {"configurable": {"thread_id": "dup-thread"}},
        )
        assert "__interrupt__" not in res_dup
        assert not (wd3 / "dup.txt").exists()
        assert not any(isinstance(m, ToolMessage) for m in res_dup["messages"])
        assert "malformed tool call" in str(res_dup["messages"][-1].content).lower()
    finally:
        os.chdir(orig_cwd)
