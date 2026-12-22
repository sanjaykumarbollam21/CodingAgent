from __future__ import annotations

import importlib
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import (
    AIMessage,
    ChatMessage,
    FunctionMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from agent.messages import (
    DEFAULT_MAX_CURRENT_TOOL_CHARS,
    DEFAULT_MAX_PROMPT_CHARS,
    MESSAGE_FRAMING_OVERHEAD_CHARS,
    MessageGroup,
    PromptBudgetError,
    UnsupportedMessageContentError,
    _project_portable_group,
    build_model_messages,
    compact_tool_message,
    estimate_message_chars,
    group_messages_into_turns,
)


def _setup_agent(tmp_path: Path, monkeypatch, side_effect):
    import langchain.chat_models as lcm

    import config as cfg_mod

    workdir = tmp_path / "my_project"
    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=workdir,
        google_api_key="FAKE_MSG_KEY_999",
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
    return skyre, workdir, bound_model


def test_estimate_message_chars_supports_all_content_and_tool_call_shapes() -> None:
    plain = HumanMessage(content="hello")
    assert estimate_message_chars(plain) == 5 + MESSAGE_FRAMING_OVERHEAD_CHARS

    blocks = AIMessage(content=[{"type": "text", "text": "part1"}, "part2"])
    assert estimate_message_chars(blocks) >= len("part1\npart2") + MESSAGE_FRAMING_OVERHEAD_CHARS

    small_ai = AIMessage(
        content="",
        tool_calls=[{"name": "write_file", "args": {"file_path": "a.py", "text": "short"}, "id": "c1"}],
    )
    huge_ai = AIMessage(
        content="",
        tool_calls=[{"name": "write_file", "args": {"file_path": "a.py", "text": "x" * 2000}, "id": "c1"}],
    )
    assert estimate_message_chars(huge_ai) - estimate_message_chars(small_ai) >= 1990

    unusual = HumanMessage.model_construct(content={"unexpected": 123})  # type: ignore[arg-type]
    assert estimate_message_chars(unusual) > MESSAGE_FRAMING_OVERHEAD_CHARS


def test_deterministic_oldest_first_retention_max_turns_and_ordering() -> None:
    sys_msg = SystemMessage(content="System prompt")
    messages = []
    for idx in range(1, 7):
        messages.append(HumanMessage(content=f"Turn {idx} question"))
        messages.append(AIMessage(content=f"Turn {idx} answer"))

    # Max retained turns = 3 -> retains Turn 4, Turn 5, Turn 6 in chronological order
    proj_turns = build_model_messages(
        sys_msg,
        messages,
        max_prompt_chars=50000,
        safety_margin_chars=500,
        max_retained_turns=3,
    )
    assert proj_turns[0] is sys_msg
    assert [m.content for m in proj_turns[1:]] == [
        "Turn 4 question",
        "Turn 4 answer",
        "Turn 5 question",
        "Turn 5 answer",
        "Turn 6 question",
        "Turn 6 answer",
    ]
    assert isinstance(proj_turns[1], HumanMessage)

    # Tight char budget drops older complete turns deterministically while keeping latest turn
    proj_budget = build_model_messages(
        sys_msg,
        messages,
        max_prompt_chars=650,
        safety_margin_chars=50,
        max_retained_turns=12,
    )
    assert proj_budget[0] is sys_msg
    assert isinstance(proj_budget[1], HumanMessage)
    assert proj_budget[-2].content == "Turn 6 question"
    assert proj_budget[-1].content == "Turn 6 answer"
    assert sum(estimate_message_chars(m) for m in proj_budget) + 50 <= 650

    # Deterministic repeatability
    assert proj_budget == build_model_messages(
        sys_msg,
        messages,
        max_prompt_chars=650,
        safety_margin_chars=50,
        max_retained_turns=12,
    )


def test_tool_call_grouping_and_malformed_history_handling() -> None:
    sys_msg = SystemMessage(content="Sys")
    orphan_early = ToolMessage(content="orphan", tool_call_id="missing_call")

    # Multi-call valid batch in Turn 1
    ai_t1 = AIMessage(
        content="",
        tool_calls=[
            {"name": "read_file", "args": {"file_path": "a.py"}, "id": "c1"},
            {"name": "glob_search", "args": {"pattern": "*.py"}, "id": "c2"},
        ],
    )
    res_c1 = ToolMessage(content="a content", tool_call_id="c1", name="read_file")
    res_c2 = ToolMessage(content="a.py", tool_call_id="c2", name="glob_search")

    # Turn 2 has historical incomplete AI tool_calls (missing result) + orphan ToolMessage
    ai_incomplete_hist = AIMessage(
        content="",
        tool_calls=[{"name": "terminal", "args": {"commands": "pytest"}, "id": "c_abandoned"}],
    )
    # Turn 3 has duplicate tool_call_id (malformed)
    ai_dup = AIMessage(
        content="",
        tool_calls=[
            {"name": "read_file", "args": {"file_path": "x"}, "id": "dup"},
            {"name": "read_file", "args": {"file_path": "y"}, "id": "dup"},
        ],
    )
    res_dup = ToolMessage(content="bad", tool_call_id="dup")

    # Active Turn 4 ends with valid incomplete AI tool_call awaiting execution
    ai_active_tail = AIMessage(
        content="",
        tool_calls=[{"name": "write_file", "args": {"file_path": "out.txt", "text": "ok"}, "id": "c_tail"}],
    )

    history = [
        orphan_early,
        HumanMessage(content="Turn 1"),
        ai_t1,
        res_c1,
        res_c2,
        AIMessage(content="Turn 1 done"),
        HumanMessage(content="Turn 2"),
        ai_incomplete_hist,
        ToolMessage(content="wrong_id", tool_call_id="bogus"),
        HumanMessage(content="Turn 3"),
        ai_dup,
        res_dup,
        HumanMessage(content="Turn 4"),
        ai_active_tail,
    ]

    projected = build_model_messages(
        sys_msg,
        history,
        max_prompt_chars=20000,
        safety_margin_chars=500,
    )
    ids_present = [getattr(m, "tool_call_id", None) for m in projected if isinstance(m, ToolMessage)]
    assert ids_present == ["c1", "c2"]
    ai_call_ids = [
        c["id"]
        for m in projected
        if isinstance(m, AIMessage) and m.tool_calls
        for c in m.tool_calls
    ]
    assert ai_call_ids == ["c1", "c2", "c_tail"]
    assert all(m.content != "orphan" and m.content != "wrong_id" for m in projected)

    # Active tail with HALF-answered multi-call batch is malformed and excluded safely
    partial_tail = [
        HumanMessage(content="Partial"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "read_file", "args": {"file_path": "a.py"}, "id": "p1"},
                {"name": "read_file", "args": {"file_path": "b.py"}, "id": "p2"},
            ],
        ),
        ToolMessage(content="only p1", tool_call_id="p1"),
    ]
    turns_partial = group_messages_into_turns(partial_tail)
    assert len(turns_partial[0].all_messages()) == 1  # only HumanMessage retained safely


def test_tool_message_compaction_preserves_metadata_errors_and_originals() -> None:
    original_content = (
        "START_OUTPUT line 1\n"
        + ("middle filler line\n" * 80)
        + "Error: database connection failed on port 5432\n"
        + ("more filler\n" * 40)
        + "FINAL_LINE Exit code: 1"
    )
    orig_msg = ToolMessage(
        content=original_content,
        tool_call_id="call_err_1",
        name="terminal",
        id="msg_orig_1",
    )

    compacted = compact_tool_message(orig_msg, max_chars=320)
    assert compacted is not orig_msg
    assert orig_msg.content == original_content  # Original never mutated
    assert len(str(compacted.content)) <= 320
    assert compacted.tool_call_id == "call_err_1"
    assert compacted.name == "terminal"
    assert compacted.id == "msg_orig_1"
    assert "compacted" in str(compacted.content).lower()
    assert "Error: database connection failed" in str(compacted.content)
    assert "Exit code: 1" in str(compacted.content)

    # Earlier current-turn ToolMessages are compacted before newest ToolMessage
    sys_msg = SystemMessage(content="Sys")
    cur_turn = [
        HumanMessage(content="Debug this"),
        AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "old.py"}, "id": "t_old"}]),
        ToolMessage(content="OLD_HEAD\n" + ("a" * 1200) + "\nOLD_TAIL", tool_call_id="t_old", name="read_file"),
        AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "new.py"}, "id": "t_new"}]),
        ToolMessage(content="NEW_EXACT_SHORT_OUTPUT", tool_call_id="t_new", name="read_file"),
    ]
    projected = build_model_messages(
        sys_msg,
        cur_turn,
        max_prompt_chars=1200,
        safety_margin_chars=100,
        compact_tool_chars=250,
        max_current_tool_chars=2000,
    )
    tmsgs = [m for m in projected if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tmsgs] == ["t_old", "t_new"]
    assert "compacted" in str(tmsgs[0].content).lower()
    assert str(tmsgs[1].content) == "NEW_EXACT_SHORT_OUTPUT"  # newest kept verbatim
    assert "a" * 1200 in str(cur_turn[2].content)  # checkpoint original intact


def test_budget_safeguards_and_fail_safe_errors() -> None:
    small_sys = SystemMessage(content="Sys")
    big_sys = SystemMessage(content="S" * 1000)

    # 1. Safety margin >= max_prompt_chars fails safely
    with pytest.raises(PromptBudgetError):
        build_model_messages(small_sys, [HumanMessage(content="hi")], max_prompt_chars=500, safety_margin_chars=500)

    # 2. Oversized system prompt fails safely without truncation or budget overrun
    with pytest.raises(PromptBudgetError):
        build_model_messages(big_sys, [HumanMessage(content="hi")], max_prompt_chars=800, safety_margin_chars=100)

    # 3. Oversized current HumanMessage fails safely without silently dropping it or exceeding budget
    with pytest.raises(PromptBudgetError):
        build_model_messages(
            small_sys,
            [HumanMessage(content="H" * 1500)],
            max_prompt_chars=1000,
            safety_margin_chars=100,
        )

    # 4. System prompt near budget leaves small room; prior turns drop cleanly while current turn stays within budget
    projected = build_model_messages(
        SystemMessage(content="S" * 350),
        [
            HumanMessage(content="Old " + "x" * 200),
            AIMessage(content="Old reply"),
            HumanMessage(content="New hi"),
        ],
        max_prompt_chars=700,
        safety_margin_chars=100,
    )
    assert [m.content for m in projected[1:]] == ["New hi"]
    assert sum(estimate_message_chars(m) for m in projected) + 100 <= 700


def test_coding_agent_checkpoint_immutability_planning_hitl_and_clear(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    seen_projections: list[list] = []
    try:
        big_file_text = "LINE_START\n" + ("payload = 1234567890\n" * 600) + "LINE_END\n"

        def fake_invoke(messages):
            seen_projections.append(list(messages))
            last_h = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
            last_m = messages[-1]

            if last_h and last_h.content == "Turn 1 plan + read":
                if isinstance(last_m, HumanMessage):
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "create_plan", "args": {"goal": "Manage context", "steps": ["Read big file", "Edit output"]}, "id": "p_1"},
                            {"name": "read_file", "args": {"file_path": "big.py"}, "id": "r_big"},
                        ],
                    )
                return AIMessage(content="Read big file cleanly.")

            if last_h and last_h.content == "Turn 2 write":
                if isinstance(last_m, HumanMessage):
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "write_file", "args": {"file_path": "note.txt", "text": "saved"}, "id": "w_1"},
                        ],
                    )
                return AIMessage(content="Wrote note safely.")

            return AIMessage(content="Final reply.")

        agent, workdir, _ = _setup_agent(tmp_path, monkeypatch, fake_invoke)
        (workdir / "big.py").write_text(big_file_text, encoding="utf-8")

        # Lower max_prompt_chars + compact_tool_chars via skyre.build_model_messages wrapper
        # only for Turn 2+ inspection? Keep defaults on Turn 1 & verify compaction with tight bound via monkeypatch!
        orig_builder = agent.build_model_messages

        def bounded_builder(sys_msg, msgs, **kwargs):
            return orig_builder(
                sys_msg,
                msgs,
                max_prompt_chars=DEFAULT_MAX_PROMPT_CHARS,
                compact_tool_chars=300,
                max_current_tool_chars=DEFAULT_MAX_CURRENT_TOOL_CHARS,
                **kwargs,
            )

        monkeypatch.setattr(agent, "build_model_messages", bounded_builder)

        cfg: RunnableConfig = {"configurable": {"thread_id": "msg-int"}}
        res1 = agent.claude_code.invoke({"messages": [HumanMessage(content="Turn 1 plan + read")]}, cfg)
        assert res1["task_plan"]["goal"] == "Manage context"

        # Turn 2 hits HITL for write_file, sees Turn 1 ToolMessage COMPACTED in projection,
        # while checkpointed state['messages'] keeps full verbatim big_file_text!
        paused = agent.claude_code.invoke({"messages": [HumanMessage(content="Turn 2 write")]}, cfg)
        assert "__interrupt__" in paused
        agent.claude_code.invoke(Command(resume=["yes"]), cfg)
        assert (workdir / "note.txt").read_text(encoding="utf-8") == "saved"

        # Check projection seen at Turn 2 start had compacted big.py AND intact task_plan in SystemMessage!
        turn2_input = seen_projections[2]
        assert "Goal: Manage context" in str(turn2_input[0].content)
        compacted_big = next(m for m in turn2_input if isinstance(m, ToolMessage) and m.tool_call_id == "r_big")
        assert "compacted" in str(compacted_big.content).lower()
        assert len(str(compacted_big.content)) <= 300

        # Checkpointed state['messages'] retains full verbatim original big.py content!
        ckpt_msgs = agent.claude_code.get_state(cfg).values["messages"]
        orig_big = next(m for m in ckpt_msgs if isinstance(m, ToolMessage) and m.tool_call_id == "r_big")
        assert str(orig_big.content) == big_file_text

        # /clear resets thread cleanly without affecting other threads
        other_cfg: RunnableConfig = {"configurable": {"thread_id": "other-msg"}}
        agent.claude_code.invoke({"messages": [HumanMessage(content="Other turn")]}, other_cfg)
        agent.clear_conversation("msg-int")
        assert agent.claude_code.get_state(cfg).values == {}
        assert len(agent.claude_code.get_state(other_cfg).values["messages"]) == 2
    finally:
        os.chdir(orig_cwd)


def test_compact_tool_message_preserves_verification_and_partial_scan_markers() -> None:
    middle_noise = "\n".join(f"  pkg/leaf_{i:03d}.py -> pkg.leaf_{i:03d}" for i in range(120))
    content = (
        "Change Impact Analysis (Source: explicit paths)\n"
        f"{middle_noise}\n"
        "Partial Scan Warning: results may be incomplete (file limit reached).\n"
        "Result Budget Notice: total results truncated (15 item(s) omitted).\n"
        "Verification pytest failed: 2 failed, 10 passed\n"
        "Tail summary line.\n"
    )
    msg = ToolMessage(content=content, tool_call_id="t_ver", name="impact_analysis")
    compacted = compact_tool_message(msg, max_chars=700)

    c_text = str(compacted.content)
    assert len(c_text) <= 700
    assert "Partial Scan Warning:" in c_text
    assert "Result Budget Notice:" in c_text
    assert "Verification pytest failed" in c_text
    assert msg.content == content  # original untouched


def test_build_model_messages_deduplicates_superseded_outputs_and_tightens_prior_turns() -> None:
    repeated_body = "Repository Python Map\n" + ("  mod_x.py -> mod_x\n" * 80)
    msgs = [
        HumanMessage(content="Turn 1 inspect"),
        AIMessage(
            content="",
            tool_calls=[{"name": "repo_map", "args": {"path": "/"}, "id": "rm_1"}],
        ),
        ToolMessage(content=repeated_body, tool_call_id="rm_1", name="repo_map"),
        AIMessage(content="Inspected repo map."),
        HumanMessage(content="Turn 2 noisy"),
        AIMessage(
            content="",
            tool_calls=[{"name": "read_file", "args": {"file_path": "big.txt"}, "id": "rf_1"}],
        ),
        ToolMessage(content=("NOISE_LINE\n" * 400), tool_call_id="rf_1", name="read_file"),
        AIMessage(content="Read big.txt."),
        HumanMessage(content="Turn 3 current"),
        AIMessage(
            content="",
            tool_calls=[{"name": "repo_map", "args": {"path": "/"}, "id": "rm_2"}],
        ),
        ToolMessage(content=repeated_body, tool_call_id="rm_2", name="repo_map"),
    ]
    sys_msg = SystemMessage(content="System prompt")

    proj1 = build_model_messages(
        sys_msg,
        msgs,
        max_prompt_chars=5200,
        safety_margin_chars=400,
        compact_tool_chars=2500,
        max_current_tool_chars=2500,
    )
    proj2 = build_model_messages(
        sys_msg,
        msgs,
        max_prompt_chars=5200,
        safety_margin_chars=400,
        compact_tool_chars=2500,
        max_current_tool_chars=2500,
    )

    # Deterministic across repeated runs and strictly within budget
    assert [m.content for m in proj1] == [m.content for m in proj2]
    assert sum(estimate_message_chars(m) for m in proj1) + 400 <= 5200

    # Current turn keeps its ToolMessage intact (bounded by max_current_tool_chars)
    t_map = {m.tool_call_id: m for m in proj1 if isinstance(m, ToolMessage)}
    assert "rm_2" in t_map
    assert "Repository Python Map" in str(t_map["rm_2"].content)
    assert str(t_map["rm_2"].content) == repeated_body

    # Superseded Turn 1 repo_map is compacted to a pointer while keeping valid pairing
    assert "rm_1" in t_map
    assert "superseded by newer result" in str(t_map["rm_1"].content).lower()

    # Turn 2 noisy ToolMessage was tightened to fit within history_budget
    assert "rf_1" in t_map
    assert "compacted" in str(t_map["rf_1"].content).lower()


def test_build_model_messages_oversized_current_human_raises_prompt_budget_error() -> None:
    import pytest

    with pytest.raises(PromptBudgetError):
        build_model_messages(
            SystemMessage(content="Sys"),
            [HumanMessage(content="X" * 2000)],
            max_prompt_chars=1000,
            safety_margin_chars=100,
        )


def test_build_model_messages_dedup_requires_readonly_and_exact_matching_body() -> None:
    body_v1 = "FILE_CONTENT_V1\n" + ("alpha = 1\n" * 40)
    body_v2 = "FILE_CONTENT_V2\n" + ("beta = 2\n" * 40)
    non_ro_body = "PYTEST_RUN_OUTPUT\n" + ("passed test_x\n" * 40)
    msgs = [
        # 1. Identical read_file args, DIFFERENT outputs -> MUST NOT deduplicate
        HumanMessage(content="Turn 1"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "read_file", "args": {"file_path": "app.py"}, "id": "rf_v1"},
                {"name": "run_pytest", "args": {"paths": ["tests"]}, "id": "pt_1"},
            ],
        ),
        ToolMessage(content=body_v1, tool_call_id="rf_v1", name="read_file"),
        ToolMessage(content=non_ro_body, tool_call_id="pt_1", name="run_pytest"),
        AIMessage(content="Saw v1 and pytest."),
        # 2. Current turn has different read_file output + identical non-read-only run_pytest output
        HumanMessage(content="Turn 2"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "read_file", "args": {"file_path": "app.py"}, "id": "rf_v2"},
                {"name": "run_pytest", "args": {"paths": ["tests"]}, "id": "pt_2"},
            ],
        ),
        ToolMessage(content=body_v2, tool_call_id="rf_v2", name="read_file"),
        ToolMessage(content=non_ro_body, tool_call_id="pt_2", name="run_pytest"),
    ]

    proj = build_model_messages(
        SystemMessage(content="Sys"),
        msgs,
        max_prompt_chars=20000,
        safety_margin_chars=1000,
        compact_tool_chars=6000,
    )
    t_map = {m.tool_call_id: m for m in proj if isinstance(m, ToolMessage)}

    # Identical args with different outputs: both retained verbatim
    assert str(t_map["rf_v1"].content) == body_v1
    assert str(t_map["rf_v2"].content) == body_v2
    # Identical outputs from non-read-only tool: neither replaced with duplicate pointer
    assert str(t_map["pt_1"].content) == non_ro_body
    assert str(t_map["pt_2"].content) == non_ro_body
    # Valid AI <-> ToolMessage pairing preserved
    assert [m.tool_call_id for m in proj if isinstance(m, ToolMessage)] == [
        "rf_v1",
        "pt_1",
        "rf_v2",
        "pt_2",
    ]


def test_estimate_message_chars_falls_back_on_unorderable_tool_calls() -> None:
    msg = AIMessage(content="ok")
    msg.tool_calls = [{"name": "custom", "args": {1: "a", "b": 2}, "id": "tc1"}]  # type: ignore[assignment]
    chars = estimate_message_chars(msg)
    assert chars > len("ok")


def test_build_model_messages_portable_projection_and_id_pairing() -> None:
    long_id = "call/with spaces and very long suffix " + ("x" * 40)
    orig_ai = AIMessage(
        content=[
            {"type": "thinking", "thinking": "internal chain"},
            {"type": "text", "text": "Checking file."},
        ],
        tool_calls=[{"name": "read_file", "args": {"file_path": "a.py"}, "id": long_id}],
        additional_kwargs={"thought_signature": "opaque-sig"},
        response_metadata={"model_provider": "google_genai"},
    )
    orig_tool = ToolMessage(
        content="print('hi')",
        tool_call_id=long_id,
        name="read_file",
        additional_kwargs={"provider_extra": 1},
    )
    msgs = [HumanMessage(content="Read a.py"), orig_ai, orig_tool]

    proj = build_model_messages(SystemMessage(content="Sys"), msgs)
    proj_ai = next(m for m in proj if isinstance(m, AIMessage))
    proj_tool = next(m for m in proj if isinstance(m, ToolMessage))

    assert proj_ai.content == "Checking file."
    assert proj_ai.additional_kwargs == {}
    assert proj_ai.response_metadata == {}
    assert len(proj_ai.tool_calls) == 1
    portable_id = proj_ai.tool_calls[0]["id"]
    assert portable_id is not None
    assert len(portable_id) <= 40
    assert proj_tool.tool_call_id == portable_id
    assert proj_tool.additional_kwargs == {}

    # Original checkpoint objects remain completely untouched
    assert orig_ai.additional_kwargs == {"thought_signature": "opaque-sig"}
    assert orig_ai.tool_calls[0]["id"] == long_id
    assert orig_tool.tool_call_id == long_id


def test_build_model_messages_preserves_multimodal_and_rejects_unsupported_content() -> None:
    mm_human = HumanMessage(
        content=[
            {"type": "text", "text": "Inspect screenshot"},
            {"type": "image_url", "image_url": {"url": "https://example.com/ui.png"}},
        ]
    )
    proj = build_model_messages(SystemMessage(content="Sys"), [mm_human])
    assert isinstance(proj[1], HumanMessage)
    assert isinstance(proj[1].content, list)
    assert proj[1].content[1] == {
        "type": "image_url",
        "image_url": {"url": "https://example.com/ui.png"},
    }

    bad_ai = AIMessage(content=[{"type": "audio", "data": "base64"}])
    with pytest.raises(UnsupportedMessageContentError, match="audio"):
        build_model_messages(SystemMessage(content="Sys"), [HumanMessage(content="hi"), bad_ai])


def test_build_model_messages_duplicate_ids_across_groups_and_tool_use_checks() -> None:
    # 1. Duplicate tool_call_id across separate turns/groups stays paired cleanly
    msgs = [
        HumanMessage(content="Turn 1"),
        AIMessage(
            content=[
                {"type": "tool_use", "id": "dup_1", "name": "read_file", "input": {"file_path": "a.py"}},
                {"type": "text", "text": "Reading a.py"},
            ],
            tool_calls=[{"name": "read_file", "args": {"file_path": "a.py"}, "id": "dup_1"}],
        ),
        ToolMessage(content="a", tool_call_id="dup_1", name="read_file"),
        HumanMessage(content="Turn 2"),
        AIMessage(
            content="",
            tool_calls=[{"name": "read_file", "args": {"file_path": "b.py"}, "id": "dup_1"}],
        ),
        ToolMessage(content="b", tool_call_id="dup_1", name="read_file"),
    ]
    proj = build_model_messages(SystemMessage(content="Sys"), msgs)
    ai_msgs = [m for m in proj if isinstance(m, AIMessage)]
    tool_msgs = [m for m in proj if isinstance(m, ToolMessage)]
    assert len(ai_msgs) == 2 and len(tool_msgs) == 2
    assert ai_msgs[0].tool_calls[0]["id"] == "dup_1"
    assert tool_msgs[0].tool_call_id == "dup_1"
    assert ai_msgs[1].tool_calls[0]["id"] != "dup_1"
    assert tool_msgs[1].tool_call_id == ai_msgs[1].tool_calls[0]["id"]

    # 2. Unrepresented tool_use block in AIMessage.content is rejected
    unrep_ai = AIMessage(
        content=[{"type": "tool_use", "id": "ghost_1", "name": "terminal", "input": {"command": "ls"}}],
        tool_calls=[],
    )
    with pytest.raises(UnsupportedMessageContentError, match="tool_use"):
        build_model_messages(SystemMessage(content="Sys"), [HumanMessage(content="hi"), unrep_ai])


def test_portable_projection_tool_message_blocks_non_human_ai_and_empty_id() -> None:
    # 1. ToolMessage list-of-blocks with valid image_url and unsupported blocks
    tm_ok = ToolMessage(
        content=[
            {"type": "text", "text": "Preview:"},
            {"type": "image_url", "image_url": {"url": "https://example.com/p.png"}},
        ],
        tool_call_id="tc_ok",
        name="screenshot",
    )
    proj_tm = build_model_messages(
        SystemMessage(content="Sys"),
        [
            HumanMessage(content="shot"),
            AIMessage(content="", tool_calls=[{"name": "screenshot", "args": {}, "id": "tc_ok"}]),
            tm_ok,
        ],
    )
    assert isinstance(proj_tm[-1], ToolMessage)
    assert isinstance(proj_tm[-1].content, list)
    assert isinstance(proj_tm[-1].content[1], dict)
    assert proj_tm[-1].content[1]["type"] == "image_url"

    tm_bad = ToolMessage(
        content=[{"type": "file", "data": "opaque"}],
        tool_call_id="tc_bad",
        name="read_file",
    )
    with pytest.raises(UnsupportedMessageContentError, match="file"):
        build_model_messages(
            SystemMessage(content="Sys"),
            [
                HumanMessage(content="read"),
                AIMessage(content="", tool_calls=[{"name": "read_file", "args": {}, "id": "tc_bad"}]),
                tm_bad,
            ],
        )

    # 2. ChatMessage metadata stripped; unsupported FunctionMessage rejected
    chat_msg = ChatMessage(
        role="assistant",
        content="Note",
        additional_kwargs={"provider_extra": "secret"},
        response_metadata={"provider": "x"},
    )
    proj_chat = build_model_messages(
        SystemMessage(content="Sys"),
        [HumanMessage(content="hi"), chat_msg],
    )
    assert isinstance(proj_chat[-1], ChatMessage)
    assert proj_chat[-1].additional_kwargs == {}
    assert proj_chat[-1].response_metadata == {}
    assert chat_msg.additional_kwargs == {"provider_extra": "secret"}

    fn_msg = FunctionMessage(name="legacy", content="x")
    with pytest.raises(UnsupportedMessageContentError, match="FunctionMessage"):
        build_model_messages(SystemMessage(content="Sys"), [HumanMessage(content="hi"), fn_msg])

    # 3. Direct _project_portable_group rejects empty tool_call_id
    empty_id_ai = AIMessage(content="", tool_calls=[{"name": "read_file", "args": {}, "id": "  "}])
    with pytest.raises(PromptBudgetError, match="missing a non-empty id"):
        _project_portable_group(MessageGroup(messages=(empty_id_ai,), is_human=False), set())
