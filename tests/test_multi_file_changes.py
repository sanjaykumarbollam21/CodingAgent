"""Phase 13.3 coordinated multi-file code change integration tests."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import langchain.chat_models as lcm
from langchain_core.messages import AIMessage

import config as cfg_mod
import skyre as agent
import tools.verification as tv


def _setup_multi_file_workspace(
    tmp_path: Path, monkeypatch, repo: Path
) -> MagicMock:
    monkeypatch.setattr(agent, "load_config", cfg_mod.load_config)
    monkeypatch.setattr(agent, "BASE_DIR", tmp_path)
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyMultiFileTestKey123456")
    bound_mock = MagicMock()
    model_mock = MagicMock()
    model_mock.bind_tools.return_value = bound_mock
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: model_mock)
    monkeypatch.setattr(agent, "init_chat_model", lambda *_a, **_kw: model_mock)
    monkeypatch.setattr(agent, "CONFIG", None)
    monkeypatch.setattr(agent, "model", None)
    agent.configure_workspace(repo)
    return bound_mock


def test_phase13_3_planned_multi_file_changes_preservation_verification_and_rollback(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "multi_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()

    (repo / "src" / "pricing.py").write_text(
        "# Preserve header comment\n"
        "def compute_total(price: float, tax: float = 0.1) -> float:\n"
        "    return round(price + tax, 2)\n\n"
        "def unrelated_helper() -> str:\n"
        "    return 'keep-me'\n",
        encoding="utf-8",
    )
    (repo / "src" / "checkout.py").write_text(
        "from src.pricing import compute_total\n\n"
        "def checkout_summary(price: float) -> str:\n"
        "    return f'Total: {compute_total(price)}'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_checkout.py").write_text(
        "from src.checkout import checkout_summary\n\n"
        "def test_checkout_summary():\n"
        "    assert checkout_summary(10.0) == 'Total: 10.1'\n",
        encoding="utf-8",
    )
    (repo / "notes.txt").write_text("Unrelated user notes.\n", encoding="utf-8")

    bound_mock = _setup_multi_file_workspace(tmp_path, monkeypatch, repo)
    cfg = agent.build_run_config(thread_id="mf-plan-1")
    other_cfg = agent.build_run_config(thread_id="mf-other")

    # Scripted multi-file workflow:
    # 1. create_plan with dependent steps
    # 2. Cannot skip prerequisite (update_plan_step on step-2 while step-1 pending -> error)
    # 3. Complete step-1 (edit src/pricing.py), then edit src/checkout.py + tests/test_checkout.py
    # 4. Run verify_syntax + run_pytest
    bound_mock.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "mf_p1",
                    "name": "create_plan",
                    "args": {
                        "goal": "Support discount_rate in compute_total and checkout_summary",
                        "steps": [
                            {
                                "id": "step-1",
                                "title": "Update compute_total in src/pricing.py",
                                "target_files": ["src/pricing.py"],
                            },
                            {
                                "id": "step-2",
                                "title": "Update checkout_summary and test",
                                "depends_on": ["step-1"],
                                "target_files": ["src/checkout.py", "tests/test_checkout.py"],
                            },
                        ],
                    },
                }
            ],
        ),
        # Attempt out-of-order step-2 transition (must be rejected by planning dependency check)
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "mf_bad_order",
                    "name": "update_plan_step",
                    "args": {"step_id": "step-2", "status": "in_progress"},
                }
            ],
        ),
        # Edit src/pricing.py (HITL)
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "mf_e1",
                    "name": "edit_file",
                    "args": {
                        "file_path": "src/pricing.py",
                        "old_text": "def compute_total(price: float, tax: float = 0.1) -> float:\n    return round(price + tax, 2)",
                        "new_text": "def compute_total(price: float, tax: float = 0.1, discount: float = 0.0) -> float:\n    return round(max(0.0, price - discount) + tax, 2)",
                    },
                }
            ],
        ),
        # Mark step-1 completed, then edit src/checkout.py and tests/test_checkout.py
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "mf_u1",
                    "name": "update_plan_step",
                    "args": {"step_id": "step-1", "status": "completed"},
                },
                {
                    "id": "mf_u2",
                    "name": "update_plan_step",
                    "args": {"step_id": "step-2", "status": "in_progress"},
                },
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "mf_e2",
                    "name": "edit_file",
                    "args": {
                        "file_path": "src/checkout.py",
                        "old_text": "def checkout_summary(price: float) -> str:\n    return f'Total: {compute_total(price)}'",
                        "new_text": "def checkout_summary(price: float, discount: float = 0.0) -> str:\n    return f'Total: {compute_total(price, discount=discount)}'",
                    },
                },
                {
                    "id": "mf_e3",
                    "name": "edit_file",
                    "args": {
                        "file_path": "tests/test_checkout.py",
                        "old_text": "assert checkout_summary(10.0) == 'Total: 10.1'",
                        "new_text": "assert checkout_summary(10.0, discount=2.0) == 'Total: 8.1'",
                    },
                },
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                {"id": "mf_syn", "name": "verify_syntax", "args": {"paths": ["src", "tests"]}},
            ],
        ),
        AIMessage(content="Updated pricing, checkout, and tests; syntax verified."),
    ]

    r1 = agent.run_turn_service("Implement discount support across pricing, checkout, and tests", cfg)
    assert r1.status == "interrupted"
    assert r1.pending_approvals[0]["id"] == "mf_e1"

    r2 = agent.resume_turn_service(cfg, decisions={"mf_e1": "yes"})
    assert r2.status == "interrupted"
    assert {p["id"] for p in r2.pending_approvals} == {"mf_e2", "mf_e3"}

    r3 = agent.resume_turn_service(cfg, decisions={"mf_e2": "yes", "mf_e3": "yes"})
    assert r3.status == "completed"

    # Verify edits applied and unrelated content preserved
    pricing_text = (repo / "src" / "pricing.py").read_text(encoding="utf-8")
    assert "# Preserve header comment" in pricing_text
    assert "def unrelated_helper() -> str:" in pricing_text
    assert "discount: float = 0.0" in pricing_text
    assert "discount=discount" in (repo / "src" / "checkout.py").read_text(encoding="utf-8")
    assert "discount=2.0" in (repo / "tests" / "test_checkout.py").read_text(encoding="utf-8")
    assert (repo / "notes.txt").read_text(encoding="utf-8") == "Unrelated user notes.\n"

    # Verify out-of-order dependency error was surfaced in messages
    assert any(
        "prerequisite step(s) remain incomplete: step-1" in str(getattr(m, "content", ""))
        for m in r3.messages
    )

    # Change tracking & report reflect all 3 modified files; other thread remains isolated
    changes_state = agent._load_turn_change_state(cfg)
    assert {rec.rel_path for rec in changes_state.changes} == {
        "src/pricing.py",
        "src/checkout.py",
        "tests/test_checkout.py",
    }
    assert agent._load_turn_change_state(other_cfg).changes == ()
    assert agent.get_thread_plan(other_cfg) is None

    # Mocked pytest verification passes on updated workspace
    fake_proc = MagicMock()
    fake_proc.returncode = 0
    fake_proc.poll.return_value = 0
    import io

    fake_proc.stdout = io.BytesIO(b"1 passed in 0.01s\n")
    fake_proc.stderr = io.BytesIO(b"")
    fake_proc.wait.return_value = 0
    with patch.object(subprocess, "Popen", return_value=fake_proc):
        pt_res = tv.run_pytest_verification(repo, paths=["tests/test_checkout.py"])
    assert pt_res.outcome == "passed"

    # Rollback preview & execution safely revert src/pricing.py without touching other files
    rb_prev = agent.preview_rollback_service(cfg, "src/pricing.py")
    assert rb_prev.allowed is True
    rb_exec = agent.execute_rollback_service(cfg, "src/pricing.py")
    assert rb_exec.ok is True
    assert "discount: float = 0.0" not in (repo / "src" / "pricing.py").read_text(encoding="utf-8")
    assert "discount=discount" in (repo / "src" / "checkout.py").read_text(encoding="utf-8")


def test_phase13_3_path_escape_denial_and_partial_failure_without_duplicate_exec(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "partial_repo"
    repo.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("OUTSIDE = True\n", encoding="utf-8")

    (repo / "a.py").write_text("VAL = 1\n", encoding="utf-8")
    (repo / "b.py").write_text("OTHER = 2\n", encoding="utf-8")
    (repo / "denied.py").write_text("KEEP = True\n", encoding="utf-8")

    bound_mock = _setup_multi_file_workspace(tmp_path, monkeypatch, repo)
    cfg = agent.build_run_config(thread_id="mf-partial-1")

    # 1. Path escape rejected without modifying outside.py; denied.py untouched when denied
    bound_mock.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "esc_1",
                    "name": "edit_file",
                    "args": {
                        "file_path": "../outside.py",
                        "old_text": "OUTSIDE = True",
                        "new_text": "OUTSIDE = False",
                    },
                },
                {
                    "id": "deny_b",
                    "name": "edit_file",
                    "args": {
                        "file_path": "denied.py",
                        "old_text": "KEEP = True",
                        "new_text": "KEEP = False",
                    },
                },
            ],
        ),
    ]
    r_esc = agent.run_turn_service("try escape and denied", cfg)
    assert r_esc.status == "interrupted"
    # Note: ../outside.py is still presented or rejected by edit_file; deny both cleanly
    r_esc_done = agent.resume_turn_service(cfg, decisions={"esc_1": "yes", "deny_b": "no"})
    assert r_esc_done.status == "completed"
    assert outside.read_text(encoding="utf-8") == "OUTSIDE = True\n"
    assert (repo / "denied.py").read_text(encoding="utf-8") == "KEEP = True\n"

    # 2. Partial failure in a 2-file batch: a.py succeeds (once), b.py fails with edit_mismatch
    a_writes = 0
    orig_edit_tool = next(t for t in agent.TOOLS if t.name == "edit_file")
    import tools.filesystem as tfs

    orig_atomic = tfs._atomic_write_text

    def _count_a_writes(target: Path, *args, **kwargs):
        nonlocal a_writes
        if target.name == "a.py":
            a_writes += 1
        return orig_atomic(target, *args, **kwargs)

    monkeypatch.setattr(tfs, "_atomic_write_text", _count_a_writes)
    _ = orig_edit_tool  # keep reference clarity

    bound_mock.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "pf_a",
                    "name": "edit_file",
                    "args": {"file_path": "a.py", "old_text": "VAL = 1", "new_text": "VAL = 10"},
                },
                {
                    "id": "pf_b_bad",
                    "name": "edit_file",
                    "args": {"file_path": "b.py", "old_text": "NONEXISTENT = 999", "new_text": "OTHER = 20"},
                },
            ],
        ),
        # Follow-up LLM response recovers by fixing b.py without re-editing a.py
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "pf_b_ok",
                    "name": "edit_file",
                    "args": {"file_path": "b.py", "old_text": "OTHER = 2", "new_text": "OTHER = 20"},
                },
            ],
        ),
        AIMessage(content="a.py updated first; recovered b.py mismatch and updated b.py."),
    ]
    r_pf1 = agent.run_turn_service("update a.py and b.py", cfg)
    assert r_pf1.status == "interrupted"
    r_pf2 = agent.resume_turn_service(cfg, decisions={"pf_a": "yes", "pf_b_bad": "yes"})
    # a.py succeeded on disk, b.py failed -> follow-up requests pf_b_ok
    assert r_pf2.status == "interrupted"
    assert (repo / "a.py").read_text(encoding="utf-8") == "VAL = 10\n"
    assert (repo / "b.py").read_text(encoding="utf-8") == "OTHER = 2\n"
    assert a_writes == 1

    # Approve pf_b_ok; verify a.py is NOT written a second time
    r_pf3 = agent.resume_turn_service(cfg, decisions={"pf_b_ok": "yes"})
    assert r_pf3.status == "completed"
    assert a_writes == 1
    assert (repo / "b.py").read_text(encoding="utf-8") == "OTHER = 20\n"

    report = agent.get_thread_report(cfg)
    assert "a.py" in report and "b.py" in report
    assert os.path.exists(repo / "a.py") and os.path.exists(repo / "b.py")
