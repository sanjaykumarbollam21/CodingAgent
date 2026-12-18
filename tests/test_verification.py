"""Comprehensive unit and security tests for Phase 8C.1 (`tools/verification.py`)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import verification as ver
from tools.verification import (
    MAX_DIAGNOSTIC_MESSAGE_CHARS,
    MAX_DIAGNOSTIC_PATH_CHARS,
    MAX_DIAGNOSTICS_PER_CHECK,
    MAX_DIAGNOSTICS_PER_SUITE,
    MAX_VERIFY_EXCERPT_CHARS,
    MAX_VERIFY_OUTPUT_CHARS,
    VerificationCheckResult,
    VerificationDiagnostic,
    VerificationSuiteResult,
    create_verification_tools,
    derive_suite_status,
    diagnose_verification_output,
    format_verification_check,
    format_verification_suite,
    parse_pyright_json,
    parse_pytest_output,
    parse_ruff_json,
    run_verify_syntax,
)


def _get_tool(tools_list, name: str):
    return next(t for t in tools_list if t.name == name)


# ---------------------------------------------------------------------------
# 1. Data model validation, immutability, bounds & serialization round-trips
# ---------------------------------------------------------------------------


def test_diagnostic_validation_immutability_and_roundtrip() -> None:
    d = VerificationDiagnostic(
        category="syntax_error",
        file_path="pkg\\mod.py",
        line=12,
        col=4,
        code="SyntaxError",
        message="  invalid syntax\r\nwith control \x07char  ",
    )
    assert d.file_path == "pkg/mod.py"
    assert d.line == 12
    assert d.col == 4
    assert "\x07" not in d.message
    assert len(d.fingerprint) == 16

    with pytest.raises(FrozenInstanceError):
        d.line = 99  # type: ignore[misc]

    restored = VerificationDiagnostic.from_dict(d.to_dict())
    assert restored == d

    # Invalid categories / line / col / empty message rejected
    with pytest.raises(ValueError):
        VerificationDiagnostic(category="not_real", message="boom")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        VerificationDiagnostic(category="type_error", message="boom", line=0)
    with pytest.raises(ValueError):
        VerificationDiagnostic(category="type_error", message="boom", col=-2)
    with pytest.raises(ValueError):
        VerificationDiagnostic(category="type_error", message="boom", line=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        VerificationDiagnostic(category="type_error", message="   ")


def test_diagnostic_sanitizes_secrets_dotenv_and_external_paths() -> None:
    d = VerificationDiagnostic(
        category="assertion_failure",
        file_path="/Users/alice/secret/.env.production",
        message=(
            "Authorization: Bearer super_secret_token_123 "
            "AIzaSyDummyKeyValueForTesting1234567890 "
            "at C:\\Users\\alice\\external\\app.py and /home/bob/private.py"
        ),
    )
    assert d.file_path == "[protected-env]"
    assert "super_secret_token_123" not in d.message
    assert "AIzaSyDummy" not in d.message
    assert "C:\\Users\\alice" not in d.message
    assert "/home/bob/private.py" not in d.message
    assert "[external-path]" in d.message

    d_win_ext = VerificationDiagnostic(
        category="type_error",
        file_path="C:\\Users\\alice\\other_repo\\x.py",
        message="Type mismatch",
    )
    assert d_win_ext.file_path == "[external-path]"

    long_msg = "x" * (MAX_DIAGNOSTIC_MESSAGE_CHARS + 100)
    long_path = "a/" * 150 + "mod.py"
    d_bounded = VerificationDiagnostic(
        category="lint_violation",
        file_path=long_path,
        message=long_msg,
    )
    assert len(d_bounded.message) <= MAX_DIAGNOSTIC_MESSAGE_CHARS
    assert d_bounded.file_path is not None
    assert len(d_bounded.file_path) <= MAX_DIAGNOSTIC_PATH_CHARS


def test_check_and_suite_validation_bounds_and_deterministic_digests() -> None:
    with pytest.raises(ValueError):
        VerificationCheckResult(
            kind="pytest",
            outcome="bad_outcome",  # type: ignore[arg-type]
            command_label="pytest",
        )
    with pytest.raises(ValueError):
        VerificationCheckResult(
            kind="pytest",
            outcome="passed",
            command_label="pytest",
            exit_code=1,
        )
    with pytest.raises(ValueError):
        VerificationCheckResult(
            kind="pytest",
            outcome="failed",
            command_label="pytest",
            duration_seconds=-0.1,
        )
    with pytest.raises(ValueError):
        VerificationCheckResult(
            kind="pytest",
            outcome="failed",
            command_label="pytest",
            duration_seconds=math.nan,
        )
    with pytest.raises(ValueError):
        VerificationCheckResult(
            kind="pytest",
            outcome="failed",
            command_label="pytest",
            duration_seconds=math.inf,
        )

    many_diags = tuple(
        VerificationDiagnostic(category="lint_violation", file_path="a.py", line=i + 1, message=f"err {i}")
        for i in range(MAX_DIAGNOSTICS_PER_CHECK + 15)
    )
    chk = VerificationCheckResult(
        kind="ruff",
        outcome="failed",
        command_label="ruff check",
        exit_code=1,
        duration_seconds=0.25,
        diagnostics=many_diags,
        excerpt="secret_key='my_very_secret_val'\n" + ("line\n" * 500),
    )
    assert len(chk.diagnostics) == MAX_DIAGNOSTICS_PER_CHECK
    assert chk.diagnostics_truncated is True
    assert chk.total_diagnostics == MAX_DIAGNOSTICS_PER_CHECK + 15
    assert len(chk.excerpt) <= MAX_VERIFY_EXCERPT_CHARS
    assert "my_very_secret_val" not in chk.excerpt

    chk_rebuilt = VerificationCheckResult.from_dict(chk.to_dict())
    assert chk_rebuilt == chk
    assert chk_rebuilt.digest == chk.digest

    # Suite rejects invalid passed status when check failed
    with pytest.raises(ValueError):
        VerificationSuiteResult(status="passed", checks=(chk,))

    # Suite bounds total diagnostics across checks to MAX_DIAGNOSTICS_PER_SUITE
    chk2 = VerificationCheckResult(
        kind="pyright",
        outcome="failed",
        command_label="pyright",
        exit_code=1,
        duration_seconds=0.4,
        diagnostics=many_diags[:15],
    )
    chk3 = VerificationCheckResult(
        kind="pytest",
        outcome="failed",
        command_label="pytest",
        exit_code=1,
        duration_seconds=0.5,
        diagnostics=tuple(
            VerificationDiagnostic(category="assertion_failure", file_path="t.py", line=i + 1, message=f"t{i}")
            for i in range(15)
        ),
    )
    suite = VerificationSuiteResult(
        status=derive_suite_status((chk, chk2, chk3)),
        checks=(chk, chk2, chk3),
        summary="3 checks run",
    )
    assert suite.status == "failed"
    assert sum(len(c.diagnostics) for c in suite.checks) == MAX_DIAGNOSTICS_PER_SUITE
    assert suite.diagnostics_truncated is True
    assert suite.total_duration_seconds == pytest.approx(1.15)
    assert VerificationSuiteResult.from_dict(suite.to_dict()) == suite

    rendered = format_verification_suite(suite)
    assert len(rendered) <= MAX_VERIFY_OUTPUT_CHARS


# ---------------------------------------------------------------------------
# 2. Pure diagnostic parsers (Pytest, Pyright JSON, Ruff JSON, Generic)
# ---------------------------------------------------------------------------


def test_parse_pytest_output_variants() -> None:
    passed = parse_pytest_output("5 passed in 0.12s", exit_code=0, duration_seconds=0.12)
    assert passed.outcome == "passed"
    assert passed.diagnostics == ()

    no_tests = parse_pytest_output("collected 0 items\n\n=== no tests ran in 0.01s ===", exit_code=5)
    assert no_tests.outcome == "failed"
    assert no_tests.diagnostics[0].category == "collection_error"

    usage_err = parse_pytest_output("", "ERROR: usage: pytest [options]\nunrecognized arguments: --nope", exit_code=4)
    assert usage_err.outcome == "invalid_configuration"
    assert usage_err.diagnostics[0].category == "infrastructure_failure"

    internal_err = parse_pytest_output("", "INTERNALERROR> RuntimeError: crash", exit_code=3)
    assert internal_err.outcome == "infrastructure_error"
    assert internal_err.diagnostics[0].category == "infrastructure_failure"

    missing_tool = parse_pytest_output("", "/usr/bin/python: No module named pytest", exit_code=1)
    assert missing_tool.outcome == "tool_unavailable"
    assert missing_tool.diagnostics[0].category == "dependency_error"


def test_parse_pytest_assertions_collection_and_workspace_relativization(tmp_path: Path) -> None:
    workdir = tmp_path / "repo"
    workdir.mkdir()
    sample_stdout = f"""
============================= FAILURES =================================
_____________________________ test_first _______________________________
{workdir / 'tests' / 'test_math.py'}:14: AssertionError
E   assert 2 == 3
_____________________________ test_second ______________________________
tests/test_math.py:29: in test_second
    do_work()
E   assert False
ERROR collecting tests/broken_syntax.py
  File "{workdir / 'tests' / 'broken_syntax.py'}", line 7
    def broken(
               ^
SyntaxError: '(' was never closed
======================= short test summary info ========================
FAILED {workdir / 'tests' / 'test_math.py'}::test_first - AssertionError: assert 2 == 3
FAILED tests/test_math.py::test_second - AssertionError: assert False
ERROR collecting tests/broken_syntax.py
"""
    res = parse_pytest_output(sample_stdout, exit_code=1, workdir=workdir)
    assert res.outcome == "failed"
    assert len(res.diagnostics) == 3

    d1, d2, d3 = res.diagnostics
    assert d1.category == "assertion_failure"
    assert d1.file_path == "tests/test_math.py"
    assert d1.line == 14

    assert d2.category == "assertion_failure"
    assert d2.file_path == "tests/test_math.py"
    assert d2.line == 29

    assert d3.category == "syntax_error"
    assert d3.file_path == "tests/broken_syntax.py"
    assert d3.line == 7


def test_parse_pyright_json_normalizes_zero_based_positions(tmp_path: Path) -> None:
    workdir = tmp_path / "proj"
    workdir.mkdir()
    payload = {
        "version": "1.1.390",
        "generalDiagnostics": [
            {
                "file": str(workdir / "pkg" / "service.py"),
                "severity": "error",
                "message": "Type \"int\" is not assignable to return type \"str\"",
                "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 5}},
                "rule": "reportReturnType",
            },
            {
                "file": str(workdir / "pkg" / "service.py"),
                "severity": "information",
                "message": "Unnecessary # type: ignore",
                "range": {"start": {"line": 10, "character": 2}, "end": {"line": 10, "character": 9}},
            },
            {
                "file": "C:\\Users\\other\\secret.py",
                "severity": "error",
                "message": "Import \"missing_pkg\" could not be resolved",
                "range": {"start": {"line": 4, "character": 7}, "end": {"line": 4, "character": 18}},
                "rule": "reportMissingImports",
            },
        ],
    }
    res = parse_pyright_json(json.dumps(payload), exit_code=1, workdir=workdir)
    assert res.outcome == "failed"
    assert res.total_diagnostics == 2
    d0, d1 = res.diagnostics
    assert d0.category == "type_error"
    assert d0.file_path == "pkg/service.py"
    assert d0.line == 1
    assert d0.col == 1
    assert d0.code == "reportReturnType"

    assert d1.category == "import_error"
    assert d1.file_path == "[external-path]"
    assert d1.line == 5
    assert d1.col == 8


def test_parse_pyright_and_ruff_malformed_or_truncated_json() -> None:
    pyright_bad = parse_pyright_json('{"generalDiagnostics": [', stderr="secret_token='abc123456'", exit_code=2)
    assert pyright_bad.outcome == "infrastructure_error"
    assert pyright_bad.diagnostics[0].category == "infrastructure_failure"
    assert "JSONDecodeError" not in pyright_bad.diagnostics[0].message
    assert "abc123456" not in pyright_bad.excerpt

    pyright_wrong_type = parse_pyright_json("[]", exit_code=1)
    assert pyright_wrong_type.outcome == "infrastructure_error"
    assert pyright_wrong_type.diagnostics[0].category == "infrastructure_failure"

    ruff_bad = parse_ruff_json("[{\"code\": \"F401\"", exit_code=2)
    assert ruff_bad.outcome == "infrastructure_error"
    assert ruff_bad.diagnostics[0].category == "infrastructure_failure"

    ruff_wrong_type = parse_ruff_json("{\"errors\": []}", exit_code=1)
    assert ruff_wrong_type.outcome == "infrastructure_error"


def test_parse_ruff_json_normalizes_and_bounds() -> None:
    entries = [
        {
            "code": "F401",
            "message": "`os` imported but unused",
            "filename": "app/main.py",
            "location": {"row": 3, "column": 8},
        },
        {
            "code": "E999",
            "message": "SyntaxError: invalid syntax in .env.local",
            "filename": ".env.local",
            "location": {"row": 1, "column": 1},
        },
    ] + [
        {
            "code": "E501",
            "message": f"Line too long {i}",
            "filename": f"app/m{i}.py",
            "location": {"row": i + 1, "column": 1},
        }
        for i in range(30)
    ]
    res = parse_ruff_json(json.dumps(entries), exit_code=1)
    assert res.outcome == "failed"
    assert len(res.diagnostics) == MAX_DIAGNOSTICS_PER_CHECK
    assert res.diagnostics_truncated is True
    assert res.total_diagnostics == 32
    assert res.diagnostics[0].category == "lint_violation"
    assert res.diagnostics[0].code == "F401"
    assert res.diagnostics[0].line == 3
    assert res.diagnostics[0].col == 8
    assert res.diagnostics[1].category == "syntax_error"
    assert res.diagnostics[1].file_path == "[protected-env]"
    assert ".env.local" not in res.diagnostics[1].message


def test_diagnose_verification_output_timeout_and_unknown_fallback() -> None:
    timed_out = diagnose_verification_output("custom", stdout="partial log", timed_out=True, duration_seconds=30.0)
    assert timed_out.outcome == "timed_out"
    assert timed_out.diagnostics[0].category == "timeout"

    unknown = diagnose_verification_output(
        "custom",
        stdout="",
        stderr="Authorization: Bearer tok_secret_xyz_123456\nUnhandled verifier crash",
        exit_code=2,
        command_label="make verify",
    )
    assert unknown.outcome == "failed"
    assert unknown.diagnostics[0].category == "unknown_failure"
    assert unknown.diagnostics[0].file_path is None
    assert unknown.diagnostics[0].line is None
    assert "tok_secret_xyz_123456" not in unknown.excerpt
    assert "tok_secret_xyz_123456" not in unknown.diagnostics[0].message


# ---------------------------------------------------------------------------
# 3. Static syntax validation (`verify_syntax` & `run_verify_syntax`)
# ---------------------------------------------------------------------------


def test_verify_syntax_valid_broken_and_multi_file_paths(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    (workdir / "pkg").mkdir(parents=True)
    (workdir / "pkg" / "ok.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (workdir / "pkg" / "stub.pyi").write_text("def sub(a: int, b: int) -> int: ...\n", encoding="utf-8")
    (workdir / "pkg" / "broken.py").write_text("def broken(\n    x = 1\n", encoding="utf-8")

    tools = create_verification_tools(workdir)
    assert [t.name for t in tools] == ["verify_syntax"]
    verify_syntax_tool = _get_tool(tools, "verify_syntax")

    ok_out = verify_syntax_tool.invoke({"paths": ["pkg/ok.py", "pkg/stub.pyi"]})
    assert "Outcome: passed" in ok_out
    assert "Files Checked: 2" in ok_out

    bad_out = verify_syntax_tool.invoke({"path": "pkg"})
    assert "Outcome: failed" in bad_out
    assert "pkg/broken.py:L1" in bad_out
    assert "syntax_error" in bad_out

    # Ensure no `.pyc` or `__pycache__` created by static AST parsing
    assert not (workdir / "pkg" / "__pycache__").exists()
    assert not list(workdir.rglob("*.pyc"))


def test_verify_syntax_does_not_execute_top_level_code(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    marker = workdir / "executed.txt"
    (workdir / "side_effect.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('pwned', encoding='utf-8')\n",
        encoding="utf-8",
    )

    res = run_verify_syntax(workdir)
    assert res.outcome == "passed"
    assert res.files_checked == 1
    assert not marker.exists()


def test_verify_syntax_does_not_leak_secrets_on_broken_line(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    (workdir / "secret_syntax.py").write_text(
        'API_KEY = "AIzaSySuperSecretLiteralValue1234567890" (\n',
        encoding="utf-8",
    )

    out = _get_tool(create_verification_tools(workdir), "verify_syntax").invoke({})
    assert "Outcome: failed" in out
    assert "AIzaSySuperSecretLiteralValue" not in out


def test_verify_syntax_security_boundaries_and_ignored_dirs(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    outside = tmp_path / "outside"
    workdir.mkdir()
    outside.mkdir()
    (outside / "evil.py").write_text("x = (\n", encoding="utf-8")
    (workdir / ".env").write_text("SECRET=1 (\n", encoding="utf-8")
    (workdir / ".env.local.py").write_text("SECRET=2 (\n", encoding="utf-8")
    (workdir / ".venv").mkdir()
    (workdir / ".venv" / "bad.py").write_text("def (\n", encoding="utf-8")
    (workdir / ".git").mkdir()
    (workdir / ".git" / "hook.py").write_text("def (\n", encoding="utf-8")
    (workdir / "app.py").write_text("x = 1\n", encoding="utf-8")

    verify_tool = _get_tool(create_verification_tools(workdir), "verify_syntax")

    # Root scan skips ignored dirs and dotenv files cleanly
    root_out = verify_tool.invoke({})
    assert "Outcome: passed" in root_out
    assert "Files Checked: 1" in root_out

    # Path traversal, external paths, .env, explicit ignored dirs rejected
    for bad_arg in (
        {"path": "../outside/evil.py"},
        {"path": str(outside / "evil.py")},
        {"path": ".env"},
        {"path": ".env.local.py"},
        {"path": ".venv"},
        {"path": ".venv/bad.py"},
        {"path": ".git/hook.py"},
        {"paths": [".venv/bad.py"]},
        {"paths": ["../outside/evil.py"]},
        {"paths": [".env"]},
    ):
        err = verify_tool.invoke(bad_arg)
        assert err.startswith("Error [path_security]:"), f"Expected path_security for {bad_arg}, got: {err}"

    # Invalid inputs & not_found
    assert verify_tool.invoke({"paths": []}).startswith("Error [invalid_arguments]:")
    assert verify_tool.invoke({"path": "missing.py"}).startswith("Error [not_found]:")
    (workdir / "notes.txt").write_text("hello\n", encoding="utf-8")
    assert verify_tool.invoke({"path": "notes.txt"}).startswith("Error [invalid_arguments]:")


def test_verify_syntax_rejects_external_symlink_or_junction(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    outside = tmp_path / "outside"
    workdir.mkdir()
    outside.mkdir()
    ext_file = outside / "ext.py"
    ext_file.write_text("def (\n", encoding="utf-8")
    (workdir / "ok.py").write_text("x = 1\n", encoding="utf-8")

    verify_tool = _get_tool(create_verification_tools(workdir), "verify_syntax")
    tested_real_link = False

    link_path = workdir / "link.py"
    try:
        os.symlink(ext_file, link_path)
        tested_real_link = True
        assert verify_tool.invoke({"path": "link.py"}).startswith("Error [path_security]:")
    except OSError:
        pass

    if os.name == "nt":
        junction_dir = workdir / "junc"
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junction_dir), str(outside)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            tested_real_link = True
            assert verify_tool.invoke({"path": "junc/ext.py"}).startswith("Error [path_security]:")
            assert verify_tool.invoke({"path": "junc"}).startswith("Error [path_security]:")
            root_out = verify_tool.invoke({})
            assert "Outcome: passed" in root_out
            assert "Files Checked: 1" in root_out

    if not tested_real_link:
        # Fallback deterministic verification of external reparse-link / Path.resolve boundary
        import tools.filesystem as fs_mod

        fake_link = workdir / "link.py"
        fake_link.write_text("x = 1\n", encoding="utf-8")
        orig_is_reparse = fs_mod._is_reparse_link
        orig_resolve = Path.resolve

        def _fake_is_reparse(path: Path) -> bool:
            if path.name == "link.py":
                return True
            return orig_is_reparse(path)

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "link.py":
                return ext_file
            return orig_resolve(self, strict=strict)

        with patch.object(fs_mod, "_is_reparse_link", side_effect=_fake_is_reparse), patch.object(
            Path, "resolve", _fake_resolve
        ):
            assert verify_tool.invoke({"path": "link.py"}).startswith("Error [path_security]:")


def test_verify_syntax_handles_unreadable_invalid_utf8_oversized_and_bounds(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    (workdir / "good.py").write_text("x = 1\n", encoding="utf-8")
    (workdir / "bad_utf8.py").write_bytes(b"\xff\xfe\xfa\xfb")
    (workdir / "huge.py").write_text("x = 1\n" * 100, encoding="utf-8")

    # Test with small max_file_bytes so huge.py and bad_utf8.py fail honestly (not passed)
    res_unreadable = run_verify_syntax(workdir, max_file_bytes=64)
    assert res_unreadable.outcome == "infrastructure_error"
    assert res_unreadable.files_skipped == 2
    assert res_unreadable.files_checked == 1
    assert any(d.category == "infrastructure_failure" for d in res_unreadable.diagnostics)

    # Test bounded file cap reports skipped_budget honestly (not passed)
    many_dir = tmp_path / "many"
    many_dir.mkdir()
    for idx in range(5):
        (many_dir / f"m{idx}.py").write_text(f"v = {idx}\n", encoding="utf-8")

    bounded_res = run_verify_syntax(many_dir, max_files=2)
    assert bounded_res.outcome == "skipped_budget"
    assert bounded_res.exit_code is None
    assert bounded_res.files_checked == 2
    assert bounded_res.files_skipped >= 1
    assert "file_limit=2" in bounded_res.partial_reason
    formatted = format_verification_check(bounded_res)
    assert "Outcome: skipped_budget" in formatted
    assert "Scan: partial (file_limit=2)" in formatted

    # Test deadline enforcement reports timed_out honestly (not passed)
    fake_clock = iter([0.0, 0.0, 5.0])
    with patch.object(ver.time, "monotonic", side_effect=lambda: next(fake_clock, 5.0)):
        deadline_res = run_verify_syntax(many_dir, deadline_seconds=1.0)
    assert deadline_res.outcome == "timed_out"
    assert deadline_res.exit_code is None
    assert "deadline=1.0s" in deadline_res.partial_reason
    assert any(d.category == "timeout" for d in deadline_res.diagnostics)
    assert "No Python files found in scope" not in deadline_res.summary

    # Test bounded formatted output never exceeds MAX_VERIFY_OUTPUT_CHARS
    many_broken = tmp_path / "broken_many"
    many_broken.mkdir()
    for idx in range(30):
        (many_broken / f"b{idx}.py").write_text("def (\n", encoding="utf-8")
    broken_res = run_verify_syntax(many_broken)
    assert len(broken_res.diagnostics) == MAX_DIAGNOSTICS_PER_CHECK
    assert broken_res.diagnostics_truncated is True
    assert broken_res.total_diagnostics == 30
    out_small = format_verification_check(broken_res, max_chars=500)
    assert len(out_small) <= 500


def test_verification_module_executes_no_subprocesses(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    (workdir / "ok.py").write_text("a = 1\n", encoding="utf-8")

    with patch.object(subprocess, "run", side_effect=AssertionError("subprocess.run must not be called")), patch.object(
        subprocess, "Popen", side_effect=AssertionError("subprocess.Popen must not be called")
    ):
        syntax_res = run_verify_syntax(workdir)
        pytest_res = parse_pytest_output("FAILED tests/test_a.py::test_x - AssertionError: bad", exit_code=1)
        pyright_res = parse_pyright_json('{"generalDiagnostics": []}', exit_code=0)
        ruff_res = parse_ruff_json("[]", exit_code=0)
        fallback_res = diagnose_verification_output("custom", stdout="err", exit_code=1)

    assert syntax_res.outcome == "passed"
    assert pytest_res.outcome == "failed"
    assert pyright_res.outcome == "passed"
    assert ruff_res.outcome == "passed"
    assert fallback_res.outcome == "failed"


# ---------------------------------------------------------------------------
# 4. Phase 8C.1.2 remediation regression tests (Findings A-F)
# ---------------------------------------------------------------------------


def test_finding_a_incomplete_scan_precedence_and_empty_dir_honesty(tmp_path: Path) -> None:
    # Empty dir remains complete (no_python_files) and distinct from incomplete scans
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty_res = run_verify_syntax(empty_dir)
    assert empty_res.outcome == "passed"
    assert empty_res.exit_code == 0
    assert empty_res.files_checked == 0
    assert empty_res.partial_reason == "no_python_files"
    assert empty_res.summary == "No Python files found in scope."

    # Deadline before first file must return timed_out, never passed or empty-scope claim
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a_ok.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "b_broken.py").write_text("def (\n", encoding="utf-8")

    clk_before = iter([0.0, 10.0, 10.0])
    with patch.object(ver.time, "monotonic", side_effect=lambda: next(clk_before, 10.0)):
        dl_before = run_verify_syntax(ws, deadline_seconds=1.0)
    assert dl_before.outcome == "timed_out"
    assert dl_before.exit_code is None
    assert dl_before.files_checked == 0
    assert "No Python files found in scope" not in dl_before.summary
    assert dl_before.diagnostics[0].category == "timeout"

    # Deadline after checking a_ok.py but before b_broken.py -> timed_out with files_skipped >= 1
    clk_mid = iter([0.0, 0.0, 0.0, 0.0, 10.0])
    with patch.object(ver.time, "monotonic", side_effect=lambda: next(clk_mid, 10.0)):
        dl_mid = run_verify_syntax(ws, deadline_seconds=1.0)
    assert dl_mid.outcome == "timed_out"
    assert dl_mid.files_checked == 1
    assert dl_mid.files_skipped == 1
    assert "deadline=1.0s" in dl_mid.partial_reason

    # Syntax failure + file truncation preserves failure and marks scan incomplete
    (ws / "a_broken.py").write_text("def broken_first(\n", encoding="utf-8")
    (ws / "c_ok.py").write_text("y = 2\n", encoding="utf-8")
    trunc_fail = run_verify_syntax(ws, max_files=2)
    assert trunc_fail.outcome == "failed"
    assert trunc_fail.exit_code == 1
    assert any(d.category == "syntax_error" and d.file_path == "a_broken.py" for d in trunc_fail.diagnostics)
    assert "file_limit=2" in trunc_fail.partial_reason
    assert "scan incomplete" in trunc_fail.summary.casefold()

    # Complete clean scan succeeds with no partial_reason
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "ok.py").write_text("z = 3\n", encoding="utf-8")
    clean_res = run_verify_syntax(clean_dir)
    assert clean_res.outcome == "passed"
    assert clean_res.exit_code == 0
    assert clean_res.partial_reason == ""
    assert derive_suite_status((clean_res,)) == "passed"
    assert derive_suite_status((empty_res,)) == "partial"


def test_finding_b_mixed_case_ignored_dirs_windows_semantics(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".VENV").mkdir()
    (ws / ".VENV" / "bad.py").write_text("def (\n", encoding="utf-8")
    (ws / ".Git").mkdir()
    (ws / ".Git" / "hook.py").write_text("def (\n", encoding="utf-8")
    (ws / "Node_Modules").mkdir()
    (ws / "Node_Modules" / "dep.py").write_text("def (\n", encoding="utf-8")
    (ws / "good.py").write_text("x = 1\n", encoding="utf-8")

    # On Windows, real mixed-case dirs must be excluded cleanly in root scan & explicit scopes
    if os.name == "nt":
        res = run_verify_syntax(ws)
        assert res.outcome == "passed"
        assert res.files_checked == 1
        verify_tool = _get_tool(create_verification_tools(ws), "verify_syntax")
        for target in (".VENV", ".VENV/bad.py", ".Git/hook.py", "Node_Modules/dep.py"):
            assert verify_tool.invoke({"path": target}).startswith("Error [path_security]:")
            assert verify_tool.invoke({"paths": [target]}).startswith("Error [path_security]:")

    # Also verify case-sensitive POSIX branch does not drop genuine differently-cased checks
    assert ver._is_ignored_dir_name(".VENV", frozenset({".venv"}), case_insensitive=True) is True
    assert ver._is_ignored_dir_name(".VENV", frozenset({".venv"}), case_insensitive=False) is False


def test_finding_c_pytest_spoofing_substrings_and_unknown_fallbacks() -> None:
    spoofs = [
        "no tests ran",
        "unrecognized arguments: --bogus",
        "ERROR: usage: pytest [options]",
        "No module named pytest",
    ]
    for idx, phrase in enumerate(spoofs):
        output = (
            "============================= FAILURES =============================\n"
            f"_____________________________ test_case_{idx} __________________________\n"
            f"tests/test_cli.py:{10 + idx}: AssertionError\n"
            f"E   AssertionError: {phrase}\n"
            "======================= short test summary info ====================\n"
            f"FAILED tests/test_cli.py::test_case_{idx} - AssertionError: {phrase}\n"
        )
        res = parse_pytest_output(output, exit_code=1)
        assert res.outcome == "failed"
        assert len(res.diagnostics) == 1
        assert res.diagnostics[0].category == "assertion_failure"
        assert res.diagnostics[0].file_path == "tests/test_cli.py"
        assert res.diagnostics[0].line == 10 + idx

    # Genuine non-pytest ambiguous output remains unknown_failure (never fabricated)
    ambig = parse_pytest_output("Some weird traceback without pytest markers\nSyntaxError? maybe", exit_code=2)
    assert ambig.outcome == "failed"
    assert ambig.diagnostics[0].category == "unknown_failure"
    assert ambig.diagnostics[0].file_path is None
    assert ambig.diagnostics[0].line is None


def test_finding_d_pyright_ruff_unknown_exit_code_and_stderr() -> None:
    # Empty JSON / zero diags + exit_code=None must NEVER fabricate exit_code=0 or passed
    for fn, empty_payload in (
        (parse_pyright_json, '{"generalDiagnostics": []}'),
        (parse_ruff_json, "[]"),
    ):
        res_stderr = fn(empty_payload, stderr="Fatal config error", exit_code=None)
        assert res_stderr.outcome == "infrastructure_error"
        assert res_stderr.exit_code is None
        assert res_stderr.diagnostics[0].category == "infrastructure_failure"

        res_none = fn(empty_payload, stderr="", exit_code=None)
        assert res_none.outcome != "passed"
        assert res_none.exit_code is None
        assert res_none.diagnostics[0].category == "unknown_failure"

        res_zero_with_stderr = fn(empty_payload, stderr="Tool runtime error", exit_code=0)
        assert res_zero_with_stderr.outcome == "infrastructure_error"
        assert res_zero_with_stderr.diagnostics[0].category == "infrastructure_failure"

    # Valid diagnostics with unknown exit_code preserve failed outcome and exit_code=None
    pr_diag = parse_pyright_json(
        json.dumps(
            {
                "generalDiagnostics": [
                    {
                        "file": "app.py",
                        "severity": "error",
                        "message": "bad type",
                        "range": {"start": {"line": 0, "character": 0}},
                    }
                ]
            }
        ),
        exit_code=None,
    )
    assert pr_diag.outcome == "failed"
    assert pr_diag.exit_code is None
    assert len(pr_diag.diagnostics) == 1


def test_finding_e_model_and_deserialization_strictness() -> None:
    err_diag = VerificationDiagnostic(category="assertion_failure", message="failed test")

    # Passed check cannot hold diagnostics, skipped files, or budget partial_reason
    with pytest.raises(ValueError):
        VerificationCheckResult(
            kind="pytest",
            outcome="passed",
            command_label="pytest",
            exit_code=0,
            diagnostics=(err_diag,),
        )
    with pytest.raises(ValueError):
        VerificationCheckResult(
            kind="syntax",
            outcome="passed",
            command_label="verify_syntax(.)",
            exit_code=0,
            files_skipped=1,
        )
    with pytest.raises(ValueError):
        VerificationCheckResult(
            kind="syntax",
            outcome="passed",
            command_label="verify_syntax(.)",
            exit_code=0,
            partial_reason="file_limit=5",
        )
    with pytest.raises(ValueError):
        VerificationSuiteResult(status="partial", checks=(VerificationCheckResult(kind="syntax", outcome="passed", command_label="s", exit_code=0),))

    # Strict bool/int/string coercion rejection in from_dict
    base_chk = VerificationCheckResult(kind="syntax", outcome="passed", command_label="s", exit_code=0)
    valid_dict = base_chk.to_dict()
    for bad_patch in (
        {"total_diagnostics": True},
        {"files_checked": "1"},
        {"files_skipped": None},
        {"diagnostics_truncated": "false"},
        {"duration_seconds": True},
        {"digest": "0000000000000000"},
    ):
        tampered = {**valid_dict, **bad_patch}
        with pytest.raises(ValueError):
            VerificationCheckResult.from_dict(tampered)

    # Missing required fields raise ValueError (not KeyError)
    with pytest.raises(ValueError):
        VerificationCheckResult.from_dict({"kind": "syntax"})
    with pytest.raises(ValueError):
        VerificationDiagnostic.from_dict({"category": "type_error"})
    with pytest.raises(ValueError):
        VerificationSuiteResult.from_dict({"status": "passed"})

    # Tampered diagnostic fingerprint or suite digest rejected
    bad_diag_dict = {**err_diag.to_dict(), "fingerprint": "deadbeefdeadbeef"}
    with pytest.raises(ValueError):
        VerificationDiagnostic.from_dict(bad_diag_dict)

    suite = VerificationSuiteResult(status="passed", checks=(base_chk,))
    with pytest.raises(ValueError):
        VerificationSuiteResult.from_dict({**suite.to_dict(), "digest": "deadbeefdeadbeef"})

    # Sequence inputs normalized to immutable tuples
    chk_from_list = VerificationCheckResult(
        kind="pytest",
        outcome="failed",
        command_label="pytest",
        exit_code=1,
        diagnostics=[err_diag],  # type: ignore[arg-type]
    )
    assert isinstance(chk_from_list.diagnostics, tuple)


def test_finding_f_space_paths_code_sanitization_and_ancestor_revalidation(tmp_path: Path) -> None:
    d = VerificationDiagnostic(
        category="lint_violation",
        code=".env.local_AIzaSyDummyKeyValueForTesting12345",
        message="Leak at C:\\Users\\Alice Smith\\private repo\\app.py and /home/bob/secret.py",
    )
    assert "Alice Smith" not in d.message
    assert "private repo" not in d.message
    assert "app.py" not in d.message
    assert d.message.count("[external-path]") == 2
    assert d.code is not None
    assert "AIzaSy" not in d.code
    assert ".env" not in d.code

    # Simulate ancestor escape discovered between traversal and read
    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    target = ws / "pkg" / "mod.py"
    target.write_text("x = 1\n", encoding="utf-8")

    from tools.filesystem import PathSecurityError

    with patch.object(
        ver,
        "_walk_and_validate_ancestors",
        side_effect=PathSecurityError("Error: pkg/mod.py resolves outside the workspace."),
    ):
        res = run_verify_syntax(ws)
    assert res.outcome == "infrastructure_error"
    assert res.files_skipped == 1
    assert res.files_checked == 0
    assert res.diagnostics[0].category == "infrastructure_failure"


def test_finding_8c14_pytest_internalerror_spoofing() -> None:
    # Captured stdout containing INTERNALERROR> must not mask a genuine FAILED test
    failed_with_internal = parse_pytest_output(
        "============================= FAILURES =============================\n"
        "_____________________________ test_fn ______________________________\n"
        "tests/test_x.py:12: AssertionError\n"
        "E   assert 1 == 2\n"
        "--- Captured stdout call ---\n"
        "INTERNALERROR> fake log emitted by tested CLI\n"
        "======================= short test summary info ====================\n"
        "FAILED tests/test_x.py::test_fn - AssertionError: assert 1 == 2\n",
        exit_code=1,
    )
    assert failed_with_internal.outcome == "failed"
    assert failed_with_internal.exit_code == 1
    assert len(failed_with_internal.diagnostics) == 1
    assert failed_with_internal.diagnostics[0].category == "assertion_failure"
    assert failed_with_internal.diagnostics[0].file_path == "tests/test_x.py"
    assert failed_with_internal.diagnostics[0].line == 12

    # Captured stdout containing INTERNALERROR> must not turn exit_code=0 into infrastructure_error
    passed_with_internal = parse_pytest_output(
        "--- Captured stdout call ---\nINTERNALERROR> simulated CLI output\n1 passed in 0.02s\n",
        exit_code=0,
    )
    assert passed_with_internal.outcome == "passed"
    assert passed_with_internal.exit_code == 0

    # Genuine exit_code=3 or uncaptured/no-failure INTERNALERROR still reports infrastructure_error
    real_internal = parse_pytest_output("", "INTERNALERROR> ValueError: crash", exit_code=3)
    assert real_internal.outcome == "infrastructure_error"
    assert real_internal.diagnostics[0].category == "infrastructure_failure"


def test_finding_8c14_windows_parens_and_unc_space_paths() -> None:
    diag = VerificationDiagnostic(
        category="type_error",
        message=(
            "Failed in (see C:\\Program Files (x86)\\My App\\module.py:12), "
            "next \\\\fileserver\\Team Share (x86)\\sub dir\\app.py, "
            "and normal prose (keep this text)."
        ),
    )
    assert "Program Files" not in diag.message
    assert "My App" not in diag.message
    assert "module.py" not in diag.message
    assert "fileserver" not in diag.message
    assert "Team Share" not in diag.message
    assert "(see [external-path]:12)" in diag.message
    assert "[external-path]," in diag.message
    assert "normal prose (keep this text)." in diag.message
