"""Comprehensive unit and security tests for Phase 8C.1 (`tools/verification.py`)."""

from __future__ import annotations

import json
import math
import os
import subprocess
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
    run_pytest_verification,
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
    assert [t.name for t in tools] == ["verify_syntax", "run_pytest", "run_pyright", "run_ruff"]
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
    ):
        tampered = {**valid_dict, **bad_patch}
        with pytest.raises(TypeError):
            VerificationCheckResult.from_dict(tampered)

    with pytest.raises(ValueError):
        VerificationCheckResult.from_dict({**valid_dict, "digest": "0000000000000000"})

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


# ---------------------------------------------------------------------------
# 5. Phase 8C.2.1 minimal approval-gated pytest execution & runtime tests
# ---------------------------------------------------------------------------


def test_run_pytest_success_failure_collection_empty_keyword_and_node(tmp_path: Path) -> None:
    workdir = tmp_path / "proj"
    (workdir / "tests").mkdir(parents=True)
    (workdir / "tests" / "test_sample.py").write_text(
        "def test_ok():\n    assert 1 + 1 == 2\n\n"
        "def test_fail():\n    assert 2 + 2 == 5\n",
        encoding="utf-8",
    )

    tools = create_verification_tools(workdir)
    run_pytest_tool = _get_tool(tools, "run_pytest")

    # Successful single-node run
    ok_out = run_pytest_tool.invoke({"paths": ["tests/test_sample.py::test_ok"]})
    assert "Outcome: passed" in ok_out
    assert not ok_out.startswith("Error [")

    # Successful keyword-filtered run
    kw_out = run_pytest_tool.invoke({"keyword": "test_ok"})
    assert "Outcome: passed" in kw_out

    # Ordinary assertion failure stays a test result (Outcome: failed, NOT Error [command_failed])
    fail_out = run_pytest_tool.invoke({"paths": ["tests/test_sample.py::test_fail"]})
    assert "Outcome: failed" in fail_out
    assert "assertion_failure" in fail_out
    assert not fail_out.startswith("Error [")

    # Collection error (broken syntax in another test file)
    (workdir / "tests" / "test_broken_collect.py").write_text("def broken(\n", encoding="utf-8")
    collect_out = run_pytest_tool.invoke({"paths": ["tests/test_broken_collect.py"]})
    assert "Outcome: failed" in collect_out
    assert "syntax_error" in collect_out or "collection_error" in collect_out
    assert not collect_out.startswith("Error [")

    # Empty test suite (exit_code 5)
    empty_dir = tmp_path / "empty_tests"
    empty_dir.mkdir()
    empty_res = run_pytest_verification(empty_dir)
    assert empty_res.outcome == "failed"
    assert empty_res.exit_code == 5
    assert empty_res.diagnostics[0].category == "collection_error"


def test_run_pytest_security_isolation_option_injection_and_redaction(
    tmp_path: Path, monkeypatch
) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "conftest.py").write_text("raise RuntimeError('PARENT_CONFTEST_RAN')\n", encoding="utf-8")
    (parent / "pytest.ini").write_text("[pytest]\naddopts = --bad-parent-opt\n", encoding="utf-8")

    workdir = parent / "ws"
    outside = tmp_path / "outside"
    (workdir / "tests").mkdir(parents=True)
    (workdir / ".venv").mkdir()
    (workdir / ".venv" / "test_ignored.py").write_text("def test_x(): assert False\n", encoding="utf-8")
    (workdir / ".env").write_text("SECRET=1\n", encoding="utf-8")
    outside.mkdir()
    (outside / "test_ext.py").write_text("def test_ext(): assert False\n", encoding="utf-8")

    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyParentEnvLeakKey1234567890")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")

    (workdir / "tests" / "test_sec.py").write_text(
        "import os\n"
        "def test_env_isolated():\n"
        "    assert 'GOOGLE_API_KEY' not in os.environ\n"
        "    assert 'HTTP_PROXY' not in os.environ\n"
        "    assert os.environ.get('PIP_NO_INDEX') == '1'\n"
        "def test_secret_traceback():\n"
        "    token = 'Authorization: Bearer super_secret_test_token_123456'\n"
        f"    ext = {str(outside / 'test_ext.py')!r}\n"
        "    assert token == ext\n",
        encoding="utf-8",
    )

    tools = create_verification_tools(workdir)
    run_pytest_tool = _get_tool(tools, "run_pytest")

    # Parent conftest.py / pytest.ini are NOT loaded even when ws has no config of its own
    env_out = run_pytest_tool.invoke({"paths": ["tests/test_sec.py::test_env_isolated"]})
    assert "Outcome: passed" in env_out

    # Secrets and external paths inside pytest failure output are redacted/masked
    redacted_out = run_pytest_tool.invoke({"paths": ["tests/test_sec.py::test_secret_traceback"]})
    assert "Outcome: failed" in redacted_out
    assert "super_secret_test_token_123456" not in redacted_out
    assert str(outside) not in redacted_out

    # Option injection, traversal, .env*, ignored dirs, missing paths rejected cleanly
    for bad_args, expected_prefix in (
        ({"paths": ["--help"]}, "Error [invalid_arguments]:"),
        ({"paths": ["tests/test_sec.py::--help"]}, "Error [invalid_arguments]:"),
        ({"paths": []}, "Error [invalid_arguments]:"),
        ({"keyword": "--version"}, "Error [invalid_arguments]:"),
        ({"keyword": "test; rm -rf"}, "Error [invalid_arguments]:"),
        ({"maxfail": 0}, "Error [invalid_arguments]:"),
        ({"timeout_seconds": 0}, "Error [invalid_arguments]:"),
        ({"paths": ["../outside/test_ext.py"]}, "Error [path_security]:"),
        ({"paths": [".env"]}, "Error [path_security]:"),
        ({"paths": [".venv/test_ignored.py"]}, "Error [path_security]:"),
        ({"paths": ["tests/missing.py"]}, "Error [not_found]:"),
    ):
        err = run_pytest_tool.invoke(bad_args)
        assert err.startswith(expected_prefix), f"Expected {expected_prefix} for {bad_args}, got {err}"


def test_run_pytest_timeout_and_output_bounds(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    (workdir / "tests").mkdir(parents=True)
    (workdir / "tests" / "test_slow_and_loud.py").write_text(
        "import time\n"
        "def test_sleep():\n"
        "    time.sleep(10)\n"
        "def test_loud():\n"
        "    print('X' * 5000)\n"
        "    assert False\n",
        encoding="utf-8",
    )

    tools = create_verification_tools(
        workdir,
        max_output_chars=900,
        max_process_output_bytes=2048,
    )
    run_pytest_tool = _get_tool(tools, "run_pytest")

    tout = run_pytest_tool.invoke(
        {"paths": ["tests/test_slow_and_loud.py::test_sleep"], "timeout_seconds": 1}
    )
    assert tout.startswith("Error [timeout]:")
    assert "Outcome: timed_out" in tout

    loud = run_pytest_tool.invoke({"paths": ["tests/test_slow_and_loud.py::test_loud"]})
    assert "Outcome: failed" in loud
    assert len(loud) <= 900


def test_runtime_verification_hitl_isolation_recovery_and_workspace_switch(
    tmp_path: Path, monkeypatch
) -> None:
    import importlib
    from unittest.mock import MagicMock

    import langchain.chat_models as lcm
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.types import Command

    import config as cfg_mod

    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    (ws1 / "tests").mkdir(parents=True)
    (ws2 / "tests").mkdir(parents=True)

    (ws1 / "app.py").write_text("def val():\n    return 1\n", encoding="utf-8")
    (ws1 / "tests" / "test_app.py").write_text(
        "from app import val\ndef test_val():\n    assert val() == 2\n",
        encoding="utf-8",
    )
    (ws2 / "tests" / "test_ws2.py").write_text(
        "def test_ws2_ok():\n    assert 3 == 3\n",
        encoding="utf-8",
    )

    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=ws1,
        google_api_key="AIzaSyFakeVerifyKey1234567890",
        tavily_api_key="",
        assemblyai_api_key="",
    )
    monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: fake_cfg)

    scripted_responses: list[AIMessage] = []
    bound_model = MagicMock()
    bound_model.invoke.side_effect = lambda *_a, **_kw: scripted_responses.pop(0)
    fake_model = MagicMock()
    fake_model.bind_tools.return_value = bound_model
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)

    import CodingAgent

    importlib.reload(CodingAgent)
    CodingAgent.CURRENT_LANGUAGE = "en"
    CodingAgent.PERMISSION_STORE.clear()
    CodingAgent.RUNTIME_TRACE_STORE.clear()

    # Registration & permission policy checks
    assert "verify_syntax" in CodingAgent.KNOWN_TOOL_NAMES
    assert "run_pytest" in CodingAgent.KNOWN_TOOL_NAMES
    assert "verify_syntax" not in CodingAgent.NEEDS_PERMISSION
    assert "run_pytest" in CodingAgent.NEEDS_PERMISSION

    # ask_permission displays explicit warning for run_pytest
    printed_panels: list[str] = []
    monkeypatch.setattr(
        CodingAgent.console,
        "print",
        lambda obj, *a, **kw: printed_panels.append(str(getattr(obj, "renderable", obj))),
    )
    monkeypatch.setattr(CodingAgent.console, "input", lambda *_a, **_kw: "3")
    dec = CodingAgent.ask_permission([{"tool": "run_pytest", "args": {"paths": ["tests/test_app.py"]}}])
    assert dec == ["no"]
    assert any("current Windows user" in p for p in printed_panels)

    # 1. verify_syntax runs WITHOUT approval; denied run_pytest does NOT execute
    scripted_responses[:] = [
        AIMessage(content="", tool_calls=[{"id": "c_syn", "name": "verify_syntax", "args": {"path": "/"}}]),
        AIMessage(content="", tool_calls=[{"id": "c_pt1", "name": "run_pytest", "args": {"paths": ["tests/test_app.py"]}}]),
        AIMessage(content="Denied as expected."),
    ]
    cfg_t1 = CodingAgent.build_run_config("t1")
    interrupted = CodingAgent.claude_code.invoke({"messages": [HumanMessage(content="check")]}, cfg_t1)
    assert "__interrupt__" in interrupted
    assert interrupted["__interrupt__"][0].value[0]["tool"] == "run_pytest"
    resumed_deny = CodingAgent.claude_code.invoke(Command(resume=["no"]), cfg_t1)
    assert resumed_deny["messages"][-1].content == "Denied as expected."
    tool_msgs = [m for m in resumed_deny["messages"] if getattr(m, "tool_call_id", None) in {"c_syn", "c_pt1"}]
    assert "Outcome: passed" in tool_msgs[0].content
    assert "user said no" in tool_msgs[1].content.lower()

    # 2. Failed edit_file skips trailing run_pytest in same batch (dependency_failed)
    scripted_responses[:] = [
        AIMessage(
            content="",
            tool_calls=[
                {"id": "c_bad_edit", "name": "edit_file", "args": {"file_path": "nope.py", "old_text": "a", "new_text": "b"}},
                {"id": "c_dep_pt", "name": "run_pytest", "args": {"paths": ["tests/test_app.py"]}},
            ],
        ),
        AIMessage(content="Handled dependency skip."),
    ]
    cfg_t2 = CodingAgent.build_run_config("t2")
    dep_int = CodingAgent.claude_code.invoke({"messages": [HumanMessage(content="edit and test")]}, cfg_t2)
    assert "__interrupt__" in dep_int
    dep_res = CodingAgent.claude_code.invoke(Command(resume=["yes", "yes"]), cfg_t2)
    dep_msg = next(m for m in dep_res["messages"] if getattr(m, "tool_call_id", None) == "c_dep_pt")
    assert dep_msg.content.startswith("Error [dependency_failed]:")

    # 3. Always approval + iterative edit-retest recovery across 3 runs (no false retry_exhausted!)
    scripted_responses[:] = [
        AIMessage(content="", tool_calls=[{"id": "r1", "name": "run_pytest", "args": {"paths": ["tests/test_app.py"]}}]),
        AIMessage(content="", tool_calls=[{"id": "r2", "name": "run_pytest", "args": {"paths": ["tests/test_app.py"]}}]),
        AIMessage(content="", tool_calls=[{"id": "e1", "name": "edit_file", "args": {"file_path": "app.py", "old_text": "return 1", "new_text": "return 2"}}]),
        AIMessage(content="", tool_calls=[{"id": "r3", "name": "run_pytest", "args": {"paths": ["tests/test_app.py"]}}]),
        AIMessage(content="Tests now pass!"),
    ]
    cfg_t3 = CodingAgent.build_run_config("t3")
    int3 = CodingAgent.claude_code.invoke({"messages": [HumanMessage(content="fix tests")]}, cfg_t3)
    assert "__interrupt__" in int3
    # Approve run_pytest with "always"; r2 should NOT interrupt, only edit_file e1 interrupts, then r3 auto-runs!
    int_edit = CodingAgent.claude_code.invoke(Command(resume=["always"]), cfg_t3)
    assert "__interrupt__" in int_edit
    assert int_edit["__interrupt__"][0].value[0]["tool"] == "edit_file"
    final3 = CodingAgent.claude_code.invoke(Command(resume=["yes"]), cfg_t3)
    assert final3["messages"][-1].content == "Tests now pass!"
    r1_msg = next(m for m in final3["messages"] if getattr(m, "tool_call_id", None) == "r1")
    r2_msg = next(m for m in final3["messages"] if getattr(m, "tool_call_id", None) == "r2")
    r3_msg = next(m for m in final3["messages"] if getattr(m, "tool_call_id", None) == "r3")
    assert "Outcome: failed" in r1_msg.content
    assert "Outcome: failed" in r2_msg.content  # Not blocked as retry_exhausted!
    assert "Outcome: passed" in r3_msg.content

    # Different thread MUST still prompt even for identical args
    scripted_responses[:] = [
        AIMessage(content="", tool_calls=[{"id": "r_other", "name": "run_pytest", "args": {"paths": ["tests/test_app.py"]}}]),
        AIMessage(content="Stopped."),
    ]
    cfg_t4 = CodingAgent.build_run_config("t4")
    int4 = CodingAgent.claude_code.invoke({"messages": [HumanMessage(content="other thread")]}, cfg_t4)
    assert "__interrupt__" in int4
    CodingAgent.claude_code.invoke(Command(resume=["no"]), cfg_t4)

    # 4. Workspace switch rebinds run_pytest to ws2 and isolates Always approvals across workspaces
    CodingAgent.configure_workspace(ws2, load_env_file=False)
    assert CodingAgent.WORKDIR == ws2.resolve()
    scripted_responses[:] = [
        AIMessage(content="", tool_calls=[{"id": "r_ws2", "name": "run_pytest", "args": {"paths": ["tests/test_ws2.py"]}}]),
        AIMessage(content="ws2 done."),
    ]
    cfg_ws2 = CodingAgent.build_run_config("t3")
    int_ws2 = CodingAgent.claude_code.invoke({"messages": [HumanMessage(content="run ws2")]}, cfg_ws2)
    assert "__interrupt__" in int_ws2
    res_ws2 = CodingAgent.claude_code.invoke(Command(resume=["yes"]), cfg_ws2)
    assert res_ws2["messages"][-1].content == "ws2 done."
    ws2_msg = next(m for m in res_ws2["messages"] if getattr(m, "tool_call_id", None) == "r_ws2")
    assert "Outcome: passed" in ws2_msg.content


def test_finding_8c23_strict_tool_types_and_timeout_bounds(tmp_path: Path, monkeypatch) -> None:
    import importlib
    from unittest.mock import MagicMock

    import langchain.chat_models as lcm
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.types import Command
    from pydantic import ValidationError

    import config as cfg_mod

    workdir = tmp_path / "ws"
    (workdir / "tests").mkdir(parents=True)
    (workdir / "tests" / "test_ok.py").write_text("def test_pass():\n    assert 1 == 1\n", encoding="utf-8")

    run_pytest_tool = _get_tool(create_verification_tools(workdir), "run_pytest")

    # Valid boundary timeout (120) and valid integer maxfail (1) succeed
    ok_res = run_pytest_tool.invoke(
        {"paths": ["tests/test_ok.py"], "maxfail": 1, "timeout_seconds": 120}
    )
    assert "Outcome: passed" in ok_res

    # Strict Pydantic schema + upper-bound timeout rejections MUST never launch subprocesses
    with patch.object(
        subprocess,
        "Popen",
        side_effect=AssertionError("subprocess.Popen must not run on invalid args"),
    ):
        for bad_schema_args in (
            {"maxfail": True},
            {"timeout_seconds": True},
            {"maxfail": "1"},
            {"timeout_seconds": "1"},
            {"paths": [123]},
            {"paths": "tests/test_ok.py"},
            {"keyword": 123},
        ):
            with pytest.raises(ValidationError):
                run_pytest_tool.invoke(bad_schema_args)

        # Direct internal function boundary checks as well
        for bad_kwargs in (
            {"maxfail": True},
            {"timeout_seconds": True},
            {"timeout_seconds": 121},
            {"timeout_seconds": 999},
        ):
            with pytest.raises(ValueError, match=r"invalid_arguments"):
                run_pytest_verification(workdir, **bad_kwargs)  # type: ignore[arg-type]

        # Upper-bound timeouts through tool interface return structured Error [invalid_arguments]
        for over_timeout in (121, 999):
            out = run_pytest_tool.invoke(
                {"paths": ["tests/test_ok.py"], "timeout_seconds": over_timeout}
            )
            assert out.startswith("Error [invalid_arguments]:")

        # Graph-level ToolNode maps Pydantic ValidationError to Error [invalid_arguments] without launching pytest
        fake_cfg = cfg_mod.AppConfig(
            base_dir=tmp_path,
            workdir=workdir,
            google_api_key="AIzaSyFakeStrictKey1234567890",
            tavily_api_key="",
            assemblyai_api_key="",
        )
        monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: fake_cfg)
        bad_cases = [
            ("c_bool_mf", {"maxfail": True}),
            ("c_bool_to", {"timeout_seconds": True}),
            ("c_str_to", {"timeout_seconds": "1"}),
            ("c_over", {"timeout_seconds": 999}),
        ]
        scripted: list[AIMessage] = []
        bound_model = MagicMock()
        bound_model.invoke.side_effect = lambda *_a, **_kw: scripted.pop(0)
        fake_model = MagicMock()
        fake_model.bind_tools.return_value = bound_model
        monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)

        import CodingAgent

        importlib.reload(CodingAgent)
        CodingAgent.PERMISSION_STORE.clear()
        for idx, (cid, bad_args) in enumerate(bad_cases):
            scripted[:] = [
                AIMessage(content="", tool_calls=[{"id": cid, "name": "run_pytest", "args": bad_args}]),
                AIMessage(content="Handled invalid arguments."),
            ]
            cfg = CodingAgent.build_run_config(f"t_strict_{idx}")
            interrupted = CodingAgent.claude_code.invoke(
                {"messages": [HumanMessage(content="run")]}, cfg
            )
            assert "__interrupt__" in interrupted
            res = CodingAgent.claude_code.invoke(Command(resume=["yes"]), cfg)
            assert res["messages"][-1].content == "Handled invalid arguments."
            msg = next(m for m in res["messages"] if getattr(m, "tool_call_id", None) == cid)
            assert msg.content.startswith("Error [invalid_arguments]:")


def _fake_popen_factory(stdout_bytes: bytes, stderr_bytes: bytes = b"", returncode: int = 0, *, hang: bool = False):
    import io

    captured_cmds: list[list[str]] = []
    captured_kwargs: list[dict[str, object]] = []

    class _FakeProc:
        def __init__(self, argv, **kwargs):
            captured_cmds.append(list(argv))
            captured_kwargs.append(dict(kwargs))
            self.stdout = io.BytesIO(stdout_bytes)
            self.stderr = io.BytesIO(stderr_bytes)
            self.pid = 99999
            self._rc = None if hang else returncode

        def wait(self, timeout=None):
            if hang:
                raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 1)
            return self._rc

        def poll(self):
            return self._rc

        def terminate(self):
            self._rc = -1

        def kill(self):
            self._rc = -9

    return _FakeProc, captured_cmds, captured_kwargs


def test_run_pyright_and_ruff_success_diagnostics_and_check_only(
    tmp_path: Path, monkeypatch
) -> None:
    import json

    import tools.verification as tv

    (tmp_path / "app.py").write_text("x: int = 'bad'\n", encoding="utf-8")
    tools_map = {t.name: t for t in create_verification_tools(tmp_path)}
    pyright_tool = tools_map["run_pyright"]
    ruff_tool = tools_map["run_ruff"]

    monkeypatch.setattr(tv, "_resolve_analyzer_command", lambda name, **_kw: [f"C:/tools/{name}.exe"])

    # 1) Pyright pass + fail
    fake_ok, cmds_ok, kwargs_ok = _fake_popen_factory(
        json.dumps({"generalDiagnostics": [], "summary": {"errorCount": 0}}).encode("utf-8"),
        returncode=0,
    )
    with patch.object(subprocess, "Popen", fake_ok):
        out_ok = pyright_tool.invoke({"paths": ["app.py"]})
    assert "Kind: pyright | Outcome: passed" in out_ok
    assert "--outputjson" in cmds_ok[0]
    assert kwargs_ok[0]["shell"] is False

    pyright_fail_payload = {
        "generalDiagnostics": [
            {
                "file": str(tmp_path / "app.py"),
                "severity": "error",
                "message": "Type 'str' cannot be assigned to declared type 'int'",
                "rule": "reportAssignmentType",
                "range": {"start": {"line": 0, "character": 9}},
            }
        ],
        "summary": {"errorCount": 1},
    }
    fake_fail, _, _ = _fake_popen_factory(json.dumps(pyright_fail_payload).encode("utf-8"), returncode=1)
    with patch.object(subprocess, "Popen", fake_fail):
        out_fail = pyright_tool.invoke({"paths": ["app.py"]})
    assert "Kind: pyright | Outcome: failed" in out_fail
    assert "reportAssignmentType" in out_fail
    assert "app.py:L1:C10" in out_fail

    # 2) Ruff pass + fail + --no-fix enforcement
    fake_ruff_ok, cmds_ruff_ok, kwargs_ruff_ok = _fake_popen_factory(b"[]", returncode=0)
    with patch.object(subprocess, "Popen", fake_ruff_ok):
        r_ok = ruff_tool.invoke({"paths": ["app.py"], "select": ["E", "F401"]})
    assert "Kind: ruff | Outcome: passed" in r_ok
    assert cmds_ruff_ok[0][1:5] == ["check", "--no-fix", "--output-format", "json"]
    assert "--select" in cmds_ruff_ok[0] and "E,F401" in cmds_ruff_ok[0]
    assert "--fix" not in cmds_ruff_ok[0]
    assert kwargs_ruff_ok[0]["shell"] is False

    ruff_fail_payload = [
        {
            "filename": str(tmp_path / "app.py"),
            "code": "F401",
            "message": "`os` imported but unused",
            "location": {"row": 1, "column": 8},
        }
    ]
    fake_ruff_fail, _, _ = _fake_popen_factory(json.dumps(ruff_fail_payload).encode("utf-8"), returncode=1)
    with patch.object(subprocess, "Popen", fake_ruff_fail):
        r_fail = ruff_tool.invoke({"paths": ["app.py"]})
    assert "Kind: ruff | Outcome: failed" in r_fail
    assert "F401" in r_fail
    assert "app.py:L1:C8" in r_fail


def test_run_pyright_and_ruff_reject_cmd_bat_shims_and_handle_missing_executables(
    tmp_path: Path, monkeypatch
) -> None:
    import importlib.util
    import shutil
    import sys

    import tools.verification as tv

    (tmp_path / "mod.py").write_text("x = 1\n", encoding="utf-8")
    shim_dir = tmp_path / "shims"
    shim_dir.mkdir()
    cmd_shim = shim_dir / "pyright.cmd"
    bat_shim = shim_dir / "ruff.bat"
    cmd_shim.write_text("@echo off\n", encoding="utf-8")
    bat_shim.write_text("@echo off\n", encoding="utf-8")

    # Isolated mode (-I) must be included before -m when resolving Python modules
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    assert tv._resolve_analyzer_command("pyright") == [sys.executable, "-I", "-m", "pyright"]
    assert tv._resolve_analyzer_command("ruff") == [sys.executable, "-I", "-m", "ruff"]

    fake_mod_ok, mod_cmds, _ = _fake_popen_factory(b"[]", returncode=0)
    with patch.object(subprocess, "Popen", fake_mod_ok):
        tv.run_pyright_verification(tmp_path, paths=["mod.py"])
        tv.run_ruff_verification(tmp_path, paths=["mod.py"])
    assert mod_cmds[0][:4] == [sys.executable, "-I", "-m", "pyright"]
    assert mod_cmds[1][:4] == [sys.executable, "-I", "-m", "ruff"]

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(shutil, "which", lambda name: str(cmd_shim if name == "pyright" else bat_shim))

    # .cmd and .bat shims must NEVER be resolved or launched
    if os.name == "nt":
        assert tv._resolve_analyzer_command("pyright", python_executable=shim_dir / "python.exe") is None
        assert tv._resolve_analyzer_command("ruff", python_executable=shim_dir / "python.exe") is None
        assert tv._resolve_analyzer_command("pyright", executable_override=cmd_shim) is None

    monkeypatch.setattr(tv, "_resolve_analyzer_command", lambda *_a, **_kw: None)
    tools_map = {t.name: t for t in create_verification_tools(tmp_path)}
    assert tools_map["run_pyright"].invoke({"paths": ["mod.py"]}).startswith("Error [not_found]:")
    assert tools_map["run_ruff"].invoke({"paths": ["mod.py"]}).startswith("Error [not_found]:")


def test_run_pyright_and_ruff_validation_security_timeouts_malformed_json_and_redaction(
    tmp_path: Path, monkeypatch
) -> None:
    from pydantic import ValidationError

    import tools.verification as tv

    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("hi\n", encoding="utf-8")

    tools_map = {
        t.name: t
        for t in create_verification_tools(
            tmp_path,
            max_output_chars=1200,
            redact_fn=lambda s: s.replace("SECRET_VAL", "[REDACTED]"),
        )
    }
    pyright_tool = tools_map["run_pyright"]
    ruff_tool = tools_map["run_ruff"]

    with patch.object(subprocess, "Popen", side_effect=AssertionError("Must not launch Popen")):
        for bad_args in ({"timeout_seconds": True}, {"timeout_seconds": "5"}, {"paths": "app.py"}):
            with pytest.raises(ValidationError):
                pyright_tool.invoke(bad_args)
            with pytest.raises(ValidationError):
                ruff_tool.invoke(bad_args)

        assert pyright_tool.invoke({"paths": ["../escape.py"]}).startswith("Error [path_security]:")
        assert ruff_tool.invoke({"paths": [".env"]}).startswith("Error [path_security]:")
        assert pyright_tool.invoke({"paths": ["-flag"]}).startswith("Error [invalid_arguments]:")
        assert ruff_tool.invoke({"paths": ["notes.txt"]}).startswith("Error [invalid_arguments]:")
        assert ruff_tool.invoke({"select": ["--fix"]}).startswith("Error [invalid_arguments]:")
        assert ruff_tool.invoke({"select": ["e501"]}).startswith("Error [invalid_arguments]:")
        assert ruff_tool.invoke({"select": [f"E{i}" for i in range(21)]}).startswith("Error [invalid_arguments]:")
        assert pyright_tool.invoke({"timeout_seconds": 999}).startswith("Error [invalid_arguments]:")

    monkeypatch.setattr(tv, "_resolve_analyzer_command", lambda name, **_kw: [f"C:/tools/{name}.exe"])

    # Timeout triggers tree termination and returns Error [timeout]
    fake_hang, _, _ = _fake_popen_factory(b"", hang=True)
    with patch.object(subprocess, "Popen", fake_hang), patch.object(tv, "_terminate_process_tree") as mock_kill:
        t_out = pyright_tool.invoke({"paths": ["app.py"], "timeout_seconds": 1})
        assert mock_kill.called
        assert t_out.startswith("Error [timeout]:")

    # Malformed JSON returns Error [command_failed]
    fake_bad_json, _, _ = _fake_popen_factory(b"{not-json", returncode=1)
    with patch.object(subprocess, "Popen", fake_bad_json):
        bad_out = ruff_tool.invoke({"paths": ["app.py"]})
        assert bad_out.startswith("Error [command_failed]:")

    # Output bounds and secret redaction
    secret_payload = [
        {
            "filename": str(tmp_path / "app.py"),
            "code": "E999",
            "message": f"Leaked SECRET_VAL {'x' * 500}",
            "location": {"row": i + 1, "column": 1},
        }
        for i in range(30)
    ]
    import json
    fake_big, _, _ = _fake_popen_factory(json.dumps(secret_payload).encode("utf-8"), returncode=1)
    with patch.object(subprocess, "Popen", fake_big):
        bounded_out = ruff_tool.invoke({"paths": ["app.py"]})
    assert "SECRET_VAL" not in bounded_out
    assert len(bounded_out) <= 1200


def test_run_pyright_and_ruff_agent_non_hitl_recovery_and_execution_report(
    tmp_path: Path, monkeypatch
) -> None:
    import importlib
    import json
    from unittest.mock import MagicMock

    import langchain.chat_models as lcm
    from langchain_core.messages import AIMessage

    import config as cfg_mod
    import tools.verification as tv

    (tmp_path / "app.py").write_text("x: int = 'bad'\n", encoding="utf-8")
    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=tmp_path,
        google_api_key="AIzaFakePhase9ATestKey1234567890",
        tavily_api_key="",
        assemblyai_api_key="",
    )
    monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: fake_cfg)
    monkeypatch.setattr(tv, "_resolve_analyzer_command", lambda name, **_kw: [f"C:/tools/{name}.exe"])

    scripted = [
        AIMessage(
            content="",
            tool_calls=[
                {"id": "c_pr", "name": "run_pyright", "args": {"paths": ["app.py"]}},
                {"id": "c_rf", "name": "run_ruff", "args": {"paths": ["app.py"]}},
            ],
        ),
        AIMessage(content="Found type and lint diagnostics."),
    ]
    bound_model = MagicMock()
    bound_model.invoke.side_effect = lambda *_a, **_kw: scripted.pop(0)
    fake_model = MagicMock()
    fake_model.bind_tools.return_value = bound_model
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)

    import CodingAgent

    importlib.reload(CodingAgent)
    CodingAgent.PERMISSION_STORE.clear()
    CodingAgent.RUNTIME_TRACE_STORE.clear()

    pyright_json = json.dumps(
        {
            "generalDiagnostics": [
                {
                    "file": str(tmp_path / "app.py"),
                    "severity": "error",
                    "message": "Type mismatch",
                    "rule": "reportAssignmentType",
                    "range": {"start": {"line": 0, "character": 0}},
                }
            ]
        }
    ).encode("utf-8")
    ruff_json = b"[]"

    call_idx = {"n": 0}

    class _FakeDualProc:
        def __init__(self, argv, **_kw):
            import io
            call_idx["n"] += 1
            is_pyright = "pyright" in argv[0]
            self.stdout = io.BytesIO(pyright_json if is_pyright else ruff_json)
            self.stderr = io.BytesIO(b"")
            self.pid = 7777
            self._rc = 1 if is_pyright else 0

        def wait(self, timeout=None):
            return self._rc

        def poll(self):
            return self._rc

    cfg = CodingAgent.build_run_config("t-9a-report")
    with patch.object(subprocess, "Popen", _FakeDualProc):
        res, _ = CodingAgent._run_agent_turn("check app.py", cfg, 0)

    assert res is not None
    assert "__interrupt__" not in res
    report_text = CodingAgent.get_thread_report(cfg)
    assert "pyright failed" in report_text
    assert "ruff passed" in report_text
    CodingAgent._close_active_checkpointer()


def test_run_pyright_and_ruff_use_restricted_env_excluding_secrets(
    tmp_path: Path, monkeypatch
) -> None:
    import tools.verification as tv

    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSecretGoogleKey123456")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-secret-token")
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "aai-secret-token")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-token")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret_token")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.internal:8080")

    monkeypatch.setattr(tv, "_resolve_analyzer_command", lambda name, **_kw: [f"C:/tools/{name}.exe"])
    tools_map = {t.name: t for t in create_verification_tools(tmp_path)}

    fake_pr, _, pr_kwargs = _fake_popen_factory(b"{}", returncode=0)
    with patch.object(subprocess, "Popen", fake_pr):
        tools_map["run_pyright"].invoke({"paths": ["app.py"]})

    fake_rf, _, rf_kwargs = _fake_popen_factory(b"[]", returncode=0)
    with patch.object(subprocess, "Popen", fake_rf):
        tools_map["run_ruff"].invoke({"paths": ["app.py"]})

    for kw in (pr_kwargs[0], rf_kwargs[0]):
        child_env = kw["env"]
        assert isinstance(child_env, dict)
        assert child_env.get("PYTHONDONTWRITEBYTECODE") == "1"
        assert child_env.get("PIP_NO_INDEX") == "1"
        assert "PATH" in child_env
        for secret_key in (
            "GOOGLE_API_KEY",
            "TAVILY_API_KEY",
            "ASSEMBLYAI_API_KEY",
            "OPENAI_API_KEY",
            "GITHUB_TOKEN",
            "HTTP_PROXY",
        ):
            assert secret_key not in child_env
