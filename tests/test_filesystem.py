from __future__ import annotations

import importlib
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tools.filesystem import (
    MAX_GLOB_RESULTS,
    PathSecurityError,
    create_filesystem_tools,
    resolve_workspace_path,
)


def _tool_map(workdir: Path, **kwargs):
    tools = create_filesystem_tools(workdir, **kwargs)
    return {t.name: t for t in tools}


def test_read_file_valid(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    (workdir / "hello.py").write_text('print("Hello")\n', encoding="utf-8")
    tools = _tool_map(workdir)

    result = tools["read_file"].invoke({"file_path": "hello.py"})
    assert result == 'print("Hello")\n'


def test_read_file_missing(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    tools = _tool_map(workdir)

    result = tools["read_file"].invoke({"file_path": "missing.py"})
    assert result.startswith("Error:")
    assert "does not exist" in result


def test_directory_as_file_rejected(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    (workdir / "subdir").mkdir(parents=True)
    tools = _tool_map(workdir)

    read_res = tools["read_file"].invoke({"file_path": "subdir"})
    write_res = tools["write_file"].invoke({"file_path": "subdir", "text": "x"})
    edit_res = tools["edit_file"].invoke(
        {"file_path": "subdir", "old_text": "a", "new_text": "b"}
    )

    assert read_res.startswith("Error:") and "directory" in read_res
    assert write_res.startswith("Error:") and "directory" in write_res
    assert edit_res.startswith("Error:") and "directory" in edit_res


def test_binary_file_rejected(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    (workdir / "data.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    tools = _tool_map(workdir)

    read_res = tools["read_file"].invoke({"file_path": "data.bin"})
    edit_res = tools["edit_file"].invoke(
        {"file_path": "data.bin", "old_text": "PNG", "new_text": "JPG"}
    )

    assert read_res.startswith("Error:") and "binary" in read_res.lower()
    assert edit_res.startswith("Error:") and "binary" in edit_res.lower()


def test_oversized_file_rejected(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    (workdir / "big.txt").write_text("x" * 200, encoding="utf-8")
    tools = _tool_map(workdir, max_file_bytes=64)

    read_res = tools["read_file"].invoke({"file_path": "big.txt"})
    write_res = tools["write_file"].invoke({"file_path": "new_big.txt", "text": "y" * 200})
    edit_res = tools["edit_file"].invoke(
        {"file_path": "big.txt", "old_text": "x", "new_text": "y"}
    )

    assert read_res.startswith("Error:") and "large" in read_res.lower()
    assert write_res.startswith("Error:") and "size" in write_res.lower()
    assert edit_res.startswith("Error:") and "large" in edit_res.lower()


def test_write_file_create_and_replace_and_append(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    tools = _tool_map(workdir)

    created = tools["write_file"].invoke(
        {"file_path": "nested/app.py", "text": "v = 1\n"}
    )
    assert created.startswith("Created nested/app.py")
    assert (workdir / "nested" / "app.py").read_text(encoding="utf-8") == "v = 1\n"

    replaced = tools["write_file"].invoke(
        {"file_path": "nested/app.py", "text": "v = 2\n"}
    )
    assert replaced.startswith("Replaced nested/app.py")
    assert (workdir / "nested" / "app.py").read_text(encoding="utf-8") == "v = 2\n"

    appended = tools["write_file"].invoke(
        {"file_path": "nested/app.py", "text": "w = 3\n", "append": True}
    )
    assert appended.startswith("Appended to nested/app.py")
    assert (workdir / "nested" / "app.py").read_text(encoding="utf-8") == "v = 2\nw = 3\n"


def test_edit_file_unique_match_preserves_unrelated_content(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    target = workdir / "add.py"
    target.write_text("a = 2\nb = 3\nprint('Sum:', a - b)\n", encoding="utf-8")
    tools = _tool_map(workdir)

    res = tools["edit_file"].invoke(
        {
            "file_path": "add.py",
            "old_text": "print('Sum:', a - b)",
            "new_text": "print('Sum:', a + b)",
        }
    )
    assert res == "Updated add.py (1 replacement)."
    assert target.read_text(encoding="utf-8") == "a = 2\nb = 3\nprint('Sum:', a + b)\n"


def test_edit_file_missing_match_preserves_file(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    target = workdir / "sample.py"
    original = "x = 1\n"
    target.write_text(original, encoding="utf-8")
    tools = _tool_map(workdir)

    res = tools["edit_file"].invoke(
        {"file_path": "sample.py", "old_text": "y = 2", "new_text": "y = 3"}
    )
    assert res.startswith("Error:") and "not found" in res
    assert target.read_text(encoding="utf-8") == original


def test_edit_file_multiple_matches_rejected_unless_replace_all(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    target = workdir / "dup.py"
    original = "x = 1\nx = 1\ny = 2\n"
    target.write_text(original, encoding="utf-8")
    tools = _tool_map(workdir)

    rejected = tools["edit_file"].invoke(
        {"file_path": "dup.py", "old_text": "x = 1", "new_text": "x = 2"}
    )
    assert rejected.startswith("Error:") and "found 2 times" in rejected
    assert target.read_text(encoding="utf-8") == original

    replaced_all = tools["edit_file"].invoke(
        {
            "file_path": "dup.py",
            "old_text": "x = 1",
            "new_text": "x = 2",
            "replace_all": True,
        }
    )
    assert replaced_all == "Updated dup.py (2 replacements)."
    assert target.read_text(encoding="utf-8") == "x = 2\nx = 2\ny = 2\n"


def test_edit_file_empty_old_text_rejected(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    (workdir / "empty.py").write_text("", encoding="utf-8")
    tools = _tool_map(workdir)

    res = tools["edit_file"].invoke(
        {"file_path": "empty.py", "old_text": "", "new_text": "x = 1"}
    )
    assert res == "Error: old_text must not be empty."
    assert (workdir / "empty.py").read_text(encoding="utf-8") == ""


def test_parent_directory_traversal_rejected(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    (tmp_path / "secret.txt").write_text("top-secret", encoding="utf-8")
    tools = _tool_map(workdir)

    for bad_path in ("../secret.txt", "..\\secret.txt", "sub/../../secret.txt"):
        assert "outside" in tools["read_file"].invoke({"file_path": bad_path}).lower() or "traversal" in tools["read_file"].invoke({"file_path": bad_path}).lower()
        assert tools["write_file"].invoke({"file_path": bad_path, "text": "x"}).startswith("Error:")
        assert tools["edit_file"].invoke(
            {"file_path": bad_path, "old_text": "a", "new_text": "b"}
        ).startswith("Error:")
    assert tools["glob_search"].invoke({"pattern": "*.txt", "path": ".."}).startswith("Error:")
    assert tools["grep_search"].invoke({"pattern": "secret", "path": ".."}).startswith("Error:")


def test_absolute_windows_and_unc_paths_rejected(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    outside = (tmp_path / "outside.txt").resolve()
    outside.write_text("secret", encoding="utf-8")
    tools = _tool_map(workdir)

    for bad in (
        str(outside),
        "C:\\Windows\\win.ini",
        "D:\\secret.txt",
        "\\\\server\\share\\file.txt",
        "/etc/passwd",
    ):
        res = tools["read_file"].invoke({"file_path": bad})
        assert res.startswith("Error:")
        assert "outside" in res.lower()
        w_res = tools["write_file"].invoke({"file_path": bad, "text": "x"})
        assert w_res.startswith("Error:")


def test_external_symlink_rejected(tmp_path: Path, monkeypatch) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    outside = (tmp_path / "outside_secret.txt").resolve()
    outside.write_text("outside", encoding="utf-8")
    link = workdir / "escape.txt"

    symlink_created = False
    try:
        os.symlink(outside, link)
        symlink_created = True
    except OSError:
        # Windows without Developer Mode raises WinError 1314; create regular placeholder
        # and simulate symlink metadata so symlink-escape guards are still verified.
        link.write_text("placeholder", encoding="utf-8")
        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve
        orig_readlink = os.readlink

        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self.name == "escape.txt" else orig_is_symlink(self),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: outside if self.name == "escape.txt" else orig_resolve(self, strict=strict),
        )
        monkeypatch.setattr(
            os,
            "readlink",
            lambda p, *a, **kw: str(outside) if Path(p).name == "escape.txt" else orig_readlink(p, *a, **kw),
        )

    tools = _tool_map(workdir)
    read_res = tools["read_file"].invoke({"file_path": "escape.txt"})
    write_res = tools["write_file"].invoke({"file_path": "escape.txt", "text": "x"})
    edit_res = tools["edit_file"].invoke(
        {"file_path": "escape.txt", "old_text": "outside", "new_text": "pwned"}
    )
    glob_res = tools["glob_search"].invoke({"pattern": "*.txt"})
    grep_res = tools["grep_search"].invoke({"pattern": "outside"})

    assert read_res.startswith("Error:") and "outside" in read_res.lower()
    assert write_res.startswith("Error:") and "outside" in write_res.lower()
    assert edit_res.startswith("Error:") and "outside" in edit_res.lower()
    assert "escape.txt" not in glob_res
    assert "escape.txt" not in grep_res
    assert outside.read_text(encoding="utf-8") == "outside"
    if symlink_created:
        assert link.is_symlink()


def test_internal_symlink_allowed(tmp_path: Path, monkeypatch) -> None:
    workdir = (tmp_path / "ws").resolve()
    workdir.mkdir()
    real_file = workdir / "hello.py"
    real_file.write_text('print("internal")\n', encoding="utf-8")
    alias = workdir / "alias.py"

    try:
        os.symlink(real_file, alias)
    except OSError:
        alias.write_text('print("internal")\n', encoding="utf-8")
        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve
        orig_readlink = os.readlink

        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self.name == "alias.py" else orig_is_symlink(self),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: real_file if self.name == "alias.py" else orig_resolve(self, strict=strict),
        )
        monkeypatch.setattr(
            os,
            "readlink",
            lambda p, *a, **kw: str(real_file) if Path(p).name == "alias.py" else orig_readlink(p, *a, **kw),
        )

    resolved = resolve_workspace_path(workdir, "alias.py")
    assert resolved == real_file
    tools = _tool_map(workdir)
    assert tools["read_file"].invoke({"file_path": "alias.py"}) == 'print("internal")\n'


def test_glob_search_results_and_empty(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    (workdir / "utils").mkdir(parents=True)
    (workdir / "hello.py").write_text("print(1)\n", encoding="utf-8")
    (workdir / "utils" / "calculator.py").write_text("def add(a, b): return a + b\n", encoding="utf-8")
    (workdir / "README.md").write_text("# hi\n", encoding="utf-8")
    tools = _tool_map(workdir)

    all_py = tools["glob_search"].invoke({"pattern": "**/*.py"})
    assert all_py.splitlines() == ["hello.py", "utils/calculator.py"]

    dirs = tools["glob_search"].invoke({"pattern": "utils"})
    assert dirs == "utils"

    none = tools["glob_search"].invoke({"pattern": "**/*.rs"})
    assert none == "No files found."


def test_glob_search_wildcards_respect_path_segments(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    (workdir / "pkg" / "sub" / "nested").mkdir(parents=True)

    (workdir / "root.py").write_text("", encoding="utf-8")
    (workdir / "pkg" / "module.py").write_text("", encoding="utf-8")
    (workdir / "pkg" / "sub" / "deep1.py").write_text("", encoding="utf-8")
    (workdir / "pkg" / "sub" / "nested" / "deep1.py").write_text("", encoding="utf-8")

    tools = _tool_map(workdir)

    assert tools["glob_search"].invoke({"pattern": "*.py"}) == "root.py"

    assert tools["glob_search"].invoke({"pattern": "pkg/*/deep?.py"}) == (
        "pkg/sub/deep1.py"
    )

    assert tools["glob_search"].invoke({"pattern": "pkg/**/deep?.py"}).splitlines() == [
        "pkg/sub/deep1.py",
        "pkg/sub/nested/deep1.py",
    ]


def test_grep_search_results_line_numbers_and_modes(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    (workdir / "utils").mkdir(parents=True)
    (workdir / "hello.py").write_text('print("Hello")\n', encoding="utf-8")
    (workdir / "utils" / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (workdir / "notes.txt").write_text("return nothing\n", encoding="utf-8")
    (workdir / "img.bin").write_bytes(b"\x00return\x00")
    tools = _tool_map(workdir)

    content_res = tools["grep_search"].invoke({"pattern": "return", "include": "*.py"})
    assert content_res == "utils/calc.py:2:    return a + b"

    files_res = tools["grep_search"].invoke(
        {"pattern": "return|print", "output_mode": "files_with_matches"}
    )
    assert files_res.splitlines() == ["hello.py", "notes.txt", "utils/calc.py"]

    count_res = tools["grep_search"].invoke(
        {"pattern": "return", "output_mode": "count"}
    )
    assert count_res.splitlines() == ["notes.txt:1", "utils/calc.py:1"]


def test_search_exclusions_and_normalized_relative_paths(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    for ignored in (".venv/Lib", "__pycache__", ".git/objects", ".pytest_cache"):
        p = workdir / ignored
        p.mkdir(parents=True)
        (p / "ignored.py").write_text("needle = 1\n", encoding="utf-8")

    (workdir / "pkg" / "sub").mkdir(parents=True)
    (workdir / "pkg" / "sub" / "mod.py").write_text("needle = 2\n", encoding="utf-8")
    tools = _tool_map(workdir)

    glob_res = tools["glob_search"].invoke({"pattern": "**/*.py"})
    grep_res = tools["grep_search"].invoke({"pattern": "needle"})

    assert glob_res == "pkg/sub/mod.py"
    assert grep_res == "pkg/sub/mod.py:1:needle = 2"
    assert "\\" not in glob_res
    assert not glob_res.startswith("/")
    assert "\\" not in grep_res
    assert not grep_res.startswith("/")


def test_coding_agent_registers_and_invokes_new_filesystem_tools(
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
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: MagicMock())

    orig_cwd = Path.cwd()
    try:
        import skyre

        importlib.reload(skyre)
        tool_names = [t.name for t in skyre.TOOLS]
        for expected in ("read_file", "write_file", "glob_search", "grep_search", "edit_file"):
            assert expected in tool_names

        assert skyre.glob_search.invoke({"pattern": "**/*.py"}).splitlines() == [
            "add.py",
            "hello.py",
            "utils/calculator.py",
        ]
        assert "a - b" in skyre.read_file.invoke({"file_path": "add.py"})
        assert "PathSecurityError" not in skyre.read_file.invoke({"file_path": "../secret.txt"})
        assert skyre.read_file.invoke({"file_path": "../secret.txt"}).startswith("Error:")
    finally:
        os.chdir(orig_cwd)


def test_read_file_line_ranges_line_numbers_and_bounds(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    (workdir / "multi.py").write_text("line1\nline2\nline3\nline4\nline5\n", encoding="utf-8")
    (workdir / "empty.py").write_text("", encoding="utf-8")
    tools = _tool_map(workdir, max_read_lines=3)

    # Default read preserves exact existing behavior
    assert tools["read_file"].invoke({"file_path": "multi.py"}) == "line1\nline2\nline3\nline4\nline5\n"

    # Line range without line numbers
    assert (
        tools["read_file"].invoke({"file_path": "multi.py", "start_line": 2, "end_line": 4})
        == "line2\nline3\nline4"
    )

    # Line range with 1-based line numbers
    assert (
        tools["read_file"].invoke(
            {"file_path": "multi.py", "start_line": 2, "end_line": 3, "line_numbers": True}
        )
        == "2: line2\n3: line3"
    )

    # Clamped end_line exceeding file length includes informative notice
    clamped = tools["read_file"].invoke(
        {"file_path": "multi.py", "start_line": 4, "end_line": 99, "line_numbers": True}
    )
    assert "4: line4\n5: line5" in clamped
    assert "exceeded file length" in clamped

    # Output cap when reading whole file with line_numbers=True
    capped = tools["read_file"].invoke({"file_path": "multi.py", "line_numbers": True})
    assert "1: line1\n2: line2\n3: line3" in capped
    assert "4: line4" not in capped
    assert "Output capped at 3 lines" in capped

    # Invalid ranges and out-of-range start_line
    assert tools["read_file"].invoke({"file_path": "multi.py", "start_line": 0}).startswith("Error:")
    assert tools["read_file"].invoke({"file_path": "multi.py", "end_line": 0}).startswith("Error:")
    assert tools["read_file"].invoke(
        {"file_path": "multi.py", "start_line": 4, "end_line": 2}
    ).startswith("Error:")
    assert tools["read_file"].invoke({"file_path": "multi.py", "start_line": 10}).startswith("Error:")

    # Empty file with range/line_numbers
    assert "empty file" in tools["read_file"].invoke(
        {"file_path": "empty.py", "start_line": 1, "end_line": 5}
    ).lower()


def test_glob_search_max_results_deterministic_order_and_truncation(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    for idx in range(6):
        (workdir / f"file_{idx:02d}.py").write_text(f"x = {idx}\n", encoding="utf-8")

    tools = _tool_map(workdir)

    bounded = tools["glob_search"].invoke({"pattern": "*.py", "max_results": 3})
    lines = bounded.splitlines()
    assert lines[:3] == ["file_00.py", "file_01.py", "file_02.py"]
    assert "truncated at 3" in lines[3]

    exact = tools["glob_search"].invoke({"pattern": "*.py", "max_results": 6})
    assert exact.splitlines() == [f"file_{i:02d}.py" for i in range(6)]


def test_glob_search_enforces_max_glob_results_cap_and_invalid_values(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    total_files = MAX_GLOB_RESULTS + 15
    for idx in range(total_files):
        (workdir / f"item_{idx:04d}.py").write_text("", encoding="utf-8")

    tools = _tool_map(workdir)

    assert tools["glob_search"].invoke({"pattern": "*.py", "max_results": 0}).startswith("Error:")
    assert tools["glob_search"].invoke({"pattern": "*.py", "max_results": -5}).startswith("Error:")

    capped = tools["glob_search"].invoke({"pattern": "*.py", "max_results": 50000})
    lines = capped.splitlines()
    assert len(lines) == MAX_GLOB_RESULTS + 1
    assert lines[:MAX_GLOB_RESULTS] == [f"item_{idx:04d}.py" for idx in range(MAX_GLOB_RESULTS)]
    assert f"truncated at {MAX_GLOB_RESULTS}" in lines[-1]

    assert tools["glob_search"].invoke({"pattern": "*.py", "max_results": 0}).startswith("Error:")


def test_dotenv_files_blocked_across_read_grep_glob_and_symlinks(
    tmp_path: Path, monkeypatch
) -> None:
    workdir = tmp_path / "ws"
    (workdir / "nested" / "deep").mkdir(parents=True)
    (workdir / ".env_dir").mkdir()

    secret_token = "DO_NOT_EXPOSE_DOTENV_SECRET_12345"
    env_variants = [
        workdir / ".env",
        workdir / ".env.local",
        workdir / ".env.development",
        workdir / ".env.production",
        workdir / ".env.test",
        workdir / ".env.staging",
        workdir / ".ENV",
        workdir / ".Env.Local",
        workdir / "nested" / ".env",
        workdir / "nested" / "deep" / ".env.production",
    ]
    for p in env_variants:
        p.write_text(f"API_SECRET={secret_token}\n", encoding="utf-8")

    # Ordinary files (including .environment, .env_dir, .envrc, and source files) remain accessible
    (workdir / ".environment").write_text("ORDINARY_ENV_MARKER = 'env_ok'\n", encoding="utf-8")
    (workdir / ".env_dir" / "inside.txt").write_text("ORDINARY_ENVDIR_MARKER = 'dir_ok'\n", encoding="utf-8")
    (workdir / ".envrc").write_text("ORDINARY_ENVRC_MARKER = 'rc_ok'\n", encoding="utf-8")
    (workdir / "nested" / ".environment").write_text("NESTED_ENVIRONMENT_OK = True\n", encoding="utf-8")
    (workdir / "config.py").write_text(
        "# Load settings from environment variables\nAPP_MODE = 'dev'\n",
        encoding="utf-8",
    )
    (workdir / "nested" / "env_helper.py").write_text(
        "def get_env_name():\n    return 'production'\n",
        encoding="utf-8",
    )

    tools = _tool_map(workdir)

    # Direct, relative, trailing-dot, nested, and case-variant read_file attempts blocked
    for bad_path in (
        ".env",
        "./.env",
        ".env.",
        ".env.local",
        ".env.development",
        ".env.production",
        ".env.test",
        ".env.staging",
        ".ENV",
        ".Env.Local",
        "nested/.env",
        "nested\\.env",
        "nested/deep/.env.production",
    ):
        res = tools["read_file"].invoke({"file_path": bad_path})
        assert res.startswith("Error:"), f"Expected rejection for {bad_path}"
        assert secret_token not in res
        assert "restricted" in res.lower()

    # Protected writes and edits rejected cleanly without altering existing files or disclosing secrets
    orig_env_content = (workdir / ".env").read_text(encoding="utf-8")
    orig_local_content = (workdir / ".env.local").read_text(encoding="utf-8")
    for target_env in (".env", ".env.local"):
        w_res = tools["write_file"].invoke({"file_path": target_env, "text": "OVERWRITE=1\n"})
        assert w_res.startswith("Error:") and "restricted" in w_res.lower()
        assert secret_token not in w_res
        e_res = tools["edit_file"].invoke(
            {"file_path": target_env, "old_text": "API_SECRET", "new_text": "X"}
        )
        assert e_res.startswith("Error:") and "restricted" in e_res.lower()
        assert secret_token not in e_res

    assert (workdir / ".env").read_text(encoding="utf-8") == orig_env_content
    assert (workdir / ".env.local").read_text(encoding="utf-8") == orig_local_content

    # Shared boundary resolve_workspace_path rejects direct .env* access
    with pytest.raises(PathSecurityError):
        resolve_workspace_path(workdir, ".env.local")

    # Internal symlink pointing to .env must also be blocked across read, grep, and glob
    link_to_env = workdir / "alias_config.txt"
    symlink_marker = "SYMLINK_PLACEHOLDER_ONLY"
    try:
        os.symlink(workdir / ".env", link_to_env)
    except OSError:
        link_to_env.write_text(symlink_marker, encoding="utf-8")
        orig_is_sym = Path.is_symlink
        orig_resolve = Path.resolve
        orig_readlink = os.readlink
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda s: True if s.name == "alias_config.txt" else orig_is_sym(s),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda s, strict=False: (workdir / ".env").resolve()
            if s.name == "alias_config.txt"
            else orig_resolve(s, strict=strict),
        )
        monkeypatch.setattr(
            os,
            "readlink",
            lambda p, *a, **kw: str(workdir / ".env")
            if Path(p).name == "alias_config.txt"
            else orig_readlink(p, *a, **kw),
        )

    sym_res = tools["read_file"].invoke({"file_path": "alias_config.txt"})
    assert sym_res.startswith("Error:") and secret_token not in sym_res
    assert tools["grep_search"].invoke({"pattern": symlink_marker}) == "No matches found."
    assert tools["glob_search"].invoke({"pattern": "alias_config.txt"}) == "No files found."

    # grep_search against root, nested dirs, direct .env path, and include='.env*' cannot expose contents
    for mode in ("content", "files_with_matches", "count"):
        g_all = tools["grep_search"].invoke({"pattern": secret_token, "output_mode": mode})
        assert g_all == "No matches found."
        assert secret_token not in g_all

    g_nested = tools["grep_search"].invoke({"pattern": "API_SECRET", "path": "nested"})
    assert g_nested == "No matches found."

    g_inc = tools["grep_search"].invoke({"pattern": ".*", "include": ".env*"})
    assert secret_token not in g_inc
    assert "API_SECRET" not in g_inc
    assert tools["grep_search"].invoke({"pattern": ".*", "include": ".env.*"}) == "No matches found."

    g_direct = tools["grep_search"].invoke({"pattern": "API_SECRET", "path": ".env"})
    assert g_direct.startswith("Error:") and secret_token not in g_direct

    # glob_search does not expose .env or .env.*, while ordinary .environment/.envrc remain visible
    assert tools["glob_search"].invoke({"pattern": "**/.env.*"}) == "No files found."
    assert tools["glob_search"].invoke({"pattern": ".env"}) == "No files found."
    glob_env_prefix = tools["glob_search"].invoke({"pattern": "**/.env*"})
    assert ".env\n" not in glob_env_prefix and ".env.local" not in glob_env_prefix
    assert ".environment" in glob_env_prefix

    # Ordinary dot-prefixed and source files remain fully readable, grep-searchable, and glob-searchable
    assert "ORDINARY_ENV_MARKER" in tools["read_file"].invoke({"file_path": ".environment"})
    assert "ORDINARY_ENVDIR_MARKER" in tools["read_file"].invoke({"file_path": ".env_dir/inside.txt"})
    assert "ORDINARY_ENVRC_MARKER" in tools["read_file"].invoke({"file_path": ".envrc"})
    assert "NESTED_ENVIRONMENT_OK" in tools["read_file"].invoke({"file_path": "nested/.environment"})
    assert "APP_MODE = 'dev'" in tools["read_file"].invoke({"file_path": "config.py"})
    assert "get_env_name" in tools["read_file"].invoke({"file_path": "nested/env_helper.py"})
    assert ".environment:1:ORDINARY_ENV_MARKER" in tools["grep_search"].invoke({"pattern": "ORDINARY_ENV_MARKER"})
    assert ".env_dir/inside.txt:1:ORDINARY_ENVDIR_MARKER" in tools["grep_search"].invoke({"pattern": "ORDINARY_ENVDIR_MARKER"})
    assert ".envrc:1:ORDINARY_ENVRC_MARKER" in tools["grep_search"].invoke({"pattern": "ORDINARY_ENVRC_MARKER"})
    assert "nested/.environment" in tools["glob_search"].invoke({"pattern": "**/.environment"})
    normal_grep = tools["grep_search"].invoke({"pattern": "APP_MODE"})
    assert "config.py:2:APP_MODE = 'dev'" in normal_grep

    # Error classifier recognizes blocked .env errors as non-recoverable path_security
    from agent.errors import classify_tool_output

    for op_name, out_text in (
        ("read_file", tools["read_file"].invoke({"file_path": ".env"})),
        ("write_file", tools["write_file"].invoke({"file_path": ".env", "text": "x"})),
        ("edit_file", tools["edit_file"].invoke({"file_path": ".env.local", "old_text": "a", "new_text": "b"})),
    ):
        classified = classify_tool_output(out_text, tool_name=op_name)
        assert classified is not None
        assert classified.category == "path_security"
        assert classified.is_recoverable is False


def test_normalize_windows_extended_path_helper() -> None:
    from tools.filesystem import _normalize_windows_extended_path

    # Drive-absolute extended-length paths
    assert _normalize_windows_extended_path(r"\\?\C:\Users\runneradmin\ws\hello.py") == r"C:\Users\runneradmin\ws\hello.py"
    assert _normalize_windows_extended_path(r"\\?\C:\\") == r"C:\\"

    # Extended-length UNC paths
    assert _normalize_windows_extended_path(r"\\?\UNC\server\share\ws\hello.py") == r"\\server\share\ws\hello.py"
    assert _normalize_windows_extended_path(r"\\?\unc\server\share\file.txt") == r"\\server\share\file.txt"

    # Ordinary paths unchanged
    for ordinary in (
        r"C:\ws\hello.py",
        "/tmp/ws/hello.py",
        "relative/path.py",
        r"\\server\share\ws\hello.py",
    ):
        assert _normalize_windows_extended_path(ordinary) == ordinary

    # Drive-relative and unsupported device namespace paths unchanged
    for unsupported in (
        r"\\?\D:",
        r"\\?\D:relative.py",
        r"\\?\Volume{12345678-1234-1234-1234-1234567890ab}\ws\hello.py",
        r"\\?\GlobalRoot\Device\HarddiskVolume1\hello.py",
        r"\\.\C:\ws\hello.py",
        r"\\?\PIPE\my_pipe",
        r"\\?\UNC\server_without_share",
    ):
        assert _normalize_windows_extended_path(unsupported) == unsupported


@pytest.mark.skipif(os.name != "nt", reason="Windows-specific extended-length Path containment")
def test_extended_length_symlink_targets_containment(tmp_path: Path, monkeypatch) -> None:
    from tools.filesystem import _ensure_link_stays_inside_workdir

    workdir = (tmp_path / "ws").resolve()
    workdir.mkdir()
    internal_file = workdir / "hello.py"
    internal_file.write_text('print("ok")\n', encoding="utf-8")
    outside_file = (tmp_path / "outside.py").resolve()
    outside_file.write_text('print("secret")\n', encoding="utf-8")

    link_path = workdir / "link.py"
    link_path.write_text("placeholder\n", encoding="utf-8")

    orig_is_symlink = Path.is_symlink
    orig_resolve = Path.resolve
    orig_readlink = os.readlink

    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda self: True if self.name == "link.py" else orig_is_symlink(self),
    )

    # 1. Internal drive-absolute extended-length target (\\?\C:\...): accepted
    ext_internal = f"\\\\?\\{internal_file}"
    monkeypatch.setattr(
        Path,
        "resolve",
        lambda self, strict=False: internal_file if self.name == "link.py" else orig_resolve(self, strict=strict),
    )
    monkeypatch.setattr(
        os,
        "readlink",
        lambda p, *a, **kw: ext_internal if Path(p).name == "link.py" else orig_readlink(p, *a, **kw),
    )
    assert resolve_workspace_path(workdir, "link.py") == internal_file

    # 2. External drive-absolute extended-length target: rejected
    ext_outside = f"\\\\?\\{outside_file}"
    monkeypatch.setattr(
        os,
        "readlink",
        lambda p, *a, **kw: ext_outside if Path(p).name == "link.py" else orig_readlink(p, *a, **kw),
    )
    with pytest.raises(PathSecurityError):
        resolve_workspace_path(workdir, "link.py")

    # 3. Internal extended-length UNC target (\\?\UNC\server\share\workspace\file.py): accepted
    unc_workdir = Path(r"\\server\share\workspace")
    unc_link = unc_workdir / "link.py"
    unc_target = unc_workdir / "file.py"
    monkeypatch.setattr(
        Path,
        "resolve",
        lambda self, strict=False: (
            unc_target
            if self == unc_link
            else (self if str(self).startswith(r"\\server\share\workspace") else orig_resolve(self, strict=strict))
        ),
    )
    monkeypatch.setattr(
        os,
        "readlink",
        lambda p, *a, **kw: r"\\?\UNC\server\share\workspace\file.py"
        if Path(p) == unc_link
        else orig_readlink(p, *a, **kw),
    )
    _ensure_link_stays_inside_workdir(unc_link, unc_workdir, "link.py")

    # 4. External extended-length UNC target: rejected
    monkeypatch.setattr(
        os,
        "readlink",
        lambda p, *a, **kw: r"\\?\UNC\evil-server\share\secret.txt"
        if Path(p) == unc_link
        else orig_readlink(p, *a, **kw),
    )
    with pytest.raises(PathSecurityError):
        _ensure_link_stays_inside_workdir(unc_link, unc_workdir, "link.py")

    # 5. Unsupported device namespace and drive-relative targets: rejected
    for unsupported_target in (
        r"\\?\Volume{12345678-1234-1234-1234-1234567890ab}\ws\hello.py",
        r"\\?\D:",
    ):
        monkeypatch.setattr(
            os,
            "readlink",
            lambda p, *a, _tgt=unsupported_target, **kw: _tgt if Path(p).name == "link.py" else orig_readlink(p, *a, **kw),
        )
        with pytest.raises(PathSecurityError):
            resolve_workspace_path(workdir, "link.py")
