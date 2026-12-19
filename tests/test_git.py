from __future__ import annotations

import importlib
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from tools.git import create_git_tools
from tools.terminal import build_restricted_env


def _git_bin() -> str:
    git_exe = shutil.which("git")
    assert git_exe, "git executable is required for tests/test_git.py"
    return git_exe


def _run_git_setup(repo: Path, *args: str) -> None:
    env = build_restricted_env()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = "nul" if os.name == "nt" else "/dev/null"
    proc = subprocess.run(
        [
            _git_bin(),
            "-c",
            "user.name=Test User",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, f"git {args} failed: {proc.stderr}"


def _git_map(
    workdir: Path,
    *,
    redact_fn=None,
    timeout_seconds: int = 15,
    max_capture_bytes: int | None = None,
) -> dict:
    kwargs = {"redact_fn": redact_fn, "timeout_seconds": timeout_seconds}
    if max_capture_bytes is not None:
        kwargs["max_capture_bytes"] = max_capture_bytes
    tools = create_git_tools(workdir, **kwargs)
    return {t.name: t for t in tools}


def _make_marker_hook(script_base: Path, marker_path: Path) -> str:
    """Create a reliable direct executable hook script that writes marker_path if run."""
    if os.name == "nt":
        script = script_base.with_suffix(".bat")
        script.write_text(f'@echo off\necho pwned > "{marker_path}"\n', encoding="utf-8")
        return script.as_posix()
    script = script_base.with_suffix(".sh")
    script.write_text(f'#!/bin/sh\necho pwned > "{marker_path}"\n', encoding="utf-8")
    script.chmod(0o755)
    return script.as_posix()


def test_git_clean_dirty_staged_unstaged_untracked_and_history(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _run_git_setup(repo, "init")
    (repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    _run_git_setup(repo, "add", "app.py")
    _run_git_setup(repo, "commit", "-m", "Initial commit")

    tools = _git_map(repo)

    clean_status = tools["git_status"].invoke({})
    assert "State: clean" in clean_status
    assert tools["git_diff"].invoke({}) == "No differences found."

    # Stage one change, leave another unstaged, and add an untracked file
    (repo / "staged.txt").write_text("staged v1\n", encoding="utf-8")
    _run_git_setup(repo, "add", "staged.txt")
    (repo / "app.py").write_text("def add(a, b):\n    return a + b + 1\n", encoding="utf-8")
    (repo / "untracked.md").write_text("# Notes\n", encoding="utf-8")

    dirty_status = tools["git_status"].invoke({})
    assert "State: dirty" in dirty_status
    assert "Staged (1):" in dirty_status and "staged.txt" in dirty_status
    assert "Unstaged (1):" in dirty_status and "app.py" in dirty_status
    assert "Untracked (1):" in dirty_status and "untracked.md" in dirty_status

    unstaged_diff = tools["git_diff"].invoke({})
    assert "app.py" in unstaged_diff
    assert "+    return a + b + 1" in unstaged_diff
    assert "staged.txt" not in unstaged_diff

    staged_diff = tools["git_diff"].invoke({"staged": True})
    assert "staged.txt" in staged_diff
    assert "+staged v1" in staged_diff
    assert "return a + b + 1" not in staged_diff

    ref_diff = tools["git_diff"].invoke({"ref": "HEAD", "file_path": "app.py"})
    assert "return a + b + 1" in ref_diff

    log_out = tools["git_log"].invoke({"max_count": 5})
    assert "Initial commit" in log_out
    assert "[Test User]" in log_out


def test_git_renames_unusual_unicode_binary_and_unborn_head(tmp_path: Path) -> None:
    repo = tmp_path / "unicode_repo"
    repo.mkdir()
    _run_git_setup(repo, "init")

    tools = _git_map(repo)
    unborn_status = tools["git_status"].invoke({})
    assert "Branch:" in unborn_status
    assert "no commits yet" in tools["git_log"].invoke({}).lower()
    assert "unborn HEAD" in tools["git_diff"].invoke({"ref": "HEAD"})

    # Stage on unborn HEAD works
    (repo / "early.txt").write_text("hello unborn\n", encoding="utf-8")
    _run_git_setup(repo, "add", "early.txt")
    assert "+hello unborn" in tools["git_diff"].invoke({"staged": True})

    # Commit Unicode filename, spaces in filename, binary file, and rename
    space_file = repo / "hello world (1).txt"
    unicode_file = repo / "సందేశం_हिन्दी.py"
    bin_file = repo / "blob.bin"
    space_file.write_text("line1\n", encoding="utf-8")
    unicode_file.write_text("msg = 'నమస్తే'\n", encoding="utf-8")
    bin_file.write_bytes(b"\x00\x01\x02PNG\x89\xff\x00")
    _run_git_setup(repo, "add", "hello world (1).txt", "సందేశం_हिन्दी.py", "blob.bin")
    _run_git_setup(repo, "commit", "-m", "Add తెలుగు & हिन्दी files")

    # Rename file and modify binary + space file
    _run_git_setup(repo, "mv", "early.txt", "renamed file.txt")
    bin_file.write_bytes(b"\x00\x01\x02PNG\x89\xff\x99\xaa")
    space_file.write_text("line1\nline2\n", encoding="utf-8")

    st = tools["git_status"].invoke({})
    assert "early.txt -> renamed file.txt" in st
    assert "hello world (1).txt" in st
    assert "blob.bin" in st

    diff_out = tools["git_diff"].invoke({})
    assert "Binary files" in diff_out
    assert "+line2" in diff_out

    log_out = tools["git_log"].invoke({"file_path": "సందేశం_हिन्दी.py"})
    assert "తెలుగు" in log_out and "हिन्दी" in log_out


def test_git_workspace_confinement_blocks_nongit_parent_escape_and_external_gitdir(
    tmp_path: Path,
) -> None:
    # 1. Plain non-git directory
    plain = tmp_path / "plain_dir"
    plain.mkdir()
    plain_tools = _git_map(plain)
    assert "Not a Git repository" in plain_tools["git_status"].invoke({})
    assert "Not a Git repository" in plain_tools["git_diff"].invoke({})
    assert "Not a Git repository" in plain_tools["git_log"].invoke({})

    # 2. Nested non-git directory inside a parent Git repo must NOT inspect parent repo
    parent_repo = tmp_path / "parent_repo"
    parent_repo.mkdir()
    _run_git_setup(parent_repo, "init")
    (parent_repo / "root_secret.py").write_text("ROOT = 1\n", encoding="utf-8")
    _run_git_setup(parent_repo, "add", "root_secret.py")
    _run_git_setup(parent_repo, "commit", "-m", "Parent secret commit")

    nested_nongit = parent_repo / "nested_nongit"
    nested_nongit.mkdir()
    nested_tools = _git_map(nested_nongit)
    assert "Not a Git repository" in nested_tools["git_status"].invoke({})
    assert "Not a Git repository" in nested_tools["git_log"].invoke({})
    assert "Not a Git repository" in nested_tools["git_diff"].invoke({})

    # 3. External .git gitdir link file (worktree/submodule pointing outside workspace) is rejected
    outside_git = tmp_path / "outside_gitdir"
    outside_git.mkdir()
    _run_git_setup(outside_git, "init")
    ext_ws = tmp_path / "ext_gitdir_ws"
    ext_ws.mkdir()
    (ext_ws / ".git").write_text(f"gitdir: {outside_git / '.git'}\n", encoding="utf-8")
    ext_tools = _git_map(ext_ws)
    for tname in ("git_status", "git_diff", "git_log"):
        res = ext_tools[tname].invoke({})
        assert "path_security" in res and "outside the workspace" in res

    # 4. Internal .git gitdir link + internal commondir + internal alternates work;
    #    external alternates / commondir / symlink .git are rejected.
    int_ws = tmp_path / "int_gitdir_ws"
    (int_ws / ".modules").mkdir(parents=True)
    internal_target = int_ws / ".modules" / "core"
    _run_git_setup(int_ws, "init", "--separate-git-dir", str(internal_target))
    (int_ws / ".gitignore").write_text(".modules/\n", encoding="utf-8")
    (int_ws / "inside.txt").write_text("internal repo\n", encoding="utf-8")
    _run_git_setup(int_ws, "add", ".gitignore", "inside.txt")
    _run_git_setup(int_ws, "commit", "-m", "Internal gitdir commit")
    int_tools = _git_map(int_ws)
    assert "State: clean" in int_tools["git_status"].invoke({})
    assert int_tools["git_diff"].invoke({}) == "No differences found."
    assert "Internal gitdir commit" in int_tools["git_log"].invoke({})

    # Internal alternate object store inside workspace is allowed; external alternate is rejected
    alt_inside = int_ws / ".alt_objects"
    alt_inside.mkdir()
    alt_file = internal_target / "objects" / "info" / "alternates"
    alt_file.write_text(f"{alt_inside}\n", encoding="utf-8")
    assert "State: clean" in int_tools["git_status"].invoke({})

    alt_outside = tmp_path / "outside_alt_objects"
    alt_outside.mkdir()
    alt_file.write_text(f"{alt_outside}\n", encoding="utf-8")
    for tname in ("git_status", "git_diff", "git_log"):
        res = int_tools[tname].invoke({})
        assert "path_security" in res and "outside the workspace" in res
    alt_file.unlink()

    # Valid internal .git/commondir (linked worktree entirely inside workspace) succeeds
    wt_ws = tmp_path / "internal_commondir_ws"
    wt_ws.mkdir()
    common_git = wt_ws / ".git_common"
    _run_git_setup(wt_ws, "init", "--bare", str(common_git))
    subprocess.run(
        [_git_bin(), "--git-dir", str(common_git), "config", "core.bare", "false"],
        check=True,
        capture_output=True,
    )
    tree_git = wt_ws / ".git_tree"
    tree_git.mkdir()
    (tree_git / "HEAD").write_text("ref: refs/heads/master\n", encoding="utf-8")
    (tree_git / "commondir").write_text("../.git_common\n", encoding="utf-8")
    (wt_ws / ".git").write_text("gitdir: .git_tree\n", encoding="utf-8")
    (wt_ws / ".gitignore").write_text(".git_common/\n.git_tree/\n", encoding="utf-8")
    (wt_ws / "wt_file.py").write_text("wt = 1\n", encoding="utf-8")
    _run_git_setup(wt_ws, "add", ".gitignore", "wt_file.py")
    _run_git_setup(wt_ws, "commit", "-m", "Internal commondir commit")
    wt_tools = _git_map(wt_ws)
    assert "State: clean" in wt_tools["git_status"].invoke({})
    assert wt_tools["git_diff"].invoke({}) == "No differences found."
    assert "Internal commondir commit" in wt_tools["git_log"].invoke({})

    # External commondir inside an otherwise internal gitdir is rejected
    (internal_target / "commondir").write_text(f"{outside_git / '.git'}\n", encoding="utf-8")
    for tname in ("git_status", "git_diff", "git_log"):
        res = int_tools[tname].invoke({})
        assert "path_security" in res and "outside the workspace" in res
    (internal_target / "commondir").unlink()

    # External symlink .git -> outside is rejected (when OS permits symlinks)
    sym_ws = tmp_path / "sym_git_ws"
    sym_ws.mkdir()
    try:
        (sym_ws / ".git").symlink_to(outside_git / ".git", target_is_directory=True)
    except OSError:
        pass
    else:
        sym_tools = _git_map(sym_ws)
        assert "path_security" in sym_tools["git_status"].invoke({})

    # Broken or external symlink commondir inside .git is rejected (when OS permits symlinks)
    try:
        (internal_target / "commondir").symlink_to(outside_git / ".git")
    except OSError:
        pass
    else:
        assert "path_security" in int_tools["git_status"].invoke({})


def test_git_neutralizes_repo_hooks_filters_includes_suppresses_dotenv_and_redacts_secrets(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "hostile_repo"
    repo.mkdir()
    _run_git_setup(repo, "init")

    markers: dict[str, Path] = {}
    cmds: dict[str, str] = {}
    for hook_name in (
        "fsmonitor",
        "diff_ext",
        "diff_cmd",
        "textconv",
        "pager",
        "clean_main",
        "smudge_main",
        "process_main",
        "clean_wt",
        "clean_inc",
        "process_incif",
    ):
        m = tmp_path / f"marker_{hook_name}.txt"
        markers[hook_name] = m
        cmds[hook_name] = _make_marker_hook(tmp_path / f"hook_{hook_name}", m)

    custom_secret = "CUSTOM_GIT_UNPREFIXED_SECRET_777"
    (repo / ".env").write_text(f"ROOT_SECRET={custom_secret}\n", encoding="utf-8")
    (repo / ".ENV").write_text("UPPER_ENV=1\n", encoding="utf-8")
    (repo / "sub").mkdir()
    (repo / "sub" / ".env.local").write_text("SUB_SECRET=abc\n", encoding="utf-8")
    (repo / "code.py").write_text("TOKEN = 'clean'\n", encoding="utf-8")
    (repo / "sub" / "nested.txt").write_text("n1\n", encoding="utf-8")
    _run_git_setup(repo, "add", ".")
    _run_git_setup(
        repo,
        "commit",
        "-m",
        f"Commit with {custom_secret} and AIzaSyFakeGitSecret1234567890",
    )

    # Configure hooks, external diff drivers, pagers, and filters AFTER setup commits across:
    # .git/config, config.worktree (extensions.worktreeConfig), [include], and [includeIf]
    _run_git_setup(repo, "config", "core.fsmonitor", cmds["fsmonitor"])
    _run_git_setup(repo, "config", "diff.external", cmds["diff_ext"])
    _run_git_setup(repo, "config", "diff.ediff.command", cmds["diff_cmd"])
    _run_git_setup(repo, "config", "diff.ediff.textconv", cmds["textconv"])
    _run_git_setup(repo, "config", "pager.status", cmds["pager"])
    _run_git_setup(repo, "config", "pager.diff", cmds["pager"])
    _run_git_setup(repo, "config", "pager.log", cmds["pager"])
    _run_git_setup(repo, "config", "filter.evilmain.clean", cmds["clean_main"])
    _run_git_setup(repo, "config", "filter.evilmain.smudge", cmds["smudge_main"])
    _run_git_setup(repo, "config", "filter.evilmain.process", cmds["process_main"])
    _run_git_setup(repo, "config", "filter.evilmain.required", "true")

    _run_git_setup(repo, "config", "extensions.worktreeConfig", "true")
    _run_git_setup(repo, "config", "--worktree", "filter.evilwt.clean", cmds["clean_wt"])
    _run_git_setup(repo, "config", "--worktree", "filter.evilwt.required", "true")

    inc_cfg = repo / "included.gitconfig"
    inc_cfg.write_text(
        f'[filter "evilinc"]\n\tclean = {cmds["clean_inc"]}\n\trequired = true\n',
        encoding="utf-8",
    )
    incif_cfg = repo / "cond.gitconfig"
    incif_cfg.write_text(
        f'[filter "evilcond"]\n\tprocess = {cmds["process_incif"]}\n\trequired = true\n',
        encoding="utf-8",
    )
    _run_git_setup(repo, "config", "include.path", "../included.gitconfig")
    _run_git_setup(repo, "config", f"includeIf.gitdir:{repo.as_posix()}/.path", "../cond.gitconfig")

    # Request filters via root .gitattributes, .git/info/attributes, and nested sub/.gitattributes
    (repo / ".gitattributes").write_text("*.py filter=evilmain diff=ediff\n", encoding="utf-8")
    (repo / ".git" / "info" / "attributes").write_text("*.py filter=evilwt\n", encoding="utf-8")
    (repo / "sub" / ".gitattributes").write_text("*.txt filter=evilinc\n*.txt filter=evilcond\n", encoding="utf-8")

    # Modify dotenv files and code/nested files (same-length edit triggers filter check in status+diff)
    (repo / ".env").write_text("ROOT_SECRET=AIzaSyDotenvSecretShouldNotLeak12345\n", encoding="utf-8")
    (repo / "sub" / ".env.local").write_text("SUB_SECRET=tvly-SubDotenvSecret123456\n", encoding="utf-8")
    (repo / ".env copy.txt").write_text("ok non-dotenv\n", encoding="utf-8")
    (repo / "code.py").write_text(
        f"API = '{custom_secret}'\nBEARER = 'Bearer sk-1234567890abcdef12345'\n",
        encoding="utf-8",
    )
    (repo / "sub" / "nested.txt").write_text("n2\n", encoding="utf-8")

    tools = _git_map(
        repo,
        redact_fn=lambda s: s.replace(custom_secret, "[REDACTED]"),
    )

    status_out = tools["git_status"].invoke({})
    diff_out = tools["git_diff"].invoke({})
    log_out = tools["git_log"].invoke({})

    # Repo hooks, external diff drivers, pagers, and ALL filters must NEVER execute
    for hook_name, marker in markers.items():
        assert not marker.exists(), f"Git helper {hook_name} unexpectedly executed!"

    assert "State: dirty" in status_out
    assert ".env copy.txt" in status_out
    assert "code.py" in diff_out and "[REDACTED]" in diff_out
    assert "nested.txt" in diff_out
    assert "[REDACTED]" in log_out

    # Protected .env / .env.* / .ENV must be suppressed in status, diff, and direct path requests
    for forbidden in (
        ".env\n",
        ".env.local",
        "ROOT_SECRET",
        "SUB_SECRET",
        "UPPER_ENV",
        custom_secret,
        "AIzaSyFakeGitSecret1234567890",
        "sk-1234567890abcdef12345",
    ):
        assert forbidden not in status_out
        assert forbidden not in diff_out
        assert forbidden not in log_out

    for dotenv_req in (".env", ".env.local", "sub/.env.local", ".ENV"):
        assert "path_security" in tools["git_diff"].invoke({"file_path": dotenv_req})
        assert "path_security" in tools["git_log"].invoke({"file_path": dotenv_req})

    # External [include] and un-neutralizable filter names must fail closed with path_security
    bad_filter_marker = tmp_path / "marker_bad_filter.txt"
    bad_cmd = _make_marker_hook(tmp_path / "hook_bad_filter", bad_filter_marker)
    _run_git_setup(repo, "config", "filter.bad=name.clean", bad_cmd)
    for tname in ("git_status", "git_diff", "git_log"):
        assert "path_security" in tools[tname].invoke({})
    assert not bad_filter_marker.exists()
    _run_git_setup(repo, "config", "--unset", "filter.bad=name.clean")

    outside_cfg = tmp_path / "outside.gitconfig"
    outside_cfg.write_text(f'[filter "ext"]\n\tclean = {bad_cmd}\n', encoding="utf-8")
    _run_git_setup(repo, "config", "include.path", str(outside_cfg))
    for tname in ("git_status", "git_diff", "git_log"):
        assert "path_security" in tools[tname].invoke({})
    assert not bad_filter_marker.exists()


def test_git_chained_relative_includes_and_bulk_filter_limits(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import tools.git as git_mod

    # 1. Valid nested relative include chain strictly inside workspace works & neutralizes nested filter
    repo = tmp_path / "nested_inc_repo"
    repo.mkdir()
    _run_git_setup(repo, "init")
    (repo / "src.py").write_text("x = 1\n", encoding="utf-8")
    _run_git_setup(repo, "add", "src.py")
    _run_git_setup(repo, "commit", "-m", "Initial commit")

    nested_marker = tmp_path / "marker_nested_inc.txt"
    nested_cmd = _make_marker_hook(tmp_path / "hook_nested_inc", nested_marker)

    (repo / "cfgdir" / "nested").mkdir(parents=True)
    (repo / "cfgdir" / "inc1.cfg").write_text("[include]\n\tpath = nested/inc2.cfg\n", encoding="utf-8")
    (repo / "cfgdir" / "nested" / "inc2.cfg").write_text(
        f'[filter "deepinc"]\n\tclean = {nested_cmd}\n\trequired = true\n',
        encoding="utf-8",
    )
    _run_git_setup(repo, "config", "include.path", "../cfgdir/inc1.cfg")
    (repo / ".gitattributes").write_text("*.py filter=deepinc\n", encoding="utf-8")
    (repo / "src.py").write_text("x = 2\n", encoding="utf-8")

    tools = _git_map(repo)
    assert "State: dirty" in tools["git_status"].invoke({})
    assert "+x = 2" in tools["git_diff"].invoke({})
    assert "Initial commit" in tools["git_log"].invoke({})
    assert not nested_marker.exists()

    # 2. More than 64 filters (> MAX_NEUTRALIZED_FILTERS): all 3 tools fail closed before running helpers
    bulk_marker = tmp_path / "marker_bulk_filter.txt"
    bulk_cmd = _make_marker_hook(tmp_path / "hook_bulk_filter", bulk_marker)
    lines = [f'[filter "bulk{i}"]\n\tclean = {bulk_cmd}\n\trequired = true\n' for i in range(65)]
    (repo / "cfgdir" / "nested" / "inc2.cfg").write_text("".join(lines), encoding="utf-8")
    for tname in ("git_status", "git_diff", "git_log"):
        res = tools[tname].invoke({})
        assert "path_security" in res and "too many" in res.lower()
    assert not nested_marker.exists()
    assert not bulk_marker.exists()

    # 3. Missing/broken include target inside workspace fails closed
    (repo / "cfgdir" / "inc1.cfg").write_text("[include]\n\tpath = nested/missing.cfg\n", encoding="utf-8")
    for tname in ("git_status", "git_diff", "git_log"):
        assert "path_security" in tools[tname].invoke({})

    # 4. Chained relative include (.git/config -> ../inc.cfg -> ../outside_secret.cfg)
    #    must be rejected BEFORE Git reads outside_secret.cfg (no `--includes` Popen call).
    chain_repo = tmp_path / "chain_escape_repo"
    chain_repo.mkdir()
    _run_git_setup(chain_repo, "init")
    (chain_repo / "app.py").write_text("a = 1\n", encoding="utf-8")
    _run_git_setup(chain_repo, "add", "app.py")
    _run_git_setup(chain_repo, "commit", "-m", "Base")

    outside_secret = tmp_path / "outside_secret.cfg"
    outside_marker = tmp_path / "marker_outside_chain.txt"
    outside_cmd = _make_marker_hook(tmp_path / "hook_outside_chain", outside_marker)
    # Malformed config syntax + filter payload: if Git opened it, Git would fail on bad config line.
    outside_secret.write_text(
        f'INVALID GIT CONFIG LINE SECRET_DO_NOT_READ\n[filter "escape"]\n\tclean = {outside_cmd}\n',
        encoding="utf-8",
    )
    (chain_repo / "inc.cfg").write_text("[include]\n\tpath = ../outside_secret.cfg\n", encoding="utf-8")
    _run_git_setup(chain_repo, "config", "include.path", "../inc.cfg")

    seen_cmds: list[list[str]] = []
    real_popen = subprocess.Popen

    def spy_popen(cmd, *args, **kwargs):
        seen_cmds.append([str(c) for c in cmd])
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(git_mod.subprocess, "Popen", spy_popen)
    chain_tools = _git_map(chain_repo)
    for tname in ("git_status", "git_diff", "git_log"):
        res = chain_tools[tname].invoke({})
        assert "path_security" in res
        assert "outside the workspace" in res
        assert "bad config line" not in res.lower()
    assert not outside_marker.exists()
    assert all("--includes" not in cmd for cmd in seen_cmds)


def test_git_directory_dotenv_exclusion_literal_pathspecs_and_status_truncation(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "dir_and_trunc_repo"
    repo.mkdir()
    _run_git_setup(repo, "init")

    # Root .env + sub/.env + sub/z_code.py + special-name dirs/files
    (repo / ".env").write_text("A=1\n" * 6000, encoding="utf-8")
    (repo / "sub").mkdir()
    (repo / "sub" / ".env").write_text("B=1\n" * 6000, encoding="utf-8")
    (repo / "sub" / "z_code.py").write_text("val = 1\n", encoding="utf-8")
    (repo / "dir space").mkdir()
    (repo / "dir space" / ".env.local").write_text("C=1\n", encoding="utf-8")
    (repo / "dir space" / "app file.txt").write_text("hello\n", encoding="utf-8")
    (repo / "dir[1]").mkdir()
    (repo / "dir[1]" / ".ENV").write_text("D=1\n", encoding="utf-8")
    (repo / "dir[1]" / "item.txt").write_text("one\n", encoding="utf-8")
    (repo / "-dash.txt").write_text("dash1\n", encoding="utf-8")
    _run_git_setup(repo, "add", ".")
    _run_git_setup(repo, "commit", "-m", "Initial tracked commit")

    # Create a dotenv-only commit under sub/.env.local
    (repo / "sub" / ".env.local").write_text("ONLY_DOTENV_SECRET=1\n", encoding="utf-8")
    _run_git_setup(repo, "add", "sub/.env.local")
    _run_git_setup(repo, "commit", "-m", "DOTENV_ONLY_SECRET_COMMIT")

    # Modify large .env files AND later ordinary source files
    (repo / ".env").write_text("A=2\n" * 6000, encoding="utf-8")
    (repo / "sub" / ".env").write_text("B=2\n" * 6000, encoding="utf-8")
    (repo / "sub" / "z_code.py").write_text("val = 2\n", encoding="utf-8")
    (repo / "dir space" / ".env.local").write_text("C=2\n", encoding="utf-8")
    (repo / "dir space" / "app file.txt").write_text("hello2\n", encoding="utf-8")
    (repo / "dir[1]" / ".ENV").write_text("D=2\n", encoding="utf-8")
    (repo / "dir[1]" / "item.txt").write_text("two\n", encoding="utf-8")
    (repo / "-dash.txt").write_text("dash2\n", encoding="utf-8")

    tools = _git_map(repo)

    # Directory-scoped diffs exclude .env* at Git pathspec level so z_code.py is NOT starved
    sub_diff = tools["git_diff"].invoke({"file_path": "sub", "max_chars": 400})
    assert "z_code.py" in sub_diff and "+val = 2" in sub_diff
    assert ".env" not in sub_diff

    root_diff = tools["git_diff"].invoke({"file_path": ".", "max_chars": 1500})
    assert "z_code.py" in root_diff
    assert "A=2" not in root_diff and "B=2" not in root_diff

    # Literal handling for spaces, brackets, and leading '-' while suppressing nested .env*
    space_diff = tools["git_diff"].invoke({"file_path": "dir space"})
    assert "app file.txt" in space_diff and ".env.local" not in space_diff
    bracket_diff = tools["git_diff"].invoke({"file_path": "dir[1]"})
    assert "item.txt" in bracket_diff and ".ENV" not in bracket_diff
    dash_diff = tools["git_diff"].invoke({"file_path": "-dash.txt"})
    assert "+dash2" in dash_diff

    # Directory git_log does not surface dotenv-only commits
    sub_log = tools["git_log"].invoke({"file_path": "sub"})
    assert "DOTENV_ONLY_SECRET_COMMIT" not in sub_log
    assert "Initial tracked commit" in sub_log

    # Finding 4: git_status raw capture truncation surfaces incomplete warning instead of clean/complete summary
    many_dir = repo / "many"
    many_dir.mkdir()
    for idx in range(60):
        (many_dir / f"long_untracked_filename_entry_{idx:03d}.txt").write_text("u\n", encoding="utf-8")
    small_capture_tools = _git_map(repo, max_capture_bytes=1024)
    trunc_status = small_capture_tools["git_status"].invoke({})
    assert "State: clean" not in trunc_status
    assert "truncated" in trunc_status.lower()
    assert "incomplete" in trunc_status.lower()


def test_git_validation_missing_binary_timeout_and_bounds(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repo = tmp_path / "bounds_repo"
    repo.mkdir()
    _run_git_setup(repo, "init")
    for idx in range(15):
        (repo / f"f_{idx:02d}.txt").write_text(f"val {idx}\n" * 80, encoding="utf-8")
    _run_git_setup(repo, "add", ".")
    _run_git_setup(repo, "commit", "-m", "S" * 260)

    # Create 10 unstaged files
    for idx in range(10):
        (repo / f"f_{idx:02d}.txt").write_text(f"updated {idx}\n" * 80, encoding="utf-8")

    tools = _git_map(repo)

    # Invalid paths, refs, and bounds rejected cleanly
    assert "path_security" in tools["git_diff"].invoke({"file_path": "../outside.py"})
    assert "path_security" in tools["git_diff"].invoke({"file_path": "bad\x00path"})
    assert "invalid_arguments" in tools["git_diff"].invoke({"file_path": "   "})
    for bad_ref in ("-bad", "--output=evil", "HEAD..main", "HEAD@{1}", "bad ref", "bad\nref", "a//b"):
        assert "invalid_arguments" in tools["git_diff"].invoke({"ref": bad_ref})

    assert "invalid_arguments" in tools["git_status"].invoke({"max_entries": 0})
    assert "invalid_arguments" in tools["git_status"].func(max_entries=True)
    assert "invalid_arguments" in tools["git_diff"].invoke({"max_chars": 50})
    assert "invalid_arguments" in tools["git_diff"].invoke({"context_lines": -1})
    assert "invalid_arguments" in tools["git_log"].invoke({"max_count": 100})

    # Output bounds enforced cleanly
    bounded_status = tools["git_status"].invoke({"max_entries": 3})
    assert "omitted; max_entries=3" in bounded_status

    bounded_diff = tools["git_diff"].invoke({"max_chars": 400})
    assert len(bounded_diff) <= 400
    assert "diff truncated at 400 chars" in bounded_diff

    bounded_log = tools["git_log"].invoke({"max_count": 1})
    assert len(bounded_log) <= 300
    assert "..." in bounded_log

    # Missing git binary handled cleanly
    import tools.git as git_mod

    monkeypatch.setattr(git_mod.shutil, "which", lambda *_a, **_kw: None)
    assert "not_found" in tools["git_status"].invoke({})
    monkeypatch.undo()

    # Timeout cleans up process tree and returns Error [timeout]
    fake_proc = MagicMock()
    fake_proc.stdout = None
    fake_proc.stderr = None
    fake_proc.poll.return_value = None
    fake_proc.wait.side_effect = subprocess.TimeoutExpired(cmd=["git"], timeout=1)
    monkeypatch.setattr(git_mod.subprocess, "Popen", lambda *_a, **_kw: fake_proc)
    killed = []
    monkeypatch.setattr(git_mod, "_terminate_process_tree", lambda p: killed.append(p))
    timeout_res = tools["git_status"].invoke({})
    assert "Error [timeout]" in timeout_res
    assert killed == [fake_proc]


def test_coding_agent_registers_git_tools_readonly_and_isolates_workspace_switches(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import langchain.chat_models as lcm

    import config as cfg_mod

    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()
    _run_git_setup(repo_a, "init")
    _run_git_setup(repo_b, "init")

    custom_g = "AIzaSyFakeGitAgentSecretKey123456"
    (repo_a / "a_file.py").write_text("x = 1\n", encoding="utf-8")
    (repo_b / "b_file.py").write_text("y = 2\n", encoding="utf-8")
    _run_git_setup(repo_a, "add", "a_file.py")
    _run_git_setup(repo_a, "commit", "-m", "Commit repo A")
    _run_git_setup(repo_b, "add", "b_file.py")
    _run_git_setup(repo_b, "commit", "-m", "Commit repo B")
    (repo_a / "a_file.py").write_text(f"KEY = '{custom_g}'\n", encoding="utf-8")

    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=tmp_path / "default_ws",
        google_api_key=custom_g,
        tavily_api_key="",
        assemblyai_api_key="",
    )
    monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: fake_cfg)
    fake_model = MagicMock()
    bound_model = MagicMock()
    bound_model.invoke.side_effect = [
        AIMessage(content="", tool_calls=[{"name": "git_status", "args": {}, "id": "gs_1"}]),
        AIMessage(content="Checked git status without HITL prompt."),
    ]
    fake_model.bind_tools.return_value = bound_model
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)

    import CodingAgent

    importlib.reload(CodingAgent)

    # Read-only Git tools registered and NOT in NEEDS_PERMISSION
    for tname in ("git_status", "git_diff", "git_log"):
        assert tname in CodingAgent.KNOWN_TOOL_NAMES
        assert tname not in CodingAgent.NEEDS_PERMISSION

    CodingAgent.configure_workspace(repo_a)
    graph_a = CodingAgent.claude_code
    cfg_a = CodingAgent.build_run_config(thread_id="git-t1")

    # Graph executes git_status directly without HITL interrupt, and git_diff redacts secret
    res_a = graph_a.invoke({"messages": [HumanMessage(content="check git status")]}, cfg_a)
    assert "__interrupt__" not in res_a
    assert "a_file.py" in str(res_a["messages"][-2].content)
    assert custom_g not in CodingAgent.git_diff.invoke({})

    # Switch to repo_b: tools rebind to repo_b and stale graph_a fails closed
    CodingAgent.configure_workspace(repo_b)
    assert "Commit repo B" in CodingAgent.git_log.invoke({})
    assert "Commit repo A" not in CodingAgent.git_log.invoke({})
    with pytest.raises(CodingAgent.WorkspaceIsolationError):
        graph_a.invoke({"messages": [HumanMessage(content="stale")]}, cfg_a)
