from __future__ import annotations

import importlib
import os
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from agent.prompts import build_system_prompt
from tools.analysis import (
    MAX_OUTLINE_CHARS,
    MAX_OVERVIEW_ENTRIES,
    create_analysis_tools,
)


def _analysis_map(workdir: Path, **kwargs):
    tools = create_analysis_tools(workdir, **kwargs)
    return {t.name: t for t in tools}


def test_project_overview_detects_languages_manifests_entry_points_and_excludes_ignored(
    tmp_path: Path,
) -> None:
    workdir = tmp_path / "sample_app"
    (workdir / "src").mkdir(parents=True)
    (workdir / ".git" / "objects").mkdir(parents=True)
    (workdir / ".venv" / "Lib").mkdir(parents=True)
    (workdir / "__pycache__").mkdir(parents=True)

    (workdir / ".env").write_text("GOOGLE_API_KEY=SHOULD_NEVER_APPEAR\n", encoding="utf-8")
    (workdir / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (workdir / ".venv" / "site.py").write_text("x = 1\n", encoding="utf-8")
    (workdir / "__pycache__" / "app.cpython-315.pyc").write_bytes(b"\x00\x01")

    (workdir / "requirements.txt").write_text("langchain>=1.5.0\npytest>=9.0\n", encoding="utf-8")
    (workdir / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["fastapi>=0.115"]\n',
        encoding="utf-8",
    )
    (workdir / "app.py").write_text(
        'def main():\n    print("run")\n\nif __name__ == "__main__":\n    main()\n',
        encoding="utf-8",
    )
    (workdir / "src" / "helpers.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    (workdir / "README.md").write_text("# Demo\n", encoding="utf-8")

    tools = _analysis_map(workdir)
    overview = tools["project_overview"].invoke({"path": "/"})

    assert "Python (2)" in overview
    assert "requirements.txt" in overview
    assert "pyproject.toml" in overview
    assert "LangChain" in overview
    assert "FastAPI" in overview
    assert "pytest" in overview
    assert "app.py" in overview
    assert "src/" in overview
    assert "SHOULD_NEVER_APPEAR" not in overview
    assert ".env" not in overview
    assert ".venv" not in overview
    assert "__pycache__" not in overview
    assert ".git" not in overview


def test_project_overview_bounds_output_and_validates_args(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    (workdir / "a" / "b" / "c").mkdir(parents=True)
    for i in range(12):
        (workdir / f"f{i:02d}.py").write_text(f"v = {i}\n", encoding="utf-8")
    (workdir / "a" / "b" / "c" / "deep.py").write_text("deep = True\n", encoding="utf-8")

    tools = _analysis_map(workdir)
    bounded = tools["project_overview"].invoke({"max_depth": 1, "max_entries": 5})

    assert "truncated at 5 entries" in bounded
    assert "deep.py" not in bounded
    assert tools["project_overview"].invoke({"max_depth": 0}).startswith("Error:")
    assert tools["project_overview"].invoke({"max_entries": 0}).startswith("Error:")


def test_python_outline_extracts_structure_without_executing_code(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    side_effect = workdir / "executed.txt"
    sample = workdir / "mod.py"
    sample.write_text(
        "import os\n"
        "from pathlib import Path\n\n"
        "open('executed.txt', 'w').write('RAN')\n"
        "raise RuntimeError('must not execute')\n\n"
        "class Service(Base):\n"
        "    def __init__(self, name: str) -> None:\n"
        "        self.name = name\n\n"
        "    async def fetch(self, item_id: int) -> str:\n"
        "        def _inner() -> str:\n"
        "            return 'ok'\n"
        "        return _inner()\n\n"
        "def helper(x: int) -> int:\n"
        "    return x + 1\n",
        encoding="utf-8",
    )

    tools = _analysis_map(workdir)
    outline = tools["python_outline"].invoke({"file_path": "mod.py"})

    assert not side_effect.exists()
    assert "import os (L1)" in outline
    assert "from pathlib import Path (L2)" in outline
    assert "class Service(Base) (L7-L14)" in outline
    assert "  def __init__(self, name: str) -> None (L8-L9)" in outline
    assert "  async def fetch(self, item_id: int) -> str (L11-L14)" in outline
    assert "    def _inner() -> str (L12-L13)" in outline
    assert "def helper(x: int) -> int (L16-L17)" in outline


def test_python_outline_handles_syntax_errors_and_oversized_files(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    (workdir / "broken.py").write_text("def bad(:\n    pass\n", encoding="utf-8")
    (workdir / "big.py").write_text("x = 1\n" * 100, encoding="utf-8")

    tools = _analysis_map(workdir, max_file_bytes=64)
    syntax_res = tools["python_outline"].invoke({"file_path": "broken.py"})
    oversized_res = tools["python_outline"].invoke({"file_path": "big.py"})

    assert "SyntaxError in broken.py at line 1" in syntax_res
    assert oversized_res.startswith("Error:") and "large" in oversized_res.lower()


def test_analysis_tools_reject_traversal_and_external_symlinks(
    tmp_path: Path, monkeypatch
) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    outside = (tmp_path / "outside.py").resolve()
    outside.write_text("def secret_fn(): pass\n", encoding="utf-8")
    link = workdir / "ext.py"

    try:
        os.symlink(outside, link)
    except OSError:
        link.write_text("def placeholder(): pass\n", encoding="utf-8")
        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve
        orig_readlink = os.readlink

        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self.name == "ext.py" else orig_is_symlink(self),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: outside if self.name == "ext.py" else orig_resolve(self, strict=strict),
        )
        monkeypatch.setattr(
            os,
            "readlink",
            lambda p, *a, **kw: str(outside) if Path(p).name == "ext.py" else orig_readlink(p, *a, **kw),
        )

    tools = _analysis_map(workdir)
    assert tools["project_overview"].invoke({"path": ".."}).startswith("Error:")
    assert tools["project_overview"].invoke({"path": str(tmp_path)}).startswith("Error:")
    assert tools["python_outline"].invoke({"file_path": "../outside.py"}).startswith("Error:")
    assert tools["python_outline"].invoke({"file_path": str(outside)}).startswith("Error:")
    assert tools["python_outline"].invoke({"file_path": "ext.py"}).startswith("Error:")
    assert "ext.py" not in tools["project_overview"].invoke({"path": "/"})


def test_prompt_builder_and_coding_agent_integration_preserve_hitl(
    tmp_path: Path, monkeypatch
) -> None:
    import langchain.chat_models as lcm

    import config as cfg_mod

    workdir = tmp_path / "my_project"
    workdir.mkdir()
    (workdir / "CLAUDE.md").write_text("# Rules\n- Keep functions concise.\n", encoding="utf-8")
    (workdir / "MEMORY.md").write_text("- Prefer pytest.\n", encoding="utf-8")

    prompt_en = build_system_prompt(workdir, current_language="en")
    prompt_te = build_system_prompt(workdir, current_language="te")
    assert "ENGINEERING WORKFLOW:" in str(prompt_en.content)
    assert "Keep functions concise." in str(prompt_en.content)
    assert "Prefer pytest." in str(prompt_en.content)
    assert "respond to the user in English" in str(prompt_en.content)
    assert "Telugu (తెలుగు)" in str(prompt_te.content)

    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=workdir,
        google_api_key="test-google-key",
        tavily_api_key="",
        assemblyai_api_key="",
    )
    monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: fake_cfg)

    fake_model = MagicMock()
    bound_model = MagicMock()
    bound_model.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "project_overview", "args": {"path": "/"}, "id": "ov_1"},
                {"name": "python_outline", "args": {"file_path": "add.py"}, "id": "out_1"},
            ],
        ),
        AIMessage(content="Analyzed project safely."),
    ]
    fake_model.bind_tools.return_value = bound_model
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)

    orig_cwd = Path.cwd()
    try:
        import skyre

        importlib.reload(skyre)
        tool_names = [t.name for t in skyre.TOOLS]
        assert "project_overview" in tool_names
        assert "python_outline" in tool_names
        assert "project_overview" not in skyre.NEEDS_PERMISSION
        assert "python_outline" not in skyre.NEEDS_PERMISSION

        cfg: RunnableConfig = {"configurable": {"thread_id": "analysis-int"}}
        res = skyre.claude_code.invoke(
            {"messages": [HumanMessage(content="Analyze this workspace")]},
            cfg,
        )
        assert "__interrupt__" not in res
        assert "Analyzed project safely." in str(res["messages"][-1].content)
    finally:
        os.chdir(orig_cwd)


def test_project_overview_excludes_case_insensitive_dotenv_without_reading(
    tmp_path: Path, monkeypatch
) -> None:
    import tools.analysis as analysis_mod

    workdir = tmp_path / "ws"
    workdir.mkdir()
    (workdir / "app.py").write_text("x = 1\n", encoding="utf-8")
    (workdir / "README.md").write_text("# Demo\n", encoding="utf-8")

    env_variants = {
        ".env": "SECRET_LOWER=val1\n",
        ".env.local": "SECRET_LOCAL=val2\n",
        ".ENV": "SECRET_UPPER=val3\n",
        ".ENV.local": "SECRET_UPPER_LOCAL=val4\n",
    }
    for name, body in env_variants.items():
        (workdir / name).write_text(body, encoding="utf-8")

    read_paths: list[str] = []
    orig_read = analysis_mod._read_text_safely

    def tracked_read(resolved: Path, rel_input: str, resolved_workdir: Path, max_bytes: int) -> str:
        read_paths.append(resolved.name)
        return orig_read(resolved, rel_input, resolved_workdir, max_bytes)

    monkeypatch.setattr(analysis_mod, "_read_text_safely", tracked_read)

    tools = _analysis_map(workdir)
    overview = tools["project_overview"].invoke({"path": "/"})

    assert "Scanned Counts (up to depth 3): 2 file(s), 0 directory(ies)" in overview
    for name, body in env_variants.items():
        assert name not in overview
        assert body.split("=")[1].strip() not in overview
        assert name not in read_paths


def test_python_outline_stress_bounds_output_and_preserves_names_and_lines(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    long_params = ", ".join(f"param_{i:02d}: dict[str, list[int]]" for i in range(45))
    long_dec = "@very_long_decorator_factory(" + ", ".join(f"opt_{i}={i}" for i in range(25)) + ")"
    blocks: list[str] = []
    for idx in range(180):
        blocks.append(
            f"{long_dec}\n"
            f"def process_record_{idx:03d}({long_params}) -> tuple[int, str]:\n"
            f"    return ({idx}, 'ok')\n"
        )
    (workdir / "stress.py").write_text("\n".join(blocks), encoding="utf-8")

    tools = _analysis_map(workdir)
    outline = tools["python_outline"].invoke({"file_path": "stress.py", "max_items": 500})

    assert len(outline) <= MAX_OUTLINE_CHARS
    assert f"truncated at {MAX_OUTLINE_CHARS} chars" in outline
    assert "def process_record_000(" in outline
    assert "(L2-L3)" in outline


def test_project_overview_enforces_visit_budget_and_reports_partial_counts(tmp_path: Path) -> None:
    workdir = tmp_path / "large_ws"
    (workdir / ".venv" / "ignored_sub").mkdir(parents=True)
    for i in range(30):
        (workdir / ".venv" / "ignored_sub" / f"ignored_{i}.py").write_text("", encoding="utf-8")

    # 60 directories * 90 files = 5,460 safe entries (> MAX_OVERVIEW_ENTRIES = 5000)
    for d in range(60):
        subdir = workdir / f"pkg_{d:02d}"
        subdir.mkdir()
        for f in range(90):
            (subdir / f"mod_{f:02d}.py").write_text("", encoding="utf-8")

    tools = _analysis_map(workdir)
    overview = tools["project_overview"].invoke({"max_depth": 3, "max_entries": 40})

    assert f"Scanned Counts (partial; stopped at visit limit of {MAX_OVERVIEW_ENTRIES} entries" in overview
    assert f"partial scan: stopped after visiting {MAX_OVERVIEW_ENTRIES} entries" in overview
    assert ".venv" not in overview


def test_project_overview_enforces_character_budget_cleanly(tmp_path: Path) -> None:
    from tools.analysis import create_analysis_tools

    ws = tmp_path / "overview_char_ws"
    ws.mkdir()
    for i in range(60):
        (ws / f"very_long_module_filename_for_overview_budget_test_{i:02d}.py").write_text(
            "x = 1\n", encoding="utf-8"
        )

    tools = {t.name: t for t in create_analysis_tools(ws, max_overview_chars=500)}
    out = tools["project_overview"].invoke({"max_depth": 2, "max_entries": 100})

    assert len(out) <= 500
    assert "... (overview truncated at 500 chars)" in out


def test_python_outline_prioritizes_top_level_definitions_over_large_early_class(tmp_path: Path) -> None:
    ws = tmp_path / "outline_prio_ws"
    ws.mkdir()
    methods = "\n".join(f"    def method_{i}(self) -> int:\n        return {i}" for i in range(40))
    (ws / "big.py").write_text(
        f"class HugeEarlyClass:\n{methods}\n\nclass LaterImportantClass:\n    def run(self) -> None:\n        pass\n\ndef later_top_level_fn() -> int:\n    return 1\n",
        encoding="utf-8",
    )

    tools = _analysis_map(ws)
    out = tools["python_outline"].invoke({"file_path": "big.py", "max_items": 10})

    assert "class HugeEarlyClass" in out
    assert "class LaterImportantClass" in out
    assert "def later_top_level_fn()" in out
    assert "def method_0(self)" in out
    assert "... (outline truncated at 10 items)" in out


def test_python_outline_prioritizes_top_level_defs_over_many_imports(tmp_path: Path) -> None:
    ws = tmp_path / "outline_imports_ws"
    ws.mkdir()
    imports_block = "\n".join(f"import mod_{i}" for i in range(210))
    (ws / "heavy_imports.py").write_text(
        f"{imports_block}\n\nclass CoreService:\n    def handle(self) -> None:\n        pass\n\ndef run_app() -> int:\n    return 0\n\nasync def fetch_data() -> int:\n    return 1\n",
        encoding="utf-8",
    )

    tools = _analysis_map(ws)
    out = tools["python_outline"].invoke({"file_path": "heavy_imports.py"})

    assert "class CoreService" in out
    assert "def run_app()" in out
    assert "async def fetch_data()" in out
    assert "import mod_0" in out
    assert "import mod_209" not in out
    assert out.index("import mod_0") < out.index("class CoreService") < out.index("def run_app()") < out.index("async def fetch_data()")
    assert "... (outline truncated at 200 items)" in out


def test_python_outline_nested_non_outlineable_statements_do_not_trigger_false_truncation(tmp_path: Path) -> None:
    ws = tmp_path / "outline_nested_exact_ws"
    ws.mkdir()
    (ws / "exact.py").write_text(
        "class Box:\n"
        "    def m1(self) -> int:\n"
        "        return 1\n"
        "    x = 10\n"
        "    y = 20\n",
        encoding="utf-8",
    )
    (ws / "over.py").write_text(
        "class Box:\n"
        "    def m1(self) -> int:\n"
        "        return 1\n"
        "    x = 10\n"
        "    def m2(self) -> int:\n"
        "        return 2\n",
        encoding="utf-8",
    )

    tools = _analysis_map(ws)
    # max_items=2 fits `class Box` + `def m1`; trailing `x = 10`, `y = 20` are non-outlineable
    exact_out = tools["python_outline"].invoke({"file_path": "exact.py", "max_items": 2})
    assert "class Box" in exact_out
    assert "def m1(self)" in exact_out
    assert "truncated" not in exact_out

    # max_items=2 with a second outlineable `def m2` after `x = 10` MUST report truncation
    over_out = tools["python_outline"].invoke({"file_path": "over.py", "max_items": 2})
    assert "class Box" in over_out
    assert "def m1(self)" in over_out
    assert "def m2(self)" not in over_out
    assert "... (outline truncated at 2 items)" in over_out


def test_project_overview_classifies_source_test_config_doc_and_case_insensitive_ignores(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "structured_repo"
    (ws / "src" / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "docs").mkdir()
    (ws / ".VENV" / "Scripts").mkdir(parents=True)
    (ws / "__PYCACHE__").mkdir()
    (ws / ".GIT").mkdir()

    (ws / "src" / "pkg" / "core.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    (ws / "tests" / "test_core.py").write_text("def test_run():\n    assert True\n", encoding="utf-8")
    (ws / "tests" / "conftest.py").write_text("import pytest\n", encoding="utf-8")
    (ws / "ruff.toml").write_text("line-length = 100\n", encoding="utf-8")
    (ws / "requirements.lock").write_text("pytest==9.2.0\n", encoding="utf-8")
    (ws / "README.md").write_text("# Docs\n", encoding="utf-8")
    (ws / "docs" / "guide.md").write_text("Guide\n", encoding="utf-8")
    (ws / ".VENV" / "Scripts" / "python.exe").write_bytes(b"")
    (ws / "__PYCACHE__" / "core.cpython-313.pyc").write_bytes(b"")
    (ws / ".GIT" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    tools = _analysis_map(ws)
    out = tools["project_overview"].invoke({"path": "/"})

    assert "File Categories (scanned):" in out
    assert "Source (1: src/pkg/core.py)" in out
    assert "Tests (2:" in out
    assert "Config/Manifests (2: requirements.lock, ruff.toml)" in out
    assert "Docs (2: README.md, docs/guide.md)" in out
    assert "ruff.toml" in out and "requirements.lock" in out
    assert ".VENV" not in out
    assert "__PYCACHE__" not in out
    assert ".GIT" not in out


def test_project_overview_and_repo_map_empty_and_non_python_repositories(
    tmp_path: Path,
) -> None:
    from tools.repo_index import create_repo_intelligence_tools

    empty_ws = tmp_path / "empty_ws"
    empty_ws.mkdir()
    empty_tools = _analysis_map(empty_ws)
    empty_out = empty_tools["project_overview"].invoke({"path": "/"})
    assert "0 file(s), 0 directory(ies)" in empty_out
    assert "(empty)" in empty_out

    ts_ws = tmp_path / "ts_ws"
    (ts_ws / "src").mkdir(parents=True)
    (ts_ws / "src" / "index.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (ts_ws / "tsconfig.json").write_text("{}\n", encoding="utf-8")
    (ts_ws / "README.md").write_text("# TS\n", encoding="utf-8")

    ts_overview = _analysis_map(ts_ws)["project_overview"].invoke({"path": "/"})
    assert "Source (1: src/index.ts)" in ts_overview
    assert "Config/Manifests (1: tsconfig.json)" in ts_overview
    assert "Docs (1: README.md)" in ts_overview

    ri_tools = {t.name: t for t in create_repo_intelligence_tools(ts_ws)}
    rm_out = ri_tools["repo_map"].invoke({"path": "/"})
    assert "no Python modules found; use project_overview or glob_search" in rm_out
