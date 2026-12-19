from __future__ import annotations

import os
from pathlib import Path

from tools.repo_index import (
    DEFAULT_MAX_OUTPUT_CHARS,
    MAX_BINDINGS_PER_FILE,
    MAX_GRAPH_EDGES_INDEX_LIMIT,
    MAX_INDEX_FILES_LIMIT,
    MAX_INDEX_REFERENCES,
    MAX_INDEX_SYMBOLS,
    MAX_MRO_HOPS,
    MAX_PARSED_CACHE_ENTRIES,
    MAX_REEXPORT_HOPS,
    MAX_REFS_PER_FILE,
    MAX_SYMBOL_META_CHARS,
    MAX_SYMBOLS_PER_FILE,
    create_repo_intelligence_tools,
)


def _index_map(workdir: Path, **kwargs) -> dict:
    tools = create_repo_intelligence_tools(workdir, **kwargs)
    return {t.name: t for t in tools}


def test_flat_src_namespace_packages_and_non_package_dirs(tmp_path: Path) -> None:
    # 1. Flat repository with regular package, PEP 420 namespace package, stub, and non-package dir
    flat_ws = tmp_path / "flat_ws"
    (flat_ws / "pkg" / "sub").mkdir(parents=True)
    (flat_ws / "ns" / "inner").mkdir(parents=True)
    (flat_ws / "my-scripts").mkdir()

    (flat_ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (flat_ws / "pkg" / "sub" / "__init__.py").write_text("", encoding="utf-8")
    (flat_ws / "pkg" / "sub" / "worker.py").write_text("import pkg\n", encoding="utf-8")
    (flat_ws / "ns" / "inner" / "leaf.py").write_text("import os\n", encoding="utf-8")
    (flat_ws / "stubs.pyi").write_text("def f(x: int) -> int: ...\n", encoding="utf-8")
    (flat_ws / "my-scripts" / "app.py").write_text("print('script')\n", encoding="utf-8")
    (flat_ws / "app.py").write_text("import ns.inner.leaf\nimport ns\n", encoding="utf-8")

    tools = _index_map(flat_ws)
    rmap = tools["repo_map"].invoke({"include_symbols": True})
    assert "scan: complete" in rmap
    assert "Regular Packages: 2" in rmap
    assert "Namespace Packages: 2" in rmap
    assert "pkg/sub/worker.py -> pkg.sub.worker" in rmap
    assert "ns/inner/leaf.py -> ns.inner.leaf (namespace" in rmap
    assert "my-scripts/app.py -> app (non_package" in rmap
    assert "stubs.pyi -> stubs" in rmap
    assert "Indexed Symbols:" in rmap
    assert "sym: f(x: int) [function]" in rmap
    assert "Phase 8B.2" not in rmap

    # Deterministic repeated invocations match byte-for-byte
    assert tools["repo_map"].invoke({}) == tools["repo_map"].invoke({})

    # Namespace package import resolves cleanly; non-package my-scripts/app.py does NOT create duplicate ambiguity for `app`
    graph_app = tools["import_graph"].invoke({"target": "app.py", "include_external": True})
    assert "app.py -> ns/inner/leaf.py" in graph_app
    assert "duplicate_module_name" not in graph_app
    graph_leaf = tools["import_graph"].invoke({"target": "ns/inner/leaf.py", "include_external": True})
    assert "os [stdlib]" in graph_leaf

    # 2. src/ layout alongside tests/
    src_ws = tmp_path / "src_ws"
    (src_ws / "src" / "core").mkdir(parents=True)
    (src_ws / "tests").mkdir()
    (src_ws / "src" / "core" / "__init__.py").write_text("", encoding="utf-8")
    (src_ws / "src" / "core" / "service.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    (src_ws / "tests" / "test_service.py").write_text("from core import service\n", encoding="utf-8")

    src_tools = _index_map(src_ws)
    src_map = src_tools["repo_map"].invoke({})
    assert "Source Roots: src, ." in src_map
    assert "src/core/service.py -> core.service" in src_map
    assert "tests/test_service.py -> tests.test_service" in src_map

    rev_graph = src_tools["import_graph"].invoke(
        {"target": "core.service", "direction": "imported_by"}
    )
    assert "tests/test_service.py -> src/core/service.py" in rev_graph


def test_imports_classification_relative_ambiguity_and_externals(tmp_path: Path) -> None:
    ws = tmp_path / "imports_ws"
    (ws / "pkg" / "deep").mkdir(parents=True)
    (ws / "alt" / "pkg").mkdir(parents=True)  # unrelated tree, not duplicate

    (ws / "requirements.txt").write_text("fastapi>=0.115\npython-dotenv>=1.0\n", encoding="utf-8")
    (ws / "pyproject.toml").write_text('[project]\nname="x"\ndependencies=["pydantic>=2"]\n', encoding="utf-8")

    (ws / "pkg" / "__init__.py").write_text("class Item:\n    pass\n", encoding="utf-8")
    (ws / "pkg" / "Item.py").write_text("VAL = 1\n", encoding="utf-8")
    (ws / "pkg" / "helper.py").write_text("def h():\n    return 1\n", encoding="utf-8")
    (ws / "pkg" / "deep" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "deep" / "consumer.py").write_text(
        "import json\n"
        "import fastapi\n"
        "import dotenv\n"
        "import requests\n"
        "import pkg.missing_sub\n"
        "from . import sib_missing\n"
        "from .missing_sub import x\n"
        "from ..helper import h\n"
        "from ... import too_far\n"
        "from pkg import Item\n"
        "from pkg import OnlySymbolInInit\n",
        encoding="utf-8",
    )
    # Duplicate module name across src/ and root
    (ws / "src" / "dup").mkdir(parents=True)
    (ws / "dup").mkdir()
    (ws / "src" / "dup" / "mod.py").write_text("", encoding="utf-8")
    (ws / "dup" / "mod.py").write_text("", encoding="utf-8")
    (ws / "caller.py").write_text("import dup.mod\n", encoding="utf-8")

    tools = _index_map(ws)
    res = tools["import_graph"].invoke(
        {"target": "pkg/deep/consumer.py", "include_external": True, "depth": 2}
    )

    # Multi-level relative import resolves cleanly
    assert "pkg/deep/consumer.py -> pkg/helper.py" in res
    # `from pkg import Item` (both pkg/__init__.py and pkg/Item.py exist) -> explicit ambiguity
    assert "ambiguous: submodule_or_package_init_symbol" in res
    assert "pkg/Item.py" in res and "pkg/__init__.py" in res
    # `from pkg import OnlySymbolInInit` -> explicitly marked package_init_symbol_unverified (does not claim symbol existence)
    assert "package_init_symbol_unverified" in res
    # Relative escape & unresolved imports
    assert "...too_far [unresolved_relative_escape" in res
    assert "pkg.missing_sub [unresolved" in res
    assert ".missing_sub.x [unresolved" in res
    # Stdlib vs declared vs undeclared external dependencies
    assert "json [stdlib]" in res
    assert "fastapi [external; declared]" in res
    assert "dotenv [external; declared]" in res
    assert "requests [external; undeclared]" in res

    # Duplicate module name across src/dup/mod.py and dup/mod.py flagged ambiguous
    dup_res = tools["import_graph"].invoke({"target": "caller.py"})
    assert "duplicate_module_name" in dup_res


def test_import_cycles_and_depth_edge_bounds(tmp_path: Path) -> None:
    ws = tmp_path / "cycles_ws"
    ws.mkdir()
    # Direct 2-node cycle + indirect 3-node cycle + deep linear chain
    (ws / "a.py").write_text("import b\n", encoding="utf-8")
    (ws / "b.py").write_text("import a\n", encoding="utf-8")
    (ws / "c1.py").write_text("import c2\n", encoding="utf-8")
    (ws / "c2.py").write_text("import c3\n", encoding="utf-8")
    (ws / "c3.py").write_text("import c1\n", encoding="utf-8")

    for idx in range(6):
        nxt = f"\nimport chain_{idx + 1}\n" if idx < 5 else "\n"
        (ws / f"chain_{idx}.py").write_text(nxt, encoding="utf-8")

    tools = _index_map(ws)
    summary = tools["import_graph"].invoke({})
    assert "Cycles: 2" in summary
    assert "a.py, b.py" in summary
    assert "c1.py, c2.py, c3.py" in summary

    target_a = tools["import_graph"].invoke({"target": "a.py"})
    assert "Cycles Involving Target (1):" in target_a
    assert "a.py <-> b.py" in target_a

    # Depth limit stops multi-hop traversal at requested hop depth
    d1 = tools["import_graph"].invoke({"target": "chain_0.py", "direction": "imports", "depth": 1})
    assert "chain_0.py -> chain_1.py" in d1
    assert "chain_2.py" not in d1

    d3 = tools["import_graph"].invoke({"target": "chain_0.py", "direction": "imports", "depth": 3})
    assert "[hop 3] chain_2.py -> chain_3.py" in d3
    assert "chain_4.py" not in d3

    # Edge limit truncates honestly
    capped = tools["import_graph"].invoke({"max_edges": 2})
    assert "2 of " in capped and "omitted; max_edges=2" in capped


def test_fault_tolerance_bounds_and_no_code_execution(tmp_path: Path) -> None:
    ws = tmp_path / "faulty_ws"
    ws.mkdir()
    side_effect = ws / "ran.txt"

    (ws / "ok.py").write_text(
        "open('ran.txt', 'w').write('RAN')\n"
        "raise RuntimeError('must never execute')\n"
        "import good_dep\n",
        encoding="utf-8",
    )
    (ws / "good_dep.py").write_text("X = 1\n", encoding="utf-8")
    (ws / "broken_syntax.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    (ws / "bad_utf8.py").write_bytes(b"\xff\xfe\xfd\x80")
    (ws / "binary.py").write_bytes(b"a = 1\x00\x01\x02")
    (ws / "oversized.py").write_text("x = 1\n" * 40, encoding="utf-8")
    # Deep AST expression exceeding default Python recursion limit during ast.parse or walk
    (ws / "deep_ast.py").write_text("v = " + "(" * 1500 + "1" + ")" * 1500 + "\n", encoding="utf-8")

    tools = _index_map(ws, max_file_bytes=120, max_output_chars=900)
    rmap = tools["repo_map"].invoke({})
    assert not side_effect.exists()
    assert len(rmap) <= 900
    assert "ok.py" in rmap
    assert "good_dep.py" in rmap
    assert "PARSE ERROR" in rmap or "Skipped/Unreadable" in rmap
    assert "SyntaxError" in rmap or "RecursionError" in rmap or "Skipped/Unreadable" in rmap

    # File-count cap and deadline truncation reported honestly
    many_ws = tmp_path / "many_ws"
    many_ws.mkdir()
    for i in range(15):
        (many_ws / f"m_{i:02d}.py").write_text("import os\n", encoding="utf-8")

    capped_tools = _index_map(many_ws, max_index_files=5)
    capped_map = capped_tools["repo_map"].invoke({})
    assert "partial (file_limit=5)" in capped_map
    assert "Indexed Modules: 5" in capped_map

    timeout_tools = _index_map(many_ws, scan_deadline_seconds=0.0)
    timeout_map = timeout_tools["repo_map"].invoke({})
    assert "partial (deadline=" in timeout_map


def test_security_dotenv_symlinks_validation_redaction_and_cache(
    tmp_path: Path,
    monkeypatch,
) -> None:
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()

    secret = "AIzaSyFakeRepoIndexSecretKey123456"
    (ws_a / ".env").write_text(f"API_KEY={secret}\n", encoding="utf-8")
    (ws_a / ".env.local").write_text("SECRET=1\n", encoding="utf-8")
    (ws_a / ".ENV").write_text("SECRET=2\n", encoding="utf-8")
    (ws_a / "mod_a.py").write_text("import mod_b\n", encoding="utf-8")
    (ws_a / "mod_b.py").write_text("X = 1\n", encoding="utf-8")

    outside = tmp_path / "outside.py"
    outside.write_text("SECRET_OUTSIDE = 1\n", encoding="utf-8")
    try:
        (ws_a / "ext_link.py").symlink_to(outside)
    except OSError:
        # Symlink creation not permitted on unprivileged Windows; still test PathSecurityError via mock
        link = ws_a / "ext_link.py"
        link.write_text("placeholder = 1\n", encoding="utf-8")
        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self.name == "ext_link.py" else orig_is_symlink(self),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: outside if self.name == "ext_link.py" else orig_resolve(self, strict=strict),
        )

    tools_a = _index_map(ws_a, redact_fn=lambda s: s.replace(secret, "[REDACTED]"))
    rmap_a = tools_a["repo_map"].invoke({})
    assert ".env" not in rmap_a.lower()
    assert "ext_link.py" not in rmap_a
    assert secret not in rmap_a
    assert "mod_a.py" in rmap_a and "mod_b.py" in rmap_a

    # Argument validation and traversal rejections
    assert "path_security" in tools_a["repo_map"].invoke({"path": "../ws_b"})
    assert "path_security" in tools_a["import_graph"].invoke({"target": "../outside.py"})
    assert "invalid_arguments" in tools_a["repo_map"].invoke({"max_modules": 0})
    assert "invalid_arguments" in tools_a["repo_map"].func(max_modules=True)
    assert "invalid_arguments" in tools_a["import_graph"].func(direction="invalid")
    assert "invalid_arguments" in tools_a["import_graph"].invoke({"depth": 0})
    assert "not_found" in tools_a["import_graph"].invoke({"target": "missing.py"})

    # Cache invalidation: edit mod_a.py and add mod_c.py, plus delete mod_b.py
    assert "mod_a.py -> mod_b.py" in tools_a["import_graph"].invoke({"target": "mod_a.py"})
    (ws_a / "mod_c.py").write_text("Z = 3\n", encoding="utf-8")
    (ws_a / "mod_a.py").write_text("import mod_c\nimport json\n", encoding="utf-8")
    (ws_a / "mod_b.py").unlink()

    updated_graph = tools_a["import_graph"].invoke({"target": "mod_a.py", "include_external": True})
    assert "mod_a.py -> mod_c.py" in updated_graph
    assert "mod_b.py" not in updated_graph
    assert "json [stdlib]" in updated_graph

    # Workspace isolation across separate create_repo_intelligence_tools instances
    (ws_b / "only_b.py").write_text("B = 1\n", encoding="utf-8")
    tools_b = _index_map(ws_b)
    rmap_b = tools_b["repo_map"].invoke({})
    assert "only_b.py" in rmap_b
    assert "mod_a.py" not in rmap_b
    assert len(rmap_b) <= DEFAULT_MAX_OUTPUT_CHARS


def test_remediation_edge_truncation_cycle_accuracy_and_cap(tmp_path: Path) -> None:
    ws = tmp_path / "edge_cap_ws"
    ws.mkdir()
    (ws / "a.py").write_text("import b\n", encoding="utf-8")
    (ws / "b.py").write_text("import c\n", encoding="utf-8")
    (ws / "c.py").write_text("import a\n", encoding="utf-8")

    # Constructor max_graph_edges=2 truncates the back-edge c.py -> a.py
    capped_tools = _index_map(ws, max_graph_edges=2)
    rmap = capped_tools["repo_map"].invoke({})
    assert "partial (graph_edge_limit=2)" in rmap
    assert "scan: complete" not in rmap
    assert "Cycles: 0" not in rmap
    assert "unverified" in rmap

    summary = capped_tools["import_graph"].invoke({})
    assert "partial (graph_edge_limit=2)" in summary
    assert "scan=complete" not in summary
    assert "Cycles: 0" not in summary
    assert "Detected Import Cycles: none" not in summary
    assert "unverified" in summary

    targeted = capped_tools["import_graph"].invoke({"target": "a.py"})
    assert "partial (graph_edge_limit=2)" in targeted
    assert "Cycles Involving Target: none" not in targeted
    assert "unverified" in targeted

    # Without truncation, the 3-node cycle is detected normally
    full_tools = _index_map(ws, max_graph_edges=10**9)
    full_summary = full_tools["import_graph"].invoke({})
    assert "scan=complete" in full_summary
    assert "Cycles: 1" in full_summary
    assert "a.py, b.py, c.py" in full_summary
    assert MAX_GRAPH_EDGES_INDEX_LIMIT == 10000


def test_remediation_namespace_parent_with_regular_and_namespace_subpackages(tmp_path: Path) -> None:
    ws = tmp_path / "mixed_ns_ws"
    (ws / "ns" / "sub").mkdir(parents=True)
    (ws / "ns" / "sub2" / "deep").mkdir(parents=True)

    # ns/ has NO __init__.py (PEP 420 namespace), but ns/sub/__init__.py IS a regular package.
    (ws / "ns" / "sub" / "__init__.py").write_text("INIT_CONST = 1\n", encoding="utf-8")
    (ws / "ns" / "sub" / "helper.py").write_text("VALUE = 2\n", encoding="utf-8")
    (ws / "ns" / "sub" / "worker.py").write_text(
        "from . import helper\n"
        "from ..sub2.deep import leaf\n",
        encoding="utf-8",
    )
    (ws / "ns" / "sub2" / "deep" / "leaf.py").write_text("X = 3\n", encoding="utf-8")
    (ws / "caller.py").write_text(
        "from ns.sub import helper\n"
        "from ns.sub import INIT_CONST\n",
        encoding="utf-8",
    )

    tools = _index_map(ws)
    rmap = tools["repo_map"].invoke({})
    assert "Regular Packages: 1" in rmap
    assert "Namespace Packages: 3" in rmap  # ns, ns.sub2, ns.sub2.deep
    assert "Namespace Packages (PEP 420): ns, ns.sub2, ns.sub2.deep" in rmap
    assert "ns/sub/helper.py -> ns.sub.helper (regular" in rmap
    assert "ns/sub2/deep/leaf.py -> ns.sub2.deep.leaf (namespace" in rmap

    caller_graph = tools["import_graph"].invoke({"target": "caller.py"})
    assert "caller.py -> ns/sub/helper.py" in caller_graph
    assert "caller.py -> ns/sub/__init__.py" in caller_graph
    assert "missing_namespace_submodule" not in caller_graph

    worker_graph = tools["import_graph"].invoke({"target": "ns/sub/worker.py"})
    assert "ns/sub/worker.py -> ns/sub/helper.py" in worker_graph
    assert "ns/sub/worker.py -> ns/sub2/deep/leaf.py" in worker_graph
    assert "unresolved" not in worker_graph


def test_remediation_pkg_init_no_false_self_loops_and_real_cycles_preserved(tmp_path: Path) -> None:
    ws = tmp_path / "init_loop_ws"
    (ws / "pkg" / "sub").mkdir(parents=True)
    (ws / "cyc" / "inner").mkdir(parents=True)

    # Normal package exports/relative imports: must NOT create self-loops or parent-child cycles.
    (ws / "pkg" / "__init__.py").write_text(
        "from . import helper\n"
        "from . import sub\n"
        "from . import ONLY_IN_INIT\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "helper.py").write_text("VAL = 1\n", encoding="utf-8")
    (ws / "pkg" / "sub" / "__init__.py").write_text("from .. import helper\n", encoding="utf-8")

    # Separate package with a GENUINE mutual cycle.
    (ws / "cyc" / "__init__.py").write_text("from . import inner\n", encoding="utf-8")
    (ws / "cyc" / "inner" / "__init__.py").write_text("import cyc\n", encoding="utf-8")

    tools = _index_map(ws)
    pkg_init_graph = tools["import_graph"].invoke({"target": "pkg/__init__.py"})
    assert "pkg/__init__.py -> pkg/__init__.py" not in pkg_init_graph
    assert "pkg/__init__.py -> pkg/helper.py" in pkg_init_graph
    assert "pkg/__init__.py -> pkg/sub/__init__.py" in pkg_init_graph
    assert "Cycles Involving Target: none" in pkg_init_graph

    sub_init_graph = tools["import_graph"].invoke({"target": "pkg/sub/__init__.py"})
    assert "pkg/sub/__init__.py -> pkg/helper.py" in sub_init_graph
    assert "pkg/sub/__init__.py -> pkg/__init__.py" not in sub_init_graph
    assert "Cycles Involving Target: none" in sub_init_graph

    # Genuine cycle in cyc/ is still detected while pkg/ has zero cycles
    summary = tools["import_graph"].invoke({})
    assert "Cycles: 1" in summary
    assert "cyc/__init__.py, cyc/inner/__init__.py" in summary
    assert "pkg/__init__.py" not in summary.split("Detected Import Cycles")[1]


def test_remediation_scoped_subdirectory_preserves_package_and_src_roots(tmp_path: Path) -> None:
    # 1. Flat layout scoped to path="pkg"
    flat_ws = tmp_path / "scoped_flat"
    (flat_ws / "pkg" / "sub").mkdir(parents=True)
    (flat_ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (flat_ws / "pkg" / "helper.py").write_text("H = 1\n", encoding="utf-8")
    (flat_ws / "pkg" / "sub" / "__init__.py").write_text("from .. import helper\n", encoding="utf-8")
    (flat_ws / "outside.py").write_text("X = 1\n", encoding="utf-8")

    flat_tools = _index_map(flat_ws)
    scoped_map = flat_tools["repo_map"].invoke({"path": "pkg"})
    assert "Source Roots: ." in scoped_map
    assert "pkg/__init__.py -> pkg (" in scoped_map
    assert "pkg/helper.py -> pkg.helper" in scoped_map
    assert "pkg/sub/__init__.py -> pkg.sub" in scoped_map
    assert "outside.py" not in scoped_map

    scoped_graph = flat_tools["import_graph"].invoke({"path": "pkg", "target": "pkg/sub/__init__.py"})
    assert "pkg/sub/__init__.py -> pkg/helper.py" in scoped_graph
    assert "unresolved_relative_escape" not in scoped_graph
    assert "not_found" in flat_tools["import_graph"].invoke({"path": "pkg", "target": "outside.py"})

    # 2. src/ layout scoped to path="src/core"
    src_ws = tmp_path / "scoped_src"
    (src_ws / "src" / "core" / "sub").mkdir(parents=True)
    (src_ws / "tests").mkdir()
    (src_ws / "src" / "core" / "__init__.py").write_text("", encoding="utf-8")
    (src_ws / "src" / "core" / "service.py").write_text("S = 1\n", encoding="utf-8")
    (src_ws / "src" / "core" / "sub" / "__init__.py").write_text("from .. import service\n", encoding="utf-8")
    (src_ws / "tests" / "test_service.py").write_text("from core import service\n", encoding="utf-8")

    src_tools = _index_map(src_ws)
    src_scoped_map = src_tools["repo_map"].invoke({"path": "src/core"})
    assert "Source Roots: src, ." in src_scoped_map
    assert "src/core/__init__.py -> core (" in src_scoped_map
    assert "src/core/service.py -> core.service" in src_scoped_map
    assert "src/core/sub/__init__.py -> core.sub" in src_scoped_map
    assert "tests/test_service.py" not in src_scoped_map

    src_scoped_graph = src_tools["import_graph"].invoke({"path": "src/core", "target": "core.sub"})
    assert "src/core/sub/__init__.py -> src/core/service.py" in src_scoped_graph


def test_remediation_error_redaction_and_boundedness_improvements(tmp_path: Path) -> None:
    ws = tmp_path / "bounded_ws"
    (ws / "src" / "dup").mkdir(parents=True)
    (ws / "dup").mkdir()
    (ws / "src" / "dup" / "mod.py").write_text("A = 1\n", encoding="utf-8")
    (ws / "dup" / "mod.py").write_text("B = 2\n", encoding="utf-8")

    marker = "SECRET_MARKER_XYZ"
    secret_file = ws / f"file_{marker}.py"
    secret_file.write_text("X = 1\n", encoding="utf-8")

    # Hub node with 4 forward imports and 4 reverse importers for combined max_edges test
    fwd_imports = "".join(f"import f{i}\n" for i in range(4))
    (ws / "hub.py").write_text(fwd_imports, encoding="utf-8")
    for i in range(4):
        (ws / f"f{i}.py").write_text("", encoding="utf-8")
        (ws / f"r{i}.py").write_text("import hub\n", encoding="utf-8")

    tools = _index_map(ws, redact_fn=lambda s: s.replace(marker, "[REDACTED]"))

    # 1. Early-return and exception error redaction
    error_outputs = [
        tools["repo_map"].invoke({"path": f"missing_{marker}"}),
        tools["repo_map"].invoke({"path": f"file_{marker}.py"}),
        tools["repo_map"].invoke({"path": f"../{marker}"}),
        tools["import_graph"].invoke({"path": f"missing_{marker}"}),
        tools["import_graph"].invoke({"path": f"file_{marker}.py"}),
        tools["import_graph"].invoke({"path": f"../{marker}"}),
        tools["import_graph"].invoke({"target": f"missing_{marker}.py"}),
        tools["import_graph"].invoke({"target": f"bad_mod_{marker}"}),
        tools["import_graph"].invoke({"target": f"bad!{marker}"}),
        tools["import_graph"].invoke({"target": f"ctrl_{marker}\n"}),
    ]
    for err in error_outputs:
        assert marker not in err
        assert err.startswith("Error [")

    # 2. Combined max_edges limit across forward + reverse when direction="both"
    both_capped = tools["import_graph"].invoke(
        {"target": "hub.py", "direction": "both", "depth": 1, "max_edges": 5}
    )
    hop_lines = [ln for ln in both_capped.splitlines() if "[hop " in ln]
    assert len(hop_lines) == 5
    assert "truncated at max_edges=5" in both_capped

    # 3. Dotted ambiguous module target reports ambiguity instead of silent first-match
    dup_err = tools["import_graph"].invoke({"target": "dup.mod"})
    assert "Error [invalid_arguments]:" in dup_err
    assert "ambiguous module target 'dup.mod'" in dup_err
    assert "dup/mod.py" in dup_err and "src/dup/mod.py" in dup_err


def test_symbol_extraction_kinds_scopes_and_identities(tmp_path: Path) -> None:
    ws = tmp_path / "sym_ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "models.py").write_text(
        "from typing import TypeAlias\n"
        "\n"
        "MAX_RETRIES: int = 3\n"
        "default_timeout = 30\n"
        "LegacyAlias: TypeAlias = list[str]\n"
        "type UserId = int | str\n"
        "\n"
        "class BaseEntity:\n"
        "    table_name: str = 'base'\n"
        "\n"
        "@dec_outer\n"
        "@dec_inner(flag=True)\n"
        "class UserService(BaseEntity, Mixin):\n"
        "    kind_tag = 'service'\n"
        "\n"
        "    class Config:\n"
        "        strict = True\n"
        "\n"
        "    def __init__(self, user_id: UserId) -> None:\n"
        "        self.instance_only = user_id\n"
        "        local_tmp = 1\n"
        "\n"
        "    @property\n"
        "    async def fetch_user(self, active: bool = True) -> dict[str, str]:\n"
        "        async def inner_loader(step: int) -> int:\n"
        "            return step\n"
        "        def sync_helper() -> None:\n"
        "            pass\n"
        "        return {}\n"
        "\n"
        "def run(x: int) -> int:\n"
        "    return x\n"
        "\n"
        "async def arun() -> None:\n"
        "    pass\n"
        "\n"
        "if MAX_RETRIES > 1:\n"
        "    def pick_mode() -> str:\n"
        "        return 'a'\n"
        "else:\n"
        "    def pick_mode() -> str:\n"
        "        return 'b'\n",
        encoding="utf-8",
    )
    (ws / "other.py").write_text("def run() -> None:\n    pass\n", encoding="utf-8")

    tools = _index_map(ws)

    # All classes & inheritance / decorators / nested class
    cls_res = tools["symbol_search"].invoke({"kind": "class"})
    assert "pkg/models.py::BaseEntity [class]" in cls_res
    assert "pkg/models.py::UserService [class]" in cls_res
    assert "bases=(BaseEntity, Mixin)" in cls_res
    assert "decorators=@dec_outer, @dec_inner(flag=True)" in cls_res
    assert "pkg/models.py::UserService.Config [class]" in cls_res
    assert "parent=pkg/models.py::UserService" in cls_res

    # Methods vs async methods vs functions vs async functions vs nested <locals>
    all_res = tools["symbol_search"].invoke({"path": "pkg/models.py", "max_results": 50})
    assert "pkg/models.py::MAX_RETRIES [constant]" in all_res
    assert "pkg/models.py::default_timeout [variable]" in all_res
    assert "pkg/models.py::LegacyAlias [type_alias]" in all_res
    assert "pkg/models.py::UserId [type_alias]" in all_res
    assert "pkg/models.py::BaseEntity.table_name [class_attribute]" in all_res
    assert "pkg/models.py::UserService.kind_tag [class_attribute]" in all_res
    assert "pkg/models.py::UserService.Config.strict [class_attribute]" in all_res
    assert "pkg/models.py::UserService.__init__ [method]" in all_res
    assert "pkg/models.py::UserService.fetch_user [async_method]" in all_res
    assert "decorators=@property" in all_res
    assert "pkg/models.py::UserService.fetch_user.<locals>.inner_loader [nested_async_function]" in all_res
    assert "pkg/models.py::UserService.fetch_user.<locals>.sync_helper [nested_function]" in all_res
    assert "pkg/models.py::arun [async_function]" in all_res

    # Instance attributes and local variables inside functions MUST NOT be misclassified as class/module attributes
    assert "instance_only" not in all_res
    assert "local_tmp" not in all_res

    # Conditional duplicate definitions get distinct collision-safe IDs
    dup_res = tools["symbol_search"].invoke({"query": "pick_mode"})
    assert "pkg/models.py::pick_mode#L" in dup_res
    assert "conditional, duplicate_in_scope" in dup_res
    assert "Matched Symbols: 2" in dup_res

    # Cross-file duplicate function names retain distinct file-anchored IDs
    run_res = tools["symbol_search"].invoke({"query": "run"})
    assert "other.py::run [function]" in run_res
    assert "pkg/models.py::run [function]" in run_res
    assert "pkg/models.py::arun [async_function]" in run_res

    # repo_map(include_symbols=True) displays real symbols, whereas include_symbols=False omits them
    rmap_with = tools["repo_map"].invoke({"include_symbols": True})
    assert "Indexed Symbols:" in rmap_with
    assert "sym: UserService(BaseEntity, Mixin) [class]" in rmap_with
    rmap_without = tools["repo_map"].invoke({"include_symbols": False})
    assert "sym:" not in rmap_without
    assert "Indexed Symbols:" not in rmap_without


def test_symbol_search_ranking_validation_bounds_security_and_cache(
    tmp_path: Path,
    monkeypatch,
) -> None:
    ws = tmp_path / "search_ws"
    other_ws = tmp_path / "other_ws"
    ws.mkdir()
    other_ws.mkdir()
    (ws / "sub").mkdir()
    (ws / ".venv").mkdir()
    (ws / ".venv" / "hidden_mod.py").write_text("def should_ignore(): pass\n", encoding="utf-8")

    secret = "AIzaSySecretSymbolMarker987654"
    (ws / ".env").write_text(f"API_KEY={secret}\n", encoding="utf-8")
    (ws / ".env.local").write_text("SECRET=1\n", encoding="utf-8")
    (ws / "alpha.py").write_text(
        f"SECRET_VAR: str = '{secret}'\n"
        "@tag('" + secret + "')\n"
        "def process():\n    return 1\n"
        "def process_batch():\n    return 2\n"
        "def helper_process_all():\n    return 3\n",
        encoding="utf-8",
    )
    (ws / "sub" / "nested.py").write_text(
        "class SubProcessor:\n"
        "    def run(self):\n"
        "        return 1\n",
        encoding="utf-8",
    )
    (ws / "broken.py").write_text("def bad(:\n    pass\n", encoding="utf-8")
    (ws / "deep_ast.py").write_text("v = " + "(" * 1500 + "1" + ")" * 1500 + "\n", encoding="utf-8")
    (ws / "notes.txt").write_text("not python\n", encoding="utf-8")
    (ws / f"missing_{secret}.py").write_text("DUMMY = 1\n", encoding="utf-8")

    outside = tmp_path / "outside_sym.py"
    outside.write_text("def outside_fn(): pass\n", encoding="utf-8")
    try:
        (ws / "ext_link.py").symlink_to(outside)
    except OSError:
        link = ws / "ext_link.py"
        link.write_text("placeholder = 1\n", encoding="utf-8")
        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self.name == "ext_link.py" else orig_is_symlink(self),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: outside if self.name == "ext_link.py" else orig_resolve(self, strict=strict),
        )

    tools = _index_map(
        ws,
        max_symbols_per_file=50,
        max_index_symbols=100,
        max_output_chars=16000,
        redact_fn=lambda s: s.replace(secret, "[REDACTED]"),
    )

    # Ranking: exact name > prefix > substring
    ranked = tools["symbol_search"].invoke({"query": "process"})
    pos_exact = ranked.index("alpha.py::process [")
    pos_prefix = ranked.index("alpha.py::process_batch [")
    pos_sub = ranked.index("alpha.py::helper_process_all [")
    assert pos_exact < pos_prefix < pos_sub

    # Redaction, dotenv, ignored dirs, symlink exclusion, malformed files don't break scan
    assert secret not in ranked
    assert "should_ignore" not in ranked
    assert "outside_fn" not in ranked
    assert "broken.py" not in ranked or "syntax/parse failure" in ranked

    all_symbols = tools["symbol_search"].invoke({"query": ""})
    assert "syntax/parse failure" in all_symbols
    assert ".env" not in all_symbols.lower()
    assert secret not in all_symbols
    assert len(all_symbols) <= DEFAULT_MAX_OUTPUT_CHARS

    # Single-file and directory path scopes
    dir_scoped = tools["symbol_search"].invoke({"path": "sub"})
    assert "SubProcessor" in dir_scoped
    assert "process_batch" not in dir_scoped
    file_scoped = tools["symbol_search"].invoke({"path": "sub/nested.py", "kind": "method"})
    assert "sub/nested.py::SubProcessor.run [method]" in file_scoped
    assert "SubProcessor [class]" not in file_scoped

    # Argument validation, traversal, ignored dirs, and error redaction
    errs = [
        tools["symbol_search"].func(query=123),  # type: ignore[arg-type]
        tools["symbol_search"].invoke({"query": f"bad\n{secret}"}),
        tools["symbol_search"].invoke({"query": "x" * 205}),
        tools["symbol_search"].func(kind=True),  # type: ignore[arg-type]
        tools["symbol_search"].invoke({"kind": f"bad_{secret}"}),
        tools["symbol_search"].invoke({"max_results": 0}),
        tools["symbol_search"].func(max_results=True),
        tools["symbol_search"].invoke({"path": f"../{secret}"}),
        tools["symbol_search"].invoke({"path": ".env"}),
        tools["symbol_search"].invoke({"path": ".venv/hidden_mod.py"}),
        tools["symbol_search"].invoke({"path": "notes.txt"}),
        tools["symbol_search"].invoke({"path": f"no_such_{secret}.py"}),
    ]
    for err in errs:
        assert err.startswith("Error [")
        assert secret not in err

    # Cache invalidation on modify, add, and delete
    assert "alpha.py::process" in tools["symbol_search"].invoke({"query": "process", "path": "alpha.py"})
    (ws / "alpha.py").write_text("def brand_new_symbol() -> int:\n    return 9\n", encoding="utf-8")
    assert "alpha.py::brand_new_symbol" in tools["symbol_search"].invoke({"query": "brand_new_symbol"})
    assert "alpha.py::process" not in tools["symbol_search"].invoke({"query": "process"})
    (ws / "alpha.py").unlink()
    deleted_res = tools["symbol_search"].invoke({"query": "brand_new_symbol"})
    assert "Matched Symbols: 0" in deleted_res
    assert "alpha.py::brand_new_symbol" not in deleted_res

    # Workspace isolation across factories
    (other_ws / "only_other.py").write_text("def other_only_fn(): pass\n", encoding="utf-8")
    other_tools = _index_map(other_ws)
    other_res = other_tools["symbol_search"].invoke({})
    assert "other_only_fn" in other_res
    assert "SubProcessor" not in other_res

    # Symbol truncation limits (per-file and repo-wide) + metadata field cap
    trunc_ws = tmp_path / "trunc_sym_ws"
    trunc_ws.mkdir()
    (trunc_ws / "big.py").write_text(
        "".join(f"def fn_{i:02d}(arg_{'x' * 200}: int = 1) -> None:\n    pass\n" for i in range(12)),
        encoding="utf-8",
    )
    (trunc_ws / "extra.py").write_text("def e1(): pass\ndef e2(): pass\n", encoding="utf-8")
    assert MAX_SYMBOLS_PER_FILE == 500
    assert MAX_INDEX_SYMBOLS == 20000
    assert MAX_SYMBOL_META_CHARS == 160
    capped_tools = _index_map(trunc_ws, max_symbols_per_file=5, max_index_symbols=6, max_output_chars=900)
    capped_res = capped_tools["symbol_search"].invoke({"max_results": 20})
    assert "per_file_symbol_limit=5" in capped_res
    assert "symbol_limit=6" in capped_res
    assert "Indexed Symbols: 6" in capped_res
    assert len(capped_res) <= 900
    # Signature field stays bounded even with huge parameter names
    assert "arg_" + "x" * 200 not in capped_res


def test_polish_unconditional_duplicates_vs_conditional_and_zero_symbol_truncation(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "polish_ws"
    ws.mkdir()
    (ws / "a_first.py").write_text(
        "from typing import overload\n"
        "\n"
        "class PropHolder:\n"
        "    @property\n"
        "    def value(self) -> int:\n"
        "        return 1\n"
        "\n"
        "    @value.setter\n"
        "    def value(self, v: int) -> None:\n"
        "        self._v = v\n"
        "\n"
        "@overload\n"
        "def convert(x: int) -> int: ...\n"
        "def convert(x):\n"
        "    return x\n"
        "\n"
        "def plain_dup():\n"
        "    return 1\n"
        "def plain_dup():\n"
        "    return 2\n"
        "\n"
        "if PropHolder:\n"
        "    def branch_fn():\n"
        "        return 1\n"
        "else:\n"
        "    def branch_fn():\n"
        "        return 2\n",
        encoding="utf-8",
    )

    tools = _index_map(ws)
    prop_res = tools["symbol_search"].invoke({"query": "value", "kind": "method"})
    assert "a_first.py::PropHolder.value#L5 [method, duplicate_in_scope]" in prop_res
    assert "a_first.py::PropHolder.value#L9 [method, duplicate_in_scope]" in prop_res
    assert "conditional" not in prop_res

    overload_res = tools["symbol_search"].invoke({"query": "convert"})
    assert "a_first.py::convert#L13 [function, duplicate_in_scope]" in overload_res
    assert "a_first.py::convert#L14 [function, duplicate_in_scope]" in overload_res
    assert "conditional" not in overload_res

    plain_dup_res = tools["symbol_search"].invoke({"query": "plain_dup"})
    assert "a_first.py::plain_dup#L17 [function, duplicate_in_scope]" in plain_dup_res
    assert "a_first.py::plain_dup#L19 [function, duplicate_in_scope]" in plain_dup_res
    assert "conditional" not in plain_dup_res

    cond_res = tools["symbol_search"].invoke({"query": "branch_fn"})
    assert "a_first.py::branch_fn#L23 [function, conditional, duplicate_in_scope]" in cond_res
    assert "a_first.py::branch_fn#L26 [function, conditional, duplicate_in_scope]" in cond_res

    # Exhaust repo-wide symbol cap in a_first.py so b_later.py has zero kept symbols
    trunc_ws = tmp_path / "zero_sym_trunc_ws"
    trunc_ws.mkdir()
    (trunc_ws / "a_first.py").write_text("def s1(): pass\ndef s2(): pass\n", encoding="utf-8")
    (trunc_ws / "b_later.py").write_text("def s3(): pass\ndef s4(): pass\n", encoding="utf-8")
    (trunc_ws / "c_empty.py").write_text("", encoding="utf-8")

    capped_tools = _index_map(trunc_ws, max_index_symbols=2)
    rmap_with = capped_tools["repo_map"].invoke({"include_symbols": True})
    assert "scan: partial (symbol_limit=2)" in rmap_with
    assert "Indexed Symbols: 2 (truncated)" in rmap_with
    assert "b_later.py -> b_later" in rmap_with
    assert "    ... (symbols omitted; truncated)" in rmap_with

    # include_symbols=False behavior preserved unchanged
    rmap_without = capped_tools["repo_map"].invoke({"include_symbols": False})
    assert "scan: complete" in rmap_without
    assert "symbols omitted" not in rmap_without
    assert "Indexed Symbols:" not in rmap_without


def test_symbol_references_imports_reexports_all_and_ambiguity(tmp_path: Path) -> None:
    ws = tmp_path / "refs_ws"
    (ws / "pkg" / "inner").mkdir(parents=True)
    (ws / "reexp_cyc_a").mkdir()
    (ws / "reexp_cyc_b").mkdir()
    (ws / "col_pkg").mkdir()
    (ws / "star_lit").mkdir()
    (ws / "star_dyn").mkdir()
    (ws / "tests").mkdir()

    (ws / "pkg" / "inner" / "__init__.py").write_text(
        "from .impl import CoreService\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "inner" / "impl.py").write_text(
        "class CoreService:\n"
        "    def execute(self) -> int:\n"
        "        return 1\n"
        "\n"
        "def compute(x: int) -> int:\n"
        "    return x\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "__init__.py").write_text(
        "from .inner import CoreService\n"
        "from .inner.impl import compute\n",
        encoding="utf-8",
    )

    # Consumer using direct import alias, module alias, re-exports, inheritance, decorators, annotations, constructor
    (ws / "consumer.py").write_text(
        "import pkg.inner.impl as impl_mod\n"
        "from pkg import CoreService as Cvc\n"
        "from pkg.inner import CoreService\n"
        "\n"
        "@impl_mod.compute\n"
        "def make_one(svc: Cvc) -> int:\n"
        "    a = CoreService()\n"
        "    b = impl_mod.CoreService()\n"
        "    return impl_mod.compute(1)\n"
        "\n"
        "class ChildSvc(Cvc):\n"
        "    pass\n",
        encoding="utf-8",
    )

    # Tests dir outside pkg/ referencing CoreService
    (ws / "tests" / "test_svc.py").write_text(
        "from pkg import CoreService\n"
        "\n"
        "def test_ok() -> None:\n"
        "    obj = CoreService()\n",
        encoding="utf-8",
    )

    # Re-export cycle (must not hang or crash)
    (ws / "reexp_cyc_a" / "__init__.py").write_text("from reexp_cyc_b import Phantom\n", encoding="utf-8")
    (ws / "reexp_cyc_b" / "__init__.py").write_text("from reexp_cyc_a import Phantom\n", encoding="utf-8")
    (ws / "cyc_caller.py").write_text("from reexp_cyc_a import Phantom\n", encoding="utf-8")

    # Package vs submodule collision
    (ws / "col_pkg" / "__init__.py").write_text("class Item:\n    pass\n", encoding="utf-8")
    (ws / "col_pkg" / "Item.py").write_text("class Item:\n    pass\n", encoding="utf-8")
    (ws / "col_caller.py").write_text("from col_pkg import Item\nx = Item()\n", encoding="utf-8")

    # Literal __all__ vs dynamic __all__
    (ws / "star_lit" / "__init__.py").write_text(
        "__all__ = ['exported_fn']\n"
        "def exported_fn(): return 1\n"
        "def private_unlisted(): return 2\n",
        encoding="utf-8",
    )
    (ws / "star_dyn" / "__init__.py").write_text(
        "__all__ = ['dyn_fn']\n"
        "__all__ += ['extra']\n"
        "def dyn_fn(): return 1\n",
        encoding="utf-8",
    )
    (ws / "star_user.py").write_text(
        "from star_lit import *\n"
        "from star_dyn import *\n"
        "exported_fn()\n"
        "private_unlisted()\n"
        "dyn_fn()\n",
        encoding="utf-8",
    )

    tools = _index_map(ws)
    assert set(tools) == {
        "repo_map",
        "import_graph",
        "symbol_search",
        "symbol_references",
        "impact_analysis",
    }

    # CoreService resolved across full repo (including multi-hop __init__ re-exports)
    core_refs = tools["symbol_references"].invoke({"symbol": "pkg/inner/impl.py::CoreService"})
    assert "scan: complete" in core_refs.lower()
    assert "Confirmed References" in core_refs
    # Direct re-export sites + consumer constructor/annotation/inheritance + impl_mod.CoreService()
    assert "pkg/inner/__init__.py:L1" in core_refs and "[reexport; confirmed" in core_refs
    assert "pkg/__init__.py:L1" in core_refs and "[reexport; confirmed" in core_refs
    assert "consumer.py:L2" in core_refs and "[import; confirmed" in core_refs
    assert "consumer.py:L6" in core_refs and "[annotation; confirmed" in core_refs
    assert "consumer.py:L7" in core_refs and "[constructor; confirmed" in core_refs
    assert "consumer.py:L8" in core_refs and "[constructor; confirmed" in core_refs
    assert "consumer.py:L11" in core_refs and "[inheritance; confirmed" in core_refs
    # Deterministic repeated invocations match byte-for-byte
    assert (
        tools["symbol_references"].invoke({"symbol": "pkg/inner/impl.py::CoreService"})
        == core_refs
    )

    # Module-aliased decorator and call resolve cleanly
    comp_refs = tools["symbol_references"].invoke({"symbol": "pkg.inner.impl.compute"})
    assert "consumer.py:L5" in comp_refs and "[decorator; confirmed" in comp_refs
    assert "consumer.py:L9" in comp_refs and "[call; confirmed" in comp_refs

    # Scoped caller search (`path="tests"`) still resolves target defined outside `tests/`
    scoped_refs = tools["symbol_references"].invoke(
        {"symbol": "CoreService", "path": "tests"}
    )
    assert "Caller Scope: tests" in scoped_refs
    assert "tests/test_svc.py:L1" in scoped_refs
    assert "tests/test_svc.py:L4" in scoped_refs
    assert "consumer.py" not in scoped_refs

    # Package/submodule collision is flagged ambiguous, never confirmed
    amb_item = tools["symbol_references"].invoke({"symbol": "col_pkg/__init__.py::Item"})
    assert "col_caller.py:L1" in amb_item and "ambiguous" in amb_item
    assert "col_caller.py:L2" in amb_item and "ambiguous" in amb_item

    # Target ambiguity error lists candidate IDs when two symbols share bare name
    dup_target_err = tools["symbol_references"].invoke({"symbol": "Item"})
    assert dup_target_err.startswith("Error [invalid_arguments]: ambiguous symbol 'Item'")
    assert "col_pkg/__init__.py::Item" in dup_target_err
    assert "col_pkg/Item.py::Item" in dup_target_err

    # Literal __all__ exposes exported_fn (ambiguous star) and does NOT confirm private_unlisted
    lit_exp = tools["symbol_references"].invoke({"symbol": "star_lit/__init__.py::exported_fn"})
    assert "star_user.py:L3" in lit_exp and "ambiguous" in lit_exp
    assert "[call; confirmed" not in lit_exp

    priv_unlisted = tools["symbol_references"].invoke({"symbol": "star_lit/__init__.py::private_unlisted"})
    assert "Confirmed References: (none)" in priv_unlisted
    assert "star_user.py:L4" not in priv_unlisted

    # Dynamic __all__ is flagged unresolved, never confirmed
    dyn_res = tools["symbol_references"].invoke({"symbol": "star_dyn/__init__.py::dyn_fn"})
    assert "star_user.py:L5" in dyn_res and "unresolved" in dyn_res
    assert "[call; confirmed" not in dyn_res


def test_symbol_references_lexical_shadowing_inheritance_and_dynamic(tmp_path: Path) -> None:
    ws = tmp_path / "scope_ws"
    ws.mkdir()

    (ws / "defs.py").write_text(
        "GLOBAL_TAG = 'mod'\n"
        "\n"
        "def target_fn(v: int = 1) -> int:\n"
        "    return v\n"
        "\n"
        "class BaseService:\n"
        "    def ping(self) -> int:\n"
        "        return 1\n"
        "\n"
        "    @classmethod\n"
        "    def cls_ping(cls) -> int:\n"
        "        return 2\n",
        encoding="utf-8",
    )

    (ws / "scopes.py").write_text(
        "from defs import GLOBAL_TAG, target_fn, BaseService\n"
        "\n"
        "def shadow_param(target_fn):\n"
        "    return target_fn()\n"
        "\n"
        "def shadow_local():\n"
        "    x = target_fn()  # real call\n"
        "    return x\n"
        "\n"
        "def shadow_whole_fn():\n"
        "    target_fn = lambda: 0\n"
        "    return target_fn()\n"
        "\n"
        "def shadow_comp(items):\n"
        "    return [target_fn() for target_fn in items]\n"
        "\n"
        "def use_global():\n"
        "    global target_fn\n"
        "    return target_fn()\n"
        "\n"
        "def outer_nonlocal():\n"
        "    target_fn = lambda: 9\n"
        "    def inner():\n"
        "        nonlocal target_fn\n"
        "        return target_fn()\n"
        "    return inner()\n"
        "\n"
        "class ClassScopeSkip:\n"
        "    GLOBAL_TAG = 'cls_attr'\n"
        "    def method(self):\n"
        "        return GLOBAL_TAG  # resolves to module GLOBAL_TAG, NOT ClassScopeSkip.GLOBAL_TAG\n"
        "\n"
        "class ChildService(BaseService):\n"
        "    def run(self):\n"
        "        self.ping()\n"
        "        self.cls_ping()\n"
        "\n"
        "class ExternalChild(UnknownExtBase):\n"
        "    def run(self):\n"
        "        self.ping()  # unknown base -> heuristic_attr only\n"
        "\n"
        "def dynamic_cases(obj):\n"
        "    obj.ping()\n"
        "    getattr(obj, 'ping')()\n"
        "    import importlib\n"
        "    importlib.import_module('defs')\n"
        "    defs.target_fn = lambda: 42\n",
        encoding="utf-8",
    )

    tools = _index_map(ws)

    # target_fn: shadow_local L7 + use_global L19 confirmed; shadow_param/shadow_whole_fn/shadow_comp/outer_nonlocal NOT confirmed!
    fn_refs = tools["symbol_references"].invoke({"symbol": "defs.py::target_fn"})
    assert "scopes.py:L1:" in fn_refs and "[import; confirmed" in fn_refs
    assert "scopes.py:L7:" in fn_refs and "[call; confirmed" in fn_refs
    assert "scopes.py:L19:" in fn_refs and "[call; confirmed" in fn_refs
    assert "scopes.py:L4:" not in fn_refs
    assert "scopes.py:L12:" not in fn_refs
    assert "scopes.py:L15:" not in fn_refs
    assert "scopes.py:L25:" not in fn_refs
    # Monkeypatch write classified unresolved (never confirmed)
    assert "scopes.py:L47:" in fn_refs and "unresolved" in fn_refs

    # Class-scope skip inside method body:
    # Module GLOBAL_TAG DOES see scopes.py:L31 reference inside ClassScopeSkip.method
    mod_tag_refs = tools["symbol_references"].invoke({"symbol": "defs.py::GLOBAL_TAG"})
    assert "scopes.py:L31:" in mod_tag_refs and "[name_read; confirmed" in mod_tag_refs
    # ClassScopeSkip.GLOBAL_TAG must NOT receive L31 reference!
    cls_tag_refs = tools["symbol_references"].invoke({"symbol": "scopes.py::ClassScopeSkip.GLOBAL_TAG"})
    assert "scopes.py:L31:" not in cls_tag_refs

    # Inheritance self.ping() / self.cls_ping() in ChildService -> confirmed;
    # ExternalChild.run self.ping(), obj.ping(), and getattr(obj, 'ping') -> unconfirmed only!
    ping_all = tools["symbol_references"].invoke(
        {"symbol": "defs.py::BaseService.ping", "include_ambiguous": True}
    )
    assert "scopes.py:L35:" in ping_all and "[call; confirmed" in ping_all
    assert "scopes.py:L40:" in ping_all and "heuristic_attr" in ping_all
    assert "scopes.py:L43:" in ping_all and "heuristic_attr" in ping_all
    assert "scopes.py:L44:" in ping_all and "unresolved" in ping_all

    # include_ambiguous=False suppresses heuristic_attr & unresolved candidates cleanly
    ping_strict = tools["symbol_references"].invoke(
        {"symbol": "defs.py::BaseService.ping", "include_ambiguous": False}
    )
    assert "scopes.py:L35:" in ping_strict
    assert "scopes.py:L40:" not in ping_strict
    assert "scopes.py:L43:" not in ping_strict
    assert "scopes.py:L44:" not in ping_strict
    assert "Ambiguous, Heuristic & Unresolved Candidates" not in ping_strict


def test_symbol_references_bounds_priority_security_cache_and_isolation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    ws = tmp_path / "sec_ref_ws"
    other_ws = tmp_path / "other_ref_ws"
    ws.mkdir()
    other_ws.mkdir()
    (ws / ".venv").mkdir()
    (ws / ".venv" / "secret_caller.py").write_text("from target_m import op\nop()\n", encoding="utf-8")

    secret = "AIzaSyRefSecretKey1234567890"
    (ws / ".env").write_text(f"API_KEY={secret}\n", encoding="utf-8")
    (ws / "target_m.py").write_text(
        f"def op(token: str = '{secret}') -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )
    (ws / "caller.py").write_text(
        "from target_m import op\n"
        "def c1(unknown):\n"
        "    unknown.op()\n"
        "    unknown.op()\n"
        "    unknown.op()\n"
        "    unknown.op()\n"
        "    op()\n",
        encoding="utf-8",
    )

    outside = tmp_path / "outside_ref.py"
    outside.write_text("from target_m import op\nop()\n", encoding="utf-8")
    try:
        (ws / "ext_ref.py").symlink_to(outside)
    except OSError:
        link = ws / "ext_ref.py"
        link.write_text("placeholder = 1\n", encoding="utf-8")
        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self.name == "ext_ref.py" else orig_is_symlink(self),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: outside if self.name == "ext_ref.py" else orig_resolve(self, strict=strict),
        )

    assert MAX_REFS_PER_FILE == 2000
    assert MAX_BINDINGS_PER_FILE == 2000
    assert MAX_INDEX_REFERENCES == 40000
    assert MAX_REEXPORT_HOPS == 4
    assert MAX_MRO_HOPS == 4

    tools = _index_map(
        ws,
        max_output_chars=16000,
        redact_fn=lambda s: s.replace(secret, "[REDACTED]"),
    )

    # Confirmed references prioritized before heuristic candidates under tight max_results
    prioritized = tools["symbol_references"].invoke({"symbol": "op", "max_results": 3})
    assert "Confirmed References (2 of 2):" in prioritized
    assert "caller.py:L1" in prioritized
    assert "caller.py:L7" in prioritized
    assert "showing 3" in prioritized
    assert "omitted; max_results=3" in prioritized
    assert "secret_caller" not in prioritized
    assert "ext_ref" not in prioritized
    assert secret not in prioritized
    assert ".env" not in prioritized.lower()

    # Error validation & secret redaction
    errs = [
        tools["symbol_references"].func(symbol=123),  # type: ignore[arg-type]
        tools["symbol_references"].invoke({"symbol": ""}),
        tools["symbol_references"].invoke({"symbol": f"bad\n{secret}"}),
        tools["symbol_references"].invoke({"symbol": f"../{secret}::op"}),
        tools["symbol_references"].invoke({"symbol": f"missing_{secret}"}),
        tools["symbol_references"].func(symbol="op", include_ambiguous="yes"),  # type: ignore[arg-type]
        tools["symbol_references"].invoke({"symbol": "op", "max_results": 0}),
        tools["symbol_references"].func(symbol="op", max_results=True),
        tools["symbol_references"].invoke({"symbol": "op", "path": f"../{secret}"}),
        tools["symbol_references"].invoke({"symbol": "op", "path": ".env"}),
        tools["symbol_references"].invoke({"symbol": "op", "path": ".venv/secret_caller.py"}),
        tools["symbol_references"].invoke({"symbol": "op", "path": f"missing_dir_{secret}"}),
    ]
    for err in errs:
        assert err.startswith("Error [")
        assert secret not in err

    # Reference index limits & deadline truncation honesty (while caller.py still has refs)
    ref_capped = _index_map(ws, max_index_references=1)
    rc_out = ref_capped["symbol_references"].invoke({"symbol": "op"})
    assert "ref_limit=1" in rc_out
    assert "Scan: complete" not in rc_out

    deadlined = _index_map(ws, scan_deadline_seconds=0.0)
    dl_out = deadlined["symbol_references"].invoke({"symbol": "op"})
    assert "deadline=" in dl_out

    # Output cap enforcement
    tiny_out = _index_map(ws, max_output_chars=350)["symbol_references"].invoke({"symbol": "op"})
    assert len(tiny_out) <= 350

    # Cache invalidation when caller is edited
    (ws / "caller.py").write_text("x = 1\n", encoding="utf-8")
    updated = tools["symbol_references"].invoke({"symbol": "op"})
    assert "Confirmed References: (none)" in updated

    # Workspace isolation
    (other_ws / "m.py").write_text("def op(): pass\n", encoding="utf-8")
    other_refs = _index_map(other_ws)["symbol_references"].invoke({"symbol": "op"})
    assert "Confirmed References: (none)" in other_refs
    assert "caller.py" not in other_refs


def test_remediation_dotted_imports_binding_caps_collisions_and_enclosing_scopes(tmp_path: Path) -> None:
    # 1. Unaliased vs aliased dotted imports and multi-level packages
    ws_imp = tmp_path / "imp_ws"
    (ws_imp / "pkg" / "a").mkdir(parents=True)
    (ws_imp / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws_imp / "pkg" / "a" / "__init__.py").write_text("", encoding="utf-8")
    (ws_imp / "pkg" / "mod.py").write_text(
        "def target(): return 1\n"
        "class Svc:\n"
        "    def ping(self): return 2\n",
        encoding="utf-8",
    )
    (ws_imp / "pkg" / "a" / "b.py").write_text("def deep_fn(): return 3\n", encoding="utf-8")
    (ws_imp / "user_unaliased.py").write_text(
        "import pkg.mod\n"
        "import pkg.a.b\n"
        "pkg.mod.target()\n"
        "pkg.mod.Svc.ping()\n"
        "pkg.a.b.deep_fn()\n",
        encoding="utf-8",
    )
    (ws_imp / "user_aliased.py").write_text(
        "import pkg.mod as alias_mod\n"
        "import pkg.a.b as ab\n"
        "import pkg.mod as pkg\n"
        "alias_mod.target()\n"
        "ab.deep_fn()\n"
        "pkg.target()\n",
        encoding="utf-8",
    )

    tools_imp = _index_map(ws_imp)
    target_refs = tools_imp["symbol_references"].invoke({"symbol": "pkg/mod.py::target"})
    for expected_line in ("user_unaliased.py:L3:", "user_aliased.py:L4:", "user_aliased.py:L6:"):
        assert any(
            expected_line in line and "[call; confirmed; direct_module_member]" in line
            for line in target_refs.splitlines()
        ), f"Missing confirmed {expected_line} in:\n{target_refs}"

    ping_refs = tools_imp["symbol_references"].invoke({"symbol": "pkg/mod.py::Svc.ping"})
    assert any(
        "user_unaliased.py:L4:" in line and "[call; confirmed; class_member]" in line
        for line in ping_refs.splitlines()
    ), f"Missing confirmed user_unaliased.py:L4 in:\n{ping_refs}"

    deep_refs = tools_imp["symbol_references"].invoke({"symbol": "pkg/a/b.py::deep_fn"})
    for expected_line in ("user_unaliased.py:L5:", "user_aliased.py:L5:"):
        assert any(
            expected_line in line and "[call; confirmed; direct_module_member]" in line
            for line in deep_refs.splitlines()
        ), f"Missing confirmed {expected_line} in:\n{deep_refs}"

    # 2. Binding truncation soundness and distinct per_file_ref_limit / per_file_binding_limit diagnostics
    ws_bind = tmp_path / "bind_ws"
    ws_bind.mkdir()
    (ws_bind / "defs.py").write_text("def foo(): return 1\n", encoding="utf-8")
    (ws_bind / "other.py").write_text("def foo(): return 2\n", encoding="utf-8")
    (ws_bind / "caller.py").write_text(
        "from defs import foo\n"
        "a = 1\nb = 2\nc = 3\n"
        "def shadow_local_after_cap():\n"
        "    foo = lambda: 0\n"
        "    return foo()\n"
        "def shadow_param_after_cap(foo):\n"
        "    return foo()\n"
        "def shadow_import_after_cap():\n"
        "    from other import foo\n"
        "    return foo()\n"
        "def shadow_global_nonlocal():\n"
        "    foo_local = 1\n"
        "    def inner():\n"
        "        nonlocal foo_local\n"
        "        global foo\n"
        "        return foo()\n"
        "    return inner()\n",
        encoding="utf-8",
    )

    tools_bind_cap = _index_map(ws_bind, max_bindings_per_file=4)
    bind_out = tools_bind_cap["symbol_references"].invoke({"symbol": "defs.py::foo"})
    assert "per_file_binding_limit=4" in bind_out
    assert "per_file_ref_limit=" not in bind_out
    assert "Scan: complete" not in bind_out
    # Line 1 explicit import statement recorded before the cap remains confirmed
    assert "caller.py:L1:C0 [import; confirmed; direct_module_member]" in bind_out
    # No post-cap shadowed call may be reported as confirmed
    assert "Confirmed References (1 of 1):" in bind_out
    for ln in ("L7:", "L9:", "L12:", "L18:"):
        assert f"caller.py:{ln}" not in bind_out.split("Ambiguous, Heuristic", 1)[0]
    assert "bindings_truncated" in bind_out

    tools_ref_cap = _index_map(ws_bind, max_refs_per_file=2)
    ref_out = tools_ref_cap["symbol_references"].invoke({"symbol": "defs.py::foo"})
    assert "per_file_ref_limit=2" in ref_out
    assert "per_file_binding_limit=" not in ref_out

    # 3. Package __init__.py symbol vs submodule collision with attribute access
    ws_col = tmp_path / "col_ws"
    (ws_col / "pkg").mkdir(parents=True)
    (ws_col / "clean_pkg").mkdir()
    (ws_col / "reexp_pkg").mkdir()
    (ws_col / "pkg" / "__init__.py").write_text(
        "class sub:\n"
        "    @staticmethod\n"
        "    def run(): return 1\n",
        encoding="utf-8",
    )
    (ws_col / "pkg" / "sub.py").write_text("def run(): return 2\n", encoding="utf-8")
    (ws_col / "use.py").write_text("from pkg import sub\nsub.run()\n", encoding="utf-8")

    (ws_col / "clean_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws_col / "clean_pkg" / "sub.py").write_text("def clean_run(): return 3\n", encoding="utf-8")
    (ws_col / "use_clean.py").write_text("from clean_pkg import sub\nsub.clean_run()\n", encoding="utf-8")

    (ws_col / "reexp_pkg" / "__init__.py").write_text("from .impl import item\n", encoding="utf-8")
    (ws_col / "reexp_pkg" / "impl.py").write_text("class item:\n    def act(self): return 4\n", encoding="utf-8")
    (ws_col / "reexp_pkg" / "item.py").write_text("def act(): return 5\n", encoding="utf-8")
    (ws_col / "use_reexp.py").write_text("from reexp_pkg import item\nitem.act()\n", encoding="utf-8")

    tools_col = _index_map(ws_col)
    sub_run_refs = tools_col["symbol_references"].invoke({"symbol": "pkg/sub.py::run"})
    init_run_refs = tools_col["symbol_references"].invoke({"symbol": "pkg/__init__.py::sub.run"})
    assert "Confirmed References: (none)" in sub_run_refs
    assert "Confirmed References: (none)" in init_run_refs
    assert "use.py:L2:" in sub_run_refs and "[call; ambiguous;" in sub_run_refs
    assert "use.py:L2:" in init_run_refs and "[call; ambiguous;" in init_run_refs

    reexp_impl_refs = tools_col["symbol_references"].invoke({"symbol": "reexp_pkg/impl.py::item.act"})
    reexp_sub_refs = tools_col["symbol_references"].invoke({"symbol": "reexp_pkg/item.py::act"})
    assert "Confirmed References: (none)" in reexp_impl_refs
    assert "Confirmed References: (none)" in reexp_sub_refs
    assert "use_reexp.py:L2:" in reexp_impl_refs and "[call; ambiguous;" in reexp_impl_refs
    assert "use_reexp.py:L2:" in reexp_sub_refs and "[call; ambiguous;" in reexp_sub_refs

    clean_refs = tools_col["symbol_references"].invoke({"symbol": "clean_pkg/sub.py::clean_run"})
    assert "use_clean.py:L2:" in clean_refs and "[call; confirmed; direct_module_member]" in clean_refs

    # 4. Comprehension and lambda enclosing symbol attribution
    ws_comp = tmp_path / "comp_ws"
    ws_comp.mkdir()
    (ws_comp / "defs.py").write_text("def fn(v=1): return v\n", encoding="utf-8")
    (ws_comp / "comps.py").write_text(
        "from defs import fn\n"
        "MOD_LIST = [fn(i) for i in range(2)]\n"
        "def make_all(items):\n"
        "    a = [fn(x) for x in items]\n"
        "    b = {fn(x) for x in items}\n"
        "    c = {x: fn(x) for x in items}\n"
        "    d = sum(fn(x) for x in items)\n"
        "    e = lambda x: fn(x)\n"
        "    return a, b, c, d, e\n"
        "class Box:\n"
        "    def run(self, items):\n"
        "        return [[fn(y) for y in items] for _ in items]\n",
        encoding="utf-8",
    )

    tools_comp = _index_map(ws_comp)
    comp_refs = tools_comp["symbol_references"].invoke({"symbol": "defs.py::fn"})
    assert "comps.py:L2:" in comp_refs and "in <module>" in comp_refs
    for ln in ("L4:", "L5:", "L6:", "L7:", "L8:"):
        assert any(
            f"comps.py:{ln}" in line and "in comps.py::make_all ->" in line
            for line in comp_refs.splitlines()
        ), f"Expected comps.py::{ln} attributed to comps.py::make_all in:\n{comp_refs}"
    assert any(
        "comps.py:L12:" in line and "in comps.py::Box.run ->" in line
        for line in comp_refs.splitlines()
    ), f"Expected comps.py:L12 attributed to comps.py::Box.run in:\n{comp_refs}"


def test_remediation_mro_inheritance_uncertainty_propagation(tmp_path: Path) -> None:
    # 1. Exact base_mod -> truncated mid_mod -> leaf_mod reproduction + clean & multi-hop variants
    ws = tmp_path / "mro_trunc_ws"
    ws.mkdir()
    (ws / "base_mod.py").write_text(
        "class Base:\n"
        "    def ping(self):\n"
        "        return 1\n",
        encoding="utf-8",
    )
    (ws / "other_base.py").write_text(
        "class Base:\n"
        "    def ping(self):\n"
        "        return 2\n",
        encoding="utf-8",
    )
    # Truncated intermediate module: class declared AFTER cap, with shadowed import dropped
    (ws / "mid_mod.py").write_text(
        "from base_mod import Base\n"
        "k1 = 1\nk2 = 2\nk3 = 3\nk4 = 4\nk5 = 5\n"
        "from other_base import Base\n"
        "\n"
        "class Mid(Base):\n"
        "    pass\n",
        encoding="utf-8",
    )
    # Truncated intermediate module: class declared BEFORE cap
    (ws / "mid_before.py").write_text(
        "from base_mod import Base\n"
        "class MidBefore(Base):\n"
        "    pass\n"
        "k1 = 1\nk2 = 2\nk3 = 3\nk4 = 4\nk5 = 5\n",
        encoding="utf-8",
    )
    # Clean multi-hop chain anchored to truncated mid_mod via hop1 -> hop2
    (ws / "hop_mid.py").write_text(
        "from mid_mod import Mid\n"
        "class HopMid(Mid):\n"
        "    pass\n",
        encoding="utf-8",
    )
    # Clean non-truncated intermediate & leaf
    (ws / "clean_mid.py").write_text(
        "from base_mod import Base\n"
        "class CleanMid(Base):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (ws / "leaf_mod.py").write_text(
        "from mid_mod import Mid\n"
        "class Leaf(Mid):\n"
        "    def go(self):\n"
        "        return self.ping()\n",
        encoding="utf-8",
    )
    (ws / "leaf_before.py").write_text(
        "from mid_before import MidBefore\n"
        "class LeafBefore(MidBefore):\n"
        "    def go(self):\n"
        "        return self.ping()\n",
        encoding="utf-8",
    )
    (ws / "leaf_hop2.py").write_text(
        "from hop_mid import HopMid\n"
        "class LeafHop2(HopMid):\n"
        "    def go(self):\n"
        "        return self.ping()\n",
        encoding="utf-8",
    )
    (ws / "clean_leaf.py").write_text(
        "from clean_mid import CleanMid\n"
        "class CleanLeaf(CleanMid):\n"
        "    def go(self):\n"
        "        return self.ping()\n",
        encoding="utf-8",
    )
    # Multiple inheritance: one clean confirmed base + one truncated base
    (ws / "trunc_mixin.py").write_text(
        "from other_base import Base\n"
        "k1 = 1\nk2 = 2\nk3 = 3\nk4 = 4\nk5 = 5\n"
        "class TruncMixin(Base):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (ws / "multi_trunc.py").write_text(
        "from clean_mid import CleanMid\n"
        "from trunc_mixin import TruncMixin\n"
        "class Combined(CleanMid, TruncMixin):\n"
        "    def go(self):\n"
        "        return self.ping()\n",
        encoding="utf-8",
    )

    tools_capped = _index_map(ws, max_bindings_per_file=5)
    # Exact reviewer query: path="leaf_mod.py" outside mid_mod.py still detects truncation & blocks confirmation
    leaf_out = tools_capped["symbol_references"].invoke(
        {"symbol": "base_mod.py::Base.ping", "path": "leaf_mod.py"}
    )
    assert "Confirmed References: (none)" in leaf_out
    assert "per_file_binding_limit=5" in leaf_out
    assert "Scan: partial" in leaf_out
    assert "leaf_mod.py:L4:" in leaf_out and "[call; ambiguous;" in leaf_out
    assert "bindings_truncated" in leaf_out

    leaf_strict = tools_capped["symbol_references"].invoke(
        {"symbol": "base_mod.py::Base.ping", "path": "leaf_mod.py", "include_ambiguous": False}
    )
    assert "Confirmed References: (none)" in leaf_strict
    assert "leaf_mod.py:L4:" not in leaf_strict

    # Class declared before cap in truncated file also propagates uncertainty
    before_out = tools_capped["symbol_references"].invoke(
        {"symbol": "base_mod.py::Base.ping", "path": "leaf_before.py"}
    )
    assert "Confirmed References: (none)" in before_out
    assert "per_file_binding_limit=5" in before_out
    assert "leaf_before.py:L4:" in before_out and "[call; ambiguous;" in before_out

    # Multi-hop propagation through clean hop_mid -> truncated mid_mod -> base_mod
    hop2_out = tools_capped["symbol_references"].invoke(
        {"symbol": "base_mod.py::Base.ping", "path": "leaf_hop2.py"}
    )
    assert "Confirmed References: (none)" in hop2_out
    assert "per_file_binding_limit=5" in hop2_out
    assert "leaf_hop2.py:L4:" in hop2_out and "[call; ambiguous;" in hop2_out

    # Multiple inheritance combining clean base + truncated base must remain ambiguous
    multi_out = tools_capped["symbol_references"].invoke(
        {"symbol": "base_mod.py::Base.ping", "path": "multi_trunc.py"}
    )
    assert "Confirmed References: (none)" in multi_out
    assert "per_file_binding_limit=5" in multi_out
    assert "multi_trunc.py:L5:" in multi_out and "[call; ambiguous;" in multi_out

    # Clean non-truncated chain remains confirmed and complete
    clean_out = tools_capped["symbol_references"].invoke(
        {"symbol": "base_mod.py::Base.ping", "path": "clean_leaf.py"}
    )
    assert "Scan: complete" in clean_out
    assert "Confirmed References (1 of 1):" in clean_out
    assert "clean_leaf.py:L4:" in clean_out and "[call; confirmed; self_or_cls_inherited_class_member]" in clean_out

    # 2. Ambiguous imported base with two possible classes (duplicate source roots) + mixed multi-inheritance
    ws_amb = tmp_path / "amb_base_ws"
    (ws_amb / "src" / "dup").mkdir(parents=True)
    (ws_amb / "dup").mkdir(parents=True)
    (ws_amb / "src" / "dup" / "__init__.py").write_text("", encoding="utf-8")
    (ws_amb / "dup" / "__init__.py").write_text("", encoding="utf-8")
    (ws_amb / "src" / "dup" / "bases.py").write_text(
        "class AmbBase:\n"
        "    def ping(self): return 1\n",
        encoding="utf-8",
    )
    (ws_amb / "dup" / "bases.py").write_text(
        "class AmbBase:\n"
        "    def ping(self): return 2\n",
        encoding="utf-8",
    )
    (ws_amb / "sure.py").write_text(
        "class SureBase:\n"
        "    def ping(self): return 3\n",
        encoding="utf-8",
    )
    (ws_amb / "child.py").write_text(
        "from dup.bases import AmbBase\n"
        "from sure import SureBase\n"
        "class OnlyAmb(AmbBase):\n"
        "    def run(self):\n"
        "        return self.ping()\n"
        "class Mixed(SureBase, AmbBase):\n"
        "    def run(self):\n"
        "        return self.ping()\n",
        encoding="utf-8",
    )

    tools_amb = _index_map(ws_amb)
    for sym_target in ("src/dup/bases.py::AmbBase.ping", "dup/bases.py::AmbBase.ping"):
        amb_out = tools_amb["symbol_references"].invoke({"symbol": sym_target, "path": "child.py"})
        assert "Confirmed References: (none)" in amb_out
        assert "child.py:L5:" in amb_out and "[call; ambiguous;" in amb_out
        assert "child.py:L8:" in amb_out and "[call; ambiguous;" in amb_out

    sure_out = tools_amb["symbol_references"].invoke({"symbol": "sure.py::SureBase.ping", "path": "child.py"})
    assert "Confirmed References: (none)" in sure_out
    assert "child.py:L8:" in sure_out and "[call; ambiguous;" in sure_out


def test_runtime_integration_registration_rebinding_workflow_recovery_and_hitl(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import importlib
    from collections import Counter
    from unittest.mock import MagicMock

    import langchain.chat_models as lcm
    import pytest
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langgraph.types import Command

    import config as cfg_mod
    from agent.prompts import build_system_prompt

    ws_default = tmp_path / "default_ws"
    ws_a = tmp_path / "ws_alpha"
    ws_b = tmp_path / "ws_beta"
    for d in (ws_default, ws_a, ws_b):
        d.mkdir()

    secret = "AIzaSyFakeRepoIntelSecretKey987654"
    (ws_a / "svc.py").write_text("def alpha_fn():\n    return 1\n", encoding="utf-8")
    (ws_a / "pkg").mkdir()
    (ws_a / "pkg" / "sub.py").write_text("def pkg_fn():\n    return 3\n", encoding="utf-8")
    (ws_a / "pkg" / "use_pkg.py").write_text("from pkg.sub import pkg_fn\npkg_fn()\n", encoding="utf-8")
    (ws_a / "dup1.py").write_text("def shared():\n    return 1\n", encoding="utf-8")
    (ws_a / "dup2.py").write_text("def shared():\n    return 2\n", encoding="utf-8")
    (ws_a / "caller_a.py").write_text(
        f"from svc import alpha_fn\nTOKEN = '{secret}'\nalpha_fn()\n",
        encoding="utf-8",
    )
    (ws_a / ".env").write_text(f"API_KEY={secret}\n", encoding="utf-8")

    (ws_b / "svc_b.py").write_text("def beta_fn():\n    return 2\n", encoding="utf-8")
    (ws_b / "caller_b.py").write_text("from svc_b import beta_fn\nbeta_fn()\n", encoding="utf-8")

    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=ws_default,
        google_api_key=secret,
        tavily_api_key="",
        assemblyai_api_key="",
    )
    monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: fake_cfg)

    fake_model = MagicMock()
    bound_model = MagicMock()
    fake_model.bind_tools.return_value = bound_model
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)

    orig_cwd = Path.cwd()
    try:
        import CodingAgent

        importlib.reload(CodingAgent)

        # 1. Exact registration (once each, read-only, non-HITL) & schema checks
        tool_names = [t.name for t in CodingAgent.TOOLS]
        counts = Counter(tool_names)
        expected_repo_tools = ("repo_map", "import_graph", "symbol_search", "symbol_references")
        for tname in expected_repo_tools:
            assert counts[tname] == 1
            assert tname in CodingAgent.KNOWN_TOOL_NAMES
            assert tname not in CodingAgent.NEEDS_PERMISSION
            assert tname not in CodingAgent.FILESYSTEM_MUTATION_TOOLS

        sr_tool = CodingAgent.symbol_references
        sr_schema = sr_tool.args_schema.model_json_schema()
        assert {"symbol", "path", "include_ambiguous", "max_results"}.issubset(
            set(sr_schema.get("properties", {}))
        )
        assert "confirmed" in sr_tool.description.lower()
        assert "partial" in sr_tool.description.lower()

        # Prompt guidance covers repository-intelligence workflow cleanly
        prompt_text = str(build_system_prompt(ws_a).content)
        for keyword in ("repo_map", "import_graph", "symbol_search", "symbol_references"):
            assert keyword in prompt_text
        assert "never claim a symbol has no references when the scan is partial" in prompt_text.lower()

        # 2. Workspace binding & switching isolation
        CodingAgent.configure_workspace(ws_a)
        assert CodingAgent.WORKDIR == ws_a.resolve()
        ws_a_symbol_refs = CodingAgent.symbol_references
        ws_a_repo_map = CodingAgent.repo_map
        graph_a = CodingAgent.claude_code

        assert "alpha_fn" in ws_a_symbol_refs.invoke({"symbol": "alpha_fn"})
        assert "was not found" in ws_a_symbol_refs.invoke({"symbol": "beta_fn"})
        assert "svc.py" in ws_a_repo_map.invoke({})

        # Normal agent workflow + ambiguous/missing + partial scan + HITL write_file in ws_a
        bound_model.invoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "repo_map", "args": {"path": "/"}, "id": "rm_1"},
                    {"name": "import_graph", "args": {"path": "/"}, "id": "ig_1"},
                    {"name": "symbol_search", "args": {"query": "alpha_fn"}, "id": "ss_1"},
                    {"name": "symbol_references", "args": {"symbol": "svc.py::alpha_fn"}, "id": "sr_ok"},
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "symbol_references", "args": {"symbol": "shared"}, "id": "sr_ambig"},
                    {"name": "symbol_references", "args": {"symbol": "does_not_exist"}, "id": "sr_missing"},
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "write_file", "args": {"file_path": "note.txt", "text": "ok\n"}, "id": "wf_1"},
                ],
            ),
            AIMessage(content="Completed cross-file inspection and guarded write."),
        ]
        cfg_a = CodingAgent.build_run_config(thread_id="repo-intel-a")
        first_pause = graph_a.invoke(
            {"messages": [HumanMessage(content="Inspect alpha_fn callers and write note.txt")]},
            cfg_a,
        )
        # First two steps executed without HITL; third step paused on write_file HITL
        assert "__interrupt__" in first_pause
        tool_msgs = [m for m in first_pause["messages"] if isinstance(m, ToolMessage)]
        by_id = {m.tool_call_id: m for m in tool_msgs}
        assert "svc.py -> svc" in str(by_id["rm_1"].content)
        assert "caller_a.py -> svc.py" in str(by_id["ig_1"].content)
        assert "svc.py::alpha_fn" in str(by_id["ss_1"].content)
        assert "Confirmed References (2 of 2):" in str(by_id["sr_ok"].content)
        assert "caller_a.py:L3:" in str(by_id["sr_ok"].content)
        assert by_id["sr_ambig"].status == "error"
        assert "ambiguous symbol 'shared'" in str(by_id["sr_ambig"].content)
        assert by_id["sr_missing"].status == "error"
        assert "was not found" in str(by_id["sr_missing"].content)
        for msg in tool_msgs:
            assert secret not in str(msg.content)

        # Deny write_file via normal HITL resume -> succeeds without editing disk
        resumed = graph_a.invoke(
            Command(resume=[{"decision": "no"}]),
            cfg_a,
        )
        assert "__interrupt__" not in resumed
        assert not (ws_a / "note.txt").exists()

        # 3. Deterministic invalid query exhaustion, /pkg -> pkg recovery, & non-recoverable path_security
        bound_model.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{"name": "symbol_references", "args": {"symbol": "missing_x", "path": "/"}, "id": "r1"}]),
            AIMessage(content="", tool_calls=[{"name": "symbol_references", "args": {"symbol": " missing_x ", "path": "."}, "id": "r2"}]),
            AIMessage(content="", tool_calls=[{"name": "symbol_references", "args": {"symbol": "missing_x", "path": "/"}, "id": "r3"}]),
            AIMessage(content="", tool_calls=[{"name": "symbol_references", "args": {"symbol": "pkg_fn", "path": "/pkg"}, "id": "root_err"}]),
            AIMessage(content="", tool_calls=[{"name": "symbol_references", "args": {"symbol": "pkg_fn", "path": "pkg"}, "id": "rel_ok"}]),
            AIMessage(content="", tool_calls=[{"name": "symbol_references", "args": {"symbol": "pkg_fn", "path": "/pkg"}, "id": "root_repeat"}]),
            AIMessage(content="", tool_calls=[{"name": "symbol_references", "args": {"symbol": "alpha_fn", "path": f"../{secret}"}, "id": "sec_1"}]),
            AIMessage(content="", tool_calls=[{"name": "symbol_references", "args": {"symbol": "alpha_fn", "path": f"../{secret}"}, "id": "sec_2"}]),
            AIMessage(content="Stopped cleanly after bounded errors."),
        ]
        cfg_rec = CodingAgent.build_run_config(thread_id="repo-intel-recovery")
        rec_res = graph_a.invoke(
            {"messages": [HumanMessage(content="Test bounded recovery")]},
            cfg_rec,
        )
        rec_msgs = {
            m.tool_call_id: m for m in rec_res["messages"] if isinstance(m, ToolMessage)
        }
        assert rec_msgs["r1"].status == "error" and "was not found" in str(rec_msgs["r1"].content)
        assert rec_msgs["r2"].status == "error" and "was not found" in str(rec_msgs["r2"].content)
        assert rec_msgs["r3"].status == "error" and "retry_exhausted" in str(rec_msgs["r3"].content)
        assert rec_msgs["root_err"].status == "error" and "path_security" in str(rec_msgs["root_err"].content)
        assert rec_msgs["rel_ok"].status == "success"
        assert "pkg/use_pkg.py:L2:" in str(rec_msgs["rel_ok"].content)
        assert rec_msgs["root_repeat"].status == "error" and "retry_exhausted" in str(rec_msgs["root_repeat"].content)
        assert rec_msgs["sec_1"].status == "error" and "path_security" in str(rec_msgs["sec_1"].content)
        assert rec_msgs["sec_2"].status == "error" and "retry_exhausted" in str(rec_msgs["sec_2"].content)
        assert secret not in str(rec_msgs["sec_1"].content)

        # 4. Partial-scan notice propagation through ToolMessage + unexpected exception sanitization
        (ws_a / "many_calls.py").write_text(
            "from svc import alpha_fn\n" + "\n".join("alpha_fn()" for _ in range(8)) + "\n",
            encoding="utf-8",
        )
        bounded_tools = create_repo_intelligence_tools(
            ws_a,
            redact_fn=CodingAgent._redact_secret_text,
            max_refs_per_file=2,
        )
        bounded_sr = next(t for t in bounded_tools if t.name == "symbol_references")
        from langgraph.prebuilt import ToolNode

        from agent.errors import build_tool_error_handler

        tight_node = ToolNode(
            [bounded_sr],
            handle_tool_errors=build_tool_error_handler(redact_fn=CodingAgent._redact_secret_text),
        )
        orig_tool_node = CodingAgent.TOOL_NODE
        try:
            monkeypatch.setattr(CodingAgent, "TOOL_NODE", tight_node)
            bound_model.invoke.side_effect = [
                AIMessage(content="", tool_calls=[{"name": "symbol_references", "args": {"symbol": "svc.py::alpha_fn"}, "id": "part_1"}]),
                AIMessage(content="Observed partial scan notice."),
            ]
            cfg_part = CodingAgent.build_run_config(thread_id="repo-intel-partial")
            part_res = graph_a.invoke(
                {"messages": [HumanMessage(content="Check partial scan")]},
                cfg_part,
            )
            part_msg = next(m for m in part_res["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "part_1")
            assert "Scan: partial (per_file_ref_limit=2)" in str(part_msg.content)

            # Unexpected exception inside TOOL_NODE must never leak configured secret
            def _boom(**_kwargs) -> str:
                raise RuntimeError(f"boom with {secret}")

            monkeypatch.setattr(bounded_sr, "func", _boom)
            bound_model.invoke.side_effect = [
                AIMessage(content="", tool_calls=[{"name": "symbol_references", "args": {"symbol": "alpha_fn"}, "id": "boom_1"}]),
                AIMessage(content="Handled unexpected exception safely."),
            ]
            cfg_boom = CodingAgent.build_run_config(thread_id="repo-intel-boom")
            boom_res = graph_a.invoke(
                {"messages": [HumanMessage(content="Trigger unexpected error")]},
                cfg_boom,
            )
            boom_msg = next(m for m in boom_res["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "boom_1")
            assert boom_msg.status == "error"
            assert "Error [internal_error]:" in str(boom_msg.content)
            assert secret not in str(boom_msg.content)
        finally:
            monkeypatch.setattr(CodingAgent, "TOOL_NODE", orig_tool_node)

        # 5. Switch to ws_b: tools rebind to ws_b, old graph fails closed, old ws_a tools cannot see ws_b
        CodingAgent.configure_workspace(ws_b)
        assert CodingAgent.WORKDIR == ws_b.resolve()
        ws_b_refs = CodingAgent.symbol_references.invoke({"symbol": "beta_fn"})
        assert "caller_b.py:L2:" in ws_b_refs
        assert "caller_a.py" not in ws_b_refs
        assert "was not found" in CodingAgent.symbol_references.invoke({"symbol": "alpha_fn"})
        assert "was not found" in ws_a_symbol_refs.invoke({"symbol": "beta_fn"})

        with pytest.raises(CodingAgent.WorkspaceIsolationError):
            graph_a.invoke({"messages": [HumanMessage(content="stale")]}, cfg_a)
    finally:
        os.chdir(orig_cwd)


def test_recovery_canonicalization_distinguishes_rooted_and_relative_paths() -> None:
    from agent.recovery import canonicalize_tool_args, compute_action_signature

    for tool_name in (
        "glob_search",
        "grep_search",
        "project_overview",
        "repo_map",
        "import_graph",
        "symbol_search",
        "symbol_references",
    ):
        # Exact workspace-root aliases normalize identically to "."
        sig_dot = compute_action_signature(tool_name, {"symbol": "foo", "path": "."})
        for root_alias in ("", "   ", "/", "\\", "./"):
            canon = canonicalize_tool_args(tool_name, {"symbol": "foo", "path": root_alias})
            assert canon["path"] == "."
            assert compute_action_signature(tool_name, {"symbol": "foo", "path": root_alias}) == sig_dot

        # Rooted, drive-absolute, UNC, and traversal paths remain distinct from relative "pkg"
        sig_rel = compute_action_signature(tool_name, {"symbol": "foo", "path": "pkg"})
        assert compute_action_signature(tool_name, {"symbol": "foo", "path": "./pkg"}) == sig_rel
        for non_rel in (
            "/pkg",
            "\\pkg",
            "C:\\pkg",
            "C:/pkg",
            "\\\\server\\share\\pkg",
            "//server/share/pkg",
            "../pkg",
        ):
            assert compute_action_signature(tool_name, {"symbol": "foo", "path": non_rel}) != sig_rel

        assert (
            compute_action_signature(tool_name, {"symbol": "foo", "path": "/pkg"})
            != compute_action_signature(tool_name, {"symbol": "foo", "path": "C:\\pkg"})
        )
        assert (
            compute_action_signature(tool_name, {"symbol": "foo", "path": "/pkg"})
            != compute_action_signature(tool_name, {"symbol": "foo", "path": "//pkg"})
        )


def test_explicit_ignored_dir_scopes_rejected_consistently(tmp_path: Path) -> None:
    ws = tmp_path / "ignored_scope_ws"
    (ws / ".venv" / "lib").mkdir(parents=True)
    (ws / ".git" / "hooks").mkdir(parents=True)
    (ws / "node_modules" / "pkg").mkdir(parents=True)
    (ws / "__pycache__").mkdir(parents=True)
    (ws / "src" / "valid_pkg" / "sub" / "__pycache__").mkdir(parents=True)

    (ws / ".venv" / "lib" / "secret_op.py").write_text("def venv_op():\n    return 1\n", encoding="utf-8")
    (ws / ".git" / "hooks" / "git_mod.py").write_text("def git_op():\n    return 2\n", encoding="utf-8")
    (ws / "node_modules" / "pkg" / "js_py.py").write_text("def nm_op():\n    return 3\n", encoding="utf-8")
    (ws / "__pycache__" / "cached.py").write_text("def cache_op():\n    return 4\n", encoding="utf-8")
    (ws / "src" / "valid_pkg" / "sub" / "__pycache__" / "nested_cached.py").write_text(
        "def nested_cache_op():\n    return 5\n",
        encoding="utf-8",
    )
    (ws / "src" / "valid_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "src" / "valid_pkg" / "real_mod.py").write_text(
        "def real_fn() -> int:\n    return 42\n\ndef caller() -> int:\n    return real_fn()\n",
        encoding="utf-8",
    )
    (ws / ".env").write_text("SECRET_TOKEN=topsecret\n", encoding="utf-8")

    tools = _index_map(ws)
    ignored_dir_targets = (
        ".venv",
        ".venv/lib",
        ".git",
        ".git/hooks",
        "node_modules",
        "node_modules/pkg",
        "__pycache__",
        "src/valid_pkg/sub/__pycache__",
    )
    for target in ignored_dir_targets:
        for out in (
            tools["repo_map"].invoke({"path": target}),
            tools["import_graph"].invoke({"path": target}),
            tools["symbol_search"].invoke({"path": target}),
            tools["symbol_references"].invoke({"symbol": "real_fn", "path": target}),
        ):
            assert out.startswith("Error [path_security]:"), f"{target} was not rejected: {out}"
            assert "venv_op" not in out
            assert "git_op" not in out
            assert "nm_op" not in out
            assert "cache_op" not in out

    # Files inside ignored directories and .env remain blocked too
    for file_target in (
        ".venv/lib/secret_op.py",
        "src/valid_pkg/sub/__pycache__/nested_cached.py",
        ".env",
    ):
        for out in (
            tools["symbol_search"].invoke({"path": file_target}),
            tools["symbol_references"].invoke({"symbol": "real_fn", "path": file_target}),
        ):
            assert out.startswith("Error [path_security]:"), f"{file_target} was not rejected: {out}"

    for out in (
        tools["repo_map"].invoke({"path": ".env"}),
        tools["import_graph"].invoke({"path": ".env"}),
    ):
        assert out.startswith("Error [path_security]:")

    # Normal non-ignored directories and valid Python file targets continue working
    assert "real_mod.py" in tools["repo_map"].invoke({"path": "src/valid_pkg"})
    ig_dir = tools["import_graph"].invoke({"path": "src/valid_pkg"})
    assert "scope=src/valid_pkg" in ig_dir
    assert "Modules: 2" in ig_dir
    assert "Import Graph for src/valid_pkg/real_mod.py" in tools["import_graph"].invoke(
        {"path": "src/valid_pkg", "target": "src/valid_pkg/real_mod.py"}
    )
    assert "real_fn" in tools["symbol_search"].invoke({"path": "src/valid_pkg"})
    assert "real_fn" in tools["symbol_search"].invoke({"path": "src/valid_pkg/real_mod.py"})
    ref_dir = tools["symbol_references"].invoke({"symbol": "real_fn", "path": "src/valid_pkg"})
    ref_file = tools["symbol_references"].invoke(
        {"symbol": "real_fn", "path": "src/valid_pkg/real_mod.py"}
    )
    assert "Confirmed References (1 of 1):" in ref_dir
    assert "real_mod.py:L5:" in ref_file


def test_match_pattern_bindings_references_and_scope_isolation(tmp_path: Path) -> None:
    ws = tmp_path / "match_ws"
    ws.mkdir()

    (ws / "match_mod.py").write_text(
        "def case_fn() -> int:\n"
        "    return 1\n\n"
        "def star_fn() -> int:\n"
        "    return 2\n\n"
        "def map_fn() -> int:\n"
        "    return 3\n\n"
        "def as_fn() -> int:\n"
        "    return 4\n",
        encoding="utf-8",
    )
    (ws / "model_mod.py").write_text(
        "class TargetClass:\n"
        "    pass\n\n"
        "CONST_VAL = 99\n"
        "MAP_KEY = 'item'\n",
        encoding="utf-8",
    )
    (ws / "match_user.py").write_text(
        "from match_mod import as_fn, case_fn, map_fn, star_fn\n\n"
        "def f(value):\n"
        "    match value:\n"
        "        case case_fn:\n"
        "            return case_fn()\n"
        "    return 0\n\n"
        "def nested_captures(seq, mapping):\n"
        "    match seq:\n"
        "        case [1, *star_fn] as as_fn:\n"
        "            return star_fn() + as_fn()\n"
        "    match mapping:\n"
        "        case {'k': (x, as_fn), **map_fn}:\n"
        "            return map_fn() + as_fn()\n"
        "    return 0\n\n"
        "def g():\n"
        "    match 1:\n"
        "        case _:\n"
        "            return case_fn()\n",
        encoding="utf-8",
    )
    (ws / "pattern_refs.py").write_text(
        "import model_mod\n"
        "from model_mod import TargetClass\n\n"
        "def inspect_unqual(value) -> bool:\n"
        "    match value:\n"
        "        case TargetClass():\n"
        "            return True\n"
        "    return False\n\n"
        "def inspect_qual(value, mapping) -> int:\n"
        "    match value:\n"
        "        case model_mod.TargetClass():\n"
        "            return 1\n"
        "        case model_mod.CONST_VAL:\n"
        "            return model_mod.CONST_VAL\n"
        "    match mapping:\n"
        "        case {model_mod.MAP_KEY: captured}:\n"
        "            return 2\n"
        "    return 0\n",
        encoding="utf-8",
    )

    tools = _index_map(ws)

    # A & F: Capture shadowing inside `f` does not produce confirmed call,
    # while `g()` and import statement remain confirmed.
    case_refs = tools["symbol_references"].invoke({"symbol": "match_mod.py::case_fn"})
    assert "Confirmed References (2 of 2):" in case_refs
    assert "match_user.py:L1:" in case_refs
    assert "match_user.py:L21:" in case_refs
    assert "match_user.py:L6:" not in case_refs

    # B: Nested MatchAs, MatchStar, and MatchMapping captures shadow imported symbols.
    for sym_name in ("star_fn", "map_fn", "as_fn"):
        out = tools["symbol_references"].invoke({"symbol": f"match_mod.py::{sym_name}"})
        assert "Confirmed References (1 of 1):" in out, out
        assert "match_user.py:L1:" in out

    # C: Class-pattern references (unqualified and qualified)
    cls_refs = tools["symbol_references"].invoke({"symbol": "model_mod.py::TargetClass"})
    assert "Confirmed References (3 of 3):" in cls_refs
    assert "pattern_refs.py:L2:" in cls_refs
    assert "pattern_refs.py:L6:" in cls_refs
    assert "pattern_refs.py:L12:" in cls_refs

    # D: Value-pattern and mapping-key value references (without creating local capture bindings)
    const_refs = tools["symbol_references"].invoke({"symbol": "model_mod.py::CONST_VAL"})
    assert "Confirmed References (2 of 2):" in const_refs
    assert "pattern_refs.py:L14:" in const_refs
    assert "pattern_refs.py:L15:" in const_refs

    map_key_refs = tools["symbol_references"].invoke({"symbol": "model_mod.py::MAP_KEY"})
    assert "Confirmed References (1 of 1):" in map_key_refs
    assert "pattern_refs.py:L17:" in map_key_refs

    # E: Binding truncation prevents missed pattern captures from causing false confirmed refs
    (ws / "trunc_match.py").write_text(
        "from match_mod import case_fn\n\n"
        "def h(value):\n"
        "    b1 = 1\n"
        "    b2 = 2\n"
        "    b3 = 3\n"
        "    match value:\n"
        "        case case_fn:\n"
        "            return case_fn()\n"
        "    return 0\n",
        encoding="utf-8",
    )
    trunc_tools = _index_map(ws, max_bindings_per_file=4)
    trunc_out = trunc_tools["symbol_references"].invoke(
        {"symbol": "match_mod.py::case_fn", "path": "trunc_match.py"}
    )
    assert "trunc_match.py:L9:" not in trunc_out.split("Ambiguous/Heuristic Candidates:")[0]
    assert "per_file_binding_limit=4" in trunc_out


def test_partial_scan_not_found_honesty_and_node_cap_metadata(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from agent.errors import classify_tool_output

    secret = "super_secret_token_8b32"
    ws = tmp_path / "partial_honesty_ws"
    ws.mkdir()
    (ws / "a_first.py").write_text(
        "def a1() -> int:\n    return 1\n\ndef a2() -> int:\n    return 2\n",
        encoding="utf-8",
    )
    (ws / "b_syms.py").write_text(
        "".join(f"def sym_{i}() -> int:\n    return {i}\n" for i in range(6)),
        encoding="utf-8",
    )
    (ws / "c_clean.py").write_text("def clean_fn() -> int:\n    return 9\n", encoding="utf-8")
    (ws / "d_edge.py").write_text("import a_first\nimport z_last\n", encoding="utf-8")
    (ws / "z_last.py").write_text("def zeta() -> int:\n    return 99\n", encoding="utf-8")

    # Complete scan keeps concise Error [not_found] without partial-scan noise
    full_tools = _index_map(ws, redact_fn=lambda text: text.replace(secret, "[REDACTED]"))
    comp_sr = full_tools["symbol_references"].invoke({"symbol": f"missing_{secret}"})
    comp_ig = full_tools["import_graph"].invoke({"target": f"missing_{secret}"})
    assert comp_sr.startswith("Error [not_found]:")
    assert comp_ig.startswith("Error [not_found]:")
    assert "Incomplete index scan" not in comp_sr
    assert "Incomplete index scan" not in comp_ig
    assert secret not in comp_sr
    assert secret not in comp_ig

    # 1. File limit truncation affects both import_graph and symbol_references
    file_limited = _index_map(ws, max_index_files=1, max_output_chars=450)
    ig_fl = file_limited["import_graph"].invoke({"target": "z_last"})
    sr_fl = file_limited["symbol_references"].invoke({"symbol": "zeta"})
    assert ig_fl.startswith("Error [not_found]:")
    assert sr_fl.startswith("Error [not_found]:")
    assert "file_limit=1" in ig_fl and "may have been omitted from the index" in ig_fl
    assert "file_limit=1" in sr_fl and "may have been omitted from the index" in sr_fl
    assert len(sr_fl) <= 450
    sr_err = classify_tool_output(sr_fl, tool_name="symbol_references")
    ig_err = classify_tool_output(ig_fl, tool_name="import_graph")
    assert sr_err is not None and sr_err.category == "not_found"
    assert ig_err is not None and ig_err.category == "not_found"

    # 2. Node-cap truncation reports graph_node_limit (not file_limit) in repo_map, import_graph, & symbol_references
    node_limited = _index_map(ws, max_index_files=50, max_graph_nodes=1)
    rm_nl = node_limited["repo_map"].invoke({})
    ig_nl = node_limited["import_graph"].invoke({"target": "z_last"})
    sr_nl = node_limited["symbol_references"].invoke({"symbol": "zeta"})
    assert "graph_node_limit=1" in rm_nl and "file_limit=" not in rm_nl
    assert "graph_node_limit=1" in ig_nl and "file_limit=" not in ig_nl
    assert "graph_node_limit=1" in sr_nl and "file_limit=" not in sr_nl

    # 3. Symbol-limit and per-file-symbol-limit only apply to symbol_references, NOT import_graph(target=...)
    sym_limited = _index_map(ws, max_index_symbols=3)
    sr_sl = sym_limited["symbol_references"].invoke({"symbol": "zeta"})
    ig_sl_missing = sym_limited["import_graph"].invoke({"target": "never_existed"})
    assert sr_sl.startswith("Error [not_found]:") and "symbol_limit=3" in sr_sl
    assert ig_sl_missing.startswith("Error [not_found]:")
    assert "Incomplete index scan" not in ig_sl_missing

    per_file_limited = _index_map(ws, max_symbols_per_file=2)
    sr_pfl = per_file_limited["symbol_references"].invoke({"symbol": "sym_5"})
    assert sr_pfl.startswith("Error [not_found]:") and "per_file_symbol_limit=2" in sr_pfl

    # 4. Edges truncated alone does NOT make import_graph(target=missing) claim missing-module uncertainty
    edge_limited = _index_map(ws, max_graph_edges=1)
    ig_el = edge_limited["import_graph"].invoke({"target": "never_existed"})
    assert ig_el.startswith("Error [not_found]:")
    assert "Incomplete index scan" not in ig_el
    assert "graph_edge_limit" not in ig_el

    # 5. Deterministic deadline truncation produces partial-scan not_found for both tools
    ticks = iter([100.0, 100.01, 101.0, 200.0, 200.01, 201.0])
    monkeypatch.setattr("tools.repo_index.time.monotonic", lambda: next(ticks, 999.0))
    dl_tools = _index_map(ws, scan_deadline_seconds=0.5)
    ig_dl = dl_tools["import_graph"].invoke({"target": "z_last"})
    sr_dl = dl_tools["symbol_references"].invoke({"symbol": "zeta"})
    assert ig_dl.startswith("Error [not_found]:") and "deadline=0.5s" in ig_dl
    assert sr_dl.startswith("Error [not_found]:") and "deadline=0.5s" in sr_dl
    monkeypatch.undo()

    # 6. Oversized / unreadable file and syntax parse failure honesty
    (ws / "o_big.py").write_text("# " + ("y" * 260) + "\ndef huge_fn() -> int:\n    return 0\n", encoding="utf-8")
    (ws / "p_bad.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    tight_ws_tools = _index_map(
        ws,
        max_file_bytes=250,
        redact_fn=lambda text: text.replace(secret, "[REDACTED]"),
    )
    ig_skip = tight_ws_tools["import_graph"].invoke({"target": "o_big.py"})
    ig_skip_mod = tight_ws_tools["import_graph"].invoke({"target": "o_big"})
    ig_unrelated_path = tight_ws_tools["import_graph"].invoke({"target": "nonexistent_mod.py"})
    sr_skip = tight_ws_tools["symbol_references"].invoke({"symbol": "huge_fn"})
    sr_parse = tight_ws_tools["symbol_references"].invoke({"symbol": "broken"})
    sr_clean_qual = tight_ws_tools["symbol_references"].invoke({"symbol": "c_clean.py::truly_missing"})

    assert ig_skip.startswith("Error [not_found]:") and "skipped_files=1" in ig_skip
    assert ig_skip_mod.startswith("Error [not_found]:") and "skipped_files=1" in ig_skip_mod
    assert "Incomplete index scan" not in ig_unrelated_path
    assert sr_skip.startswith("Error [not_found]:")
    assert "skipped_files=1" in sr_skip and "parse_errors=1" in sr_skip
    assert sr_parse.startswith("Error [not_found]:") and "parse_errors=1" in sr_parse
    assert "Incomplete index scan" not in sr_clean_qual


def test_parsed_cache_lru_bounds_invalidation_isolation_and_concurrency(tmp_path: Path) -> None:
    from collections import OrderedDict
    from concurrent.futures import ThreadPoolExecutor

    def _get_cache(tool: object) -> OrderedDict:
        seen: set[int] = set()

        def _walk(obj: object) -> OrderedDict | None:
            if id(obj) in seen:
                return None
            seen.add(id(obj))
            func_obj = getattr(obj, "func", obj)
            closure = getattr(func_obj, "__closure__", None)
            code = getattr(func_obj, "__code__", None)
            if closure and code:
                for fname, cell in zip(code.co_freevars, closure):
                    val = cell.cell_contents
                    if fname == "parsed_cache" and isinstance(val, OrderedDict):
                        return val
                    hit = _walk(val)
                    if hit is not None:
                        return hit
            return None

        found = _walk(tool)
        assert found is not None
        return found

    assert MAX_PARSED_CACHE_ENTRIES == MAX_INDEX_FILES_LIMIT == 2000

    # 1. Exact LRU retention, eviction, deleted-file eviction, and reparse correctness
    ws = tmp_path / "lru_ws"
    ws.mkdir()
    for name in ("a", "b", "c", "d", "e"):
        (ws / f"{name}.py").write_text(f"def fn_{name}() -> int:\n    return 1\n", encoding="utf-8")

    lru_tools = _index_map(ws, max_parsed_cache_entries=3)
    cache = _get_cache(lru_tools["repo_map"])
    assert isinstance(cache, OrderedDict)

    for name in ("a", "b", "c"):
        assert f"fn_{name}" in lru_tools["symbol_search"].invoke({"path": f"{name}.py", "query": f"fn_{name}"})
    assert list(cache.keys()) == ["a.py", "b.py", "c.py"]

    # Touch a.py so it becomes MRU, then insert d.py -> evicts b.py (oldest)
    assert "fn_a" in lru_tools["symbol_search"].invoke({"path": "a.py", "query": "fn_a"})
    assert list(cache.keys()) == ["b.py", "c.py", "a.py"]
    assert "fn_d" in lru_tools["symbol_search"].invoke({"path": "d.py", "query": "fn_d"})
    assert list(cache.keys()) == ["c.py", "a.py", "d.py"]
    assert len(cache) == 3

    # Delete c.py (outside subsequent single-file scans) and scan e.py -> c.py is LRU-evicted
    (ws / "c.py").unlink()
    assert "fn_a" in lru_tools["symbol_search"].invoke({"path": "a.py", "query": "fn_a"})
    assert "fn_e" in lru_tools["symbol_search"].invoke({"path": "e.py", "query": "fn_e"})
    assert "c.py" not in cache
    assert len(cache) == 3

    # Modify evicted b.py and rescan -> reparses fresh AST
    (ws / "b.py").write_text("def fn_b_v2() -> int:\n    return 2\n", encoding="utf-8")
    assert "b.py::fn_b_v2" in lru_tools["symbol_search"].invoke({"path": "b.py", "query": "fn_b_v2"})
    assert len(cache) == 3

    # Delete and recreate e.py + verify multi-scope consistency & root pruning
    (ws / "e.py").unlink()
    (ws / "e.py").write_text("def fn_e_recreated() -> int:\n    return 3\n", encoding="utf-8")
    assert "e.py::fn_e_recreated" in lru_tools["symbol_search"].invoke({"path": "e.py", "query": "fn_e_recreated"})
    assert "e.py::fn_e_recreated" in lru_tools["symbol_search"].invoke({"query": "fn_e_recreated"})
    # Root directory scan prunes any deleted entries if present
    (ws / "d.py").unlink()
    assert "d.py" not in lru_tools["repo_map"].invoke({})
    assert "d.py" not in cache

    # 2. Workspace isolation across distinct tool closures
    other_ws = tmp_path / "other_lru_ws"
    other_ws.mkdir()
    (other_ws / "only_other.py").write_text("def other_fn(): pass\n", encoding="utf-8")
    other_tools = _index_map(other_ws, max_parsed_cache_entries=3)
    other_cache = _get_cache(other_tools["repo_map"])
    assert "other_fn" in other_tools["symbol_search"].invoke({})
    assert list(other_cache.keys()) == ["only_other.py"]
    assert "only_other.py" not in cache

    # 3. Concurrent scans with LRU eviction and file updates must not corrupt cache or snapshots
    conc_ws = tmp_path / "conc_lru_ws"
    for d in range(4):
        sub = conc_ws / f"p_{d}"
        sub.mkdir(parents=True)
        for j in range(4):
            (sub / f"m_{j}.py").write_text(
                f"def c_{d}_{j}() -> int:\n    return {d + j}\n",
                encoding="utf-8",
            )
    conc_tools = _index_map(conc_ws, max_parsed_cache_entries=6)
    conc_cache = _get_cache(conc_tools["repo_map"])

    def _worker(idx: int) -> str:
        sub_name = f"p_{idx % 4}"
        mod_file = conc_ws / sub_name / "m_0.py"
        if idx % 5 == 0:
            mod_file.write_text(
                f"def c_{idx % 4}_0() -> int:\n    return {idx}\n",
                encoding="utf-8",
            )
        rm = conc_tools["repo_map"].invoke({"path": sub_name})
        ss = conc_tools["symbol_search"].invoke({"path": sub_name, "query": f"c_{idx % 4}_"})
        assert "Repository Python Map" in rm
        assert f"c_{idx % 4}_0" in ss
        return ss

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_worker, range(24)))
    assert len(results) == 24
    assert len(conc_cache) <= 6

    # 4. Default cache limit (MAX_PARSED_CACHE_ENTRIES=2000) stays bounded over >2,000 narrowed-scope files
    bulk_ws = tmp_path / "bulk_default_cache_ws"
    bulk_tools = _index_map(bulk_ws)
    bulk_cache = _get_cache(bulk_tools["repo_map"])
    for d in range(25):
        sub = bulk_ws / f"d_{d:02d}"
        sub.mkdir(parents=True)
        for j in range(85):
            (sub / f"f_{j:02d}.py").write_text(f"X = {j}\n", encoding="utf-8")
        out = bulk_tools["repo_map"].invoke({"path": f"d_{d:02d}"})
        assert "Indexed Modules: 85" in out
        assert len(bulk_cache) <= MAX_PARSED_CACHE_ENTRIES
    assert len(bulk_cache) == MAX_PARSED_CACHE_ENTRIES


def _inspect_parsed_cache(tool: object):
    from collections import OrderedDict

    seen: set[int] = set()

    def _walk(obj: object) -> OrderedDict | None:
        if id(obj) in seen:
            return None
        seen.add(id(obj))
        func_obj = getattr(obj, "func", obj)
        closure = getattr(func_obj, "__closure__", None)
        code = getattr(func_obj, "__code__", None)
        if closure and code:
            for fname, cell in zip(code.co_freevars, closure):
                val = cell.cell_contents
                if fname == "parsed_cache" and isinstance(val, OrderedDict):
                    return val
                hit = _walk(val)
                if hit is not None:
                    return hit
        return None

    found = _walk(tool)
    assert found is not None
    return found


def test_parsed_cache_backward_mtime_refresh(tmp_path: Path, monkeypatch) -> None:
    import tools.repo_index as repo_index_mod

    ws = tmp_path / "backward_mtime_ws"
    ws.mkdir()
    mod_file = ws / "mod.py"
    mod_file.write_text("def sym_v1() -> int:\n    return 1\n", encoding="utf-8")
    st1 = mod_file.stat()
    future_ns = st1.st_mtime_ns + 60_000_000_000
    os.utime(mod_file, ns=(future_ns, future_ns))

    tools = _index_map(ws)
    cache = _inspect_parsed_cache(tools["repo_map"])
    out1 = tools["symbol_search"].invoke({"path": "mod.py"})
    assert "mod.py::sym_v1" in out1
    cached_v1 = cache["mod.py"]
    assert [s.name for s in cached_v1.raw_symbols] == ["sym_v1"]

    # Rewrite with new symbol and move mtime backward below cached_v1.mtime_ns
    mod_file.write_text("def sym_v2_refreshed() -> int:\n    return 2\n", encoding="utf-8")
    backward_ns = st1.st_mtime_ns + 10_000_000_000
    os.utime(mod_file, ns=(backward_ns, backward_ns))
    st2 = mod_file.stat()
    assert st2.st_mtime_ns < cached_v1.mtime_ns

    out2 = tools["symbol_search"].invoke({"path": "mod.py"})
    assert "mod.py::sym_v2_refreshed" in out2
    assert "sym_v1" not in out2
    cached_v2 = cache["mod.py"]
    assert cached_v2 is not cached_v1
    assert [s.name for s in cached_v2.raw_symbols] == ["sym_v2_refreshed"]
    assert cached_v2.mtime_ns == st2.st_mtime_ns
    assert cached_v2.size == st2.st_size

    # Subsequent scan must reuse cached_v2 without re-parsing
    parse_calls = 0
    orig_extract = repo_index_mod._extract_raw_file_ast

    def _counting_extract(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return orig_extract(*args, **kwargs)

    monkeypatch.setattr(repo_index_mod, "_extract_raw_file_ast", _counting_extract)
    out3 = tools["symbol_search"].invoke({"path": "mod.py"})
    assert "mod.py::sym_v2_refreshed" in out3
    assert parse_calls == 0


def test_parsed_cache_concurrent_stale_vs_new_insertion_race(tmp_path: Path, monkeypatch) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import tools.repo_index as repo_index_mod

    ws = tmp_path / "race_ws"
    ws.mkdir()
    race_file = ws / "race_mod.py"
    race_file.write_text("def race_v1() -> int:\n    return 1\n", encoding="utf-8")

    tools = _index_map(ws)
    cache = _inspect_parsed_cache(tools["repo_map"])

    # Sequence 1: Thread A finishes parsing v1 after Thread B writes & caches v2
    a_entered_parse = threading.Event()
    a_may_finish_parse = threading.Event()
    orig_extract = repo_index_mod._extract_raw_file_ast

    def _hooked_extract(source: str, rel_path: str, *args, **kwargs):
        res = orig_extract(source, rel_path, *args, **kwargs)
        if rel_path == "race_mod.py" and "race_v1" in source:
            a_entered_parse.set()
            assert a_may_finish_parse.wait(timeout=5.0)
        return res

    monkeypatch.setattr(repo_index_mod, "_extract_raw_file_ast", _hooked_extract)
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(tools["symbol_search"].invoke, {"path": "race_mod.py"})
        assert a_entered_parse.wait(timeout=5.0)

        race_file.write_text("def race_v2_live_content() -> int:\n    return 2\n", encoding="utf-8")
        out_b = tools["symbol_search"].invoke({"path": "race_mod.py"})
        assert "race_mod.py::race_v2_live_content" in out_b
        assert [s.name for s in cache["race_mod.py"].raw_symbols] == ["race_v2_live_content"]

        a_may_finish_parse.set()
        _out_a = fut_a.result(timeout=5.0)

    live_st = race_file.stat()
    assert [s.name for s in cache["race_mod.py"].raw_symbols] == ["race_v2_live_content"]
    assert cache["race_mod.py"].mtime_ns == live_st.st_mtime_ns
    assert cache["race_mod.py"].ctime_ns == live_st.st_ctime_ns
    assert cache["race_mod.py"].size == live_st.st_size
    monkeypatch.undo()

    # Sequence 2: Thread A checks post-parse stat for v2 BEFORE Thread B updates file to v3 & caches v3
    # (exercises reconciliation retry loop when `existing` changed between Thread A's post-stat & cache_lock).
    a_checked_post_stat = threading.Event()
    a_may_acquire_lock = threading.Event()
    orig_stat = Path.stat
    race_stat_calls = 0
    stat_call_lock = threading.Lock()

    def _hooked_stat(self: Path, *args, **kwargs):
        nonlocal race_stat_calls
        res = orig_stat(self, *args, **kwargs)
        if self.name == "race_mod.py" and threading.current_thread().name.startswith("ThreadPoolExecutor"):
            with stat_call_lock:
                race_stat_calls += 1
                idx = race_stat_calls
            # Call 1 = Thread A initial lookup stat; Call 2 = Thread A post-parse live stat
            if idx == 2:
                a_checked_post_stat.set()
                assert a_may_acquire_lock.wait(timeout=5.0)
        return res

    # Clear cache first so both Thread A and Thread B start from cache miss cleanly
    race_file.unlink()
    tools["repo_map"].invoke({})
    race_file.write_text("def race_v2_old() -> int:\n    return 20\n", encoding="utf-8")

    monkeypatch.setattr(Path, "stat", _hooked_stat)
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a2 = pool.submit(tools["symbol_search"].invoke, {"path": "race_mod.py"})
        assert a_checked_post_stat.wait(timeout=5.0)

        # On main thread, replace file with v3 (backward mtime_ns as well!) and cache v3
        v2_st = orig_stat(race_file)
        race_file.write_text("def race_v3_final_winner() -> int:\n    return 30\n", encoding="utf-8")
        older_v3_ns = v2_st.st_mtime_ns - 5_000_000_000
        os.utime(race_file, ns=(older_v3_ns, older_v3_ns))
        out_v3 = tools["symbol_search"].invoke({"path": "race_mod.py"})
        assert "race_mod.py::race_v3_final_winner" in out_v3

        a_may_acquire_lock.set()
        _out_a2 = fut_a2.result(timeout=5.0)

    monkeypatch.undo()
    final_st = race_file.stat()
    assert [s.name for s in cache["race_mod.py"].raw_symbols] == ["race_v3_final_winner"]
    assert cache["race_mod.py"].mtime_ns == final_st.st_mtime_ns
    assert cache["race_mod.py"].size == final_st.st_size
    assert "race_mod.py::race_v3_final_winner" in tools["symbol_search"].invoke({"path": "race_mod.py"})


def test_parsed_cache_file_modified_during_parse_not_cached(tmp_path: Path, monkeypatch) -> None:
    import tools.repo_index as repo_index_mod

    ws = tmp_path / "during_parse_ws"
    ws.mkdir()
    target = ws / "during.py"
    target.write_text("def cached_v0() -> int:\n    return 0\n", encoding="utf-8")

    tools = _index_map(ws)
    cache = _inspect_parsed_cache(tools["repo_map"])
    assert "during.py::cached_v0" in tools["symbol_search"].invoke({"path": "during.py"})
    assert "during.py" in cache

    # Advance file to v1 (larger size), then mutate again to v2 during v1's AST parse
    target.write_text("def transient_v1_being_parsed() -> int:\n    return 1\n", encoding="utf-8")
    orig_extract = repo_index_mod._extract_raw_file_ast

    def _mutate_during_parse(source: str, rel_path: str, *args, **kwargs):
        res = orig_extract(source, rel_path, *args, **kwargs)
        if rel_path == "during.py":
            target.write_text(
                "def recovered_v2_after_mid_parse_edit() -> int:\n    return 222\n",
                encoding="utf-8",
            )
        return res

    monkeypatch.setattr(repo_index_mod, "_extract_raw_file_ast", _mutate_during_parse)
    _mid_out = tools["symbol_search"].invoke({"path": "during.py"})
    # Neither stale cached_v0 nor stale transient_v1 may remain cached as current
    assert "during.py" not in cache

    monkeypatch.undo()
    recovered = tools["symbol_search"].invoke({"path": "during.py"})
    assert "during.py::recovered_v2_after_mid_parse_edit" in recovered
    assert [s.name for s in cache["during.py"].raw_symbols] == [
        "recovered_v2_after_mid_parse_edit"
    ]


def test_impact_analysis_explicit_paths_dependents_tests_conftest_and_non_python(tmp_path: Path) -> None:
    ws = tmp_path / "impact_explicit_ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir()

    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "core.py").write_text(
        "class Engine:\n    pass\n\ndef compute() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "service.py").write_text(
        "from pkg.core import compute\n\ndef run_service() -> int:\n    return compute()\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "cli.py").write_text(
        "from pkg.service import run_service\n\ndef main() -> int:\n    return run_service()\n",
        encoding="utf-8",
    )
    (ws / "tests" / "conftest.py").write_text(
        "import pytest\n\ndef helper_fixture():\n    return 1\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_service.py").write_text(
        "from pkg.service import run_service\n\ndef test_svc():\n    assert run_service() == 1\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_core_extra.py").write_text(
        "# Heuristic match by stem only; no direct import\ndef test_core_stub():\n    assert True\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_direct_edit.py").write_text(
        "def test_edited():\n    assert True\n",
        encoding="utf-8",
    )
    (ws / "config.yaml").write_text("mode: dev\n", encoding="utf-8")

    tools = _index_map(ws)
    out = tools["impact_analysis"].invoke(
        {
            "paths": ["pkg/core.py", "tests/test_direct_edit.py", "config.yaml"],
            "depth": 3,
        }
    )

    assert "Source: explicit paths" in out
    assert "pkg/service.py [confirmed_import; hop=1]" in out
    assert "pkg/cli.py [confirmed_import; hop=2]" in out
    assert "tests/test_service.py [confirmed_test_import; hop=2]" in out
    assert "tests/test_direct_edit.py [changed_test_file]" in out
    assert "tests/test_core_extra.py [heuristic_test_match]" in out
    assert "Supporting Test Context (fixtures/hooks; not an automatic test target):" in out
    assert "tests/conftest.py [supporting_context]" in out
    # conftest.py must never appear as a recommended test target
    assert "tests/conftest.py [changed_test_file]" not in out
    assert "tests/conftest.py [confirmed_test_import" not in out
    assert "tests/conftest.py [heuristic_test_match]" not in out
    assert "pkg/core.py:L1 pkg.core.Engine (class)" in out
    assert "pkg/core.py:L4 pkg.core.compute (function)" in out
    assert "Non-Python Changes Note:" in out
    assert "config.yaml" in out
    assert "advisory only; tests were not executed" in out


def test_impact_analysis_deleted_module_never_confirmed_and_reports_unresolved(tmp_path: Path) -> None:
    ws = tmp_path / "impact_deleted_ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "caller.py").write_text(
        "from pkg.removed import old_fn\n\ndef call() -> int:\n    return old_fn()\n",
        encoding="utf-8",
    )

    tools = _index_map(ws)
    out = tools["impact_analysis"].invoke({"paths": ["pkg/removed.py"]})

    assert "[confirmed_import" not in out
    assert "[confirmed_test_import" not in out
    assert "Deleted/Missing Module Leads (unconfirmed; absent from current repository index):" in out
    assert "pkg/removed.py [deleted_or_missing_python; explicit]" in out
    assert "pkg/caller.py [unresolved_or_heuristic] references missing module 'pkg.removed'" in out


def test_impact_analysis_git_status_dedup_rename_and_edge_cases(tmp_path: Path) -> None:
    import shutil
    import subprocess

    import pytest

    from tools.git import collect_workspace_git_changes

    if shutil.which("git") is None:
        pytest.skip("git binary not available")

    def _git(cwd: Path, *args: str) -> None:
        subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            check=True,
            capture_output=True,
            text=True,
        )

    # Non-git directory returns explicit error when paths=None
    nongit_ws = tmp_path / "nongit_ws"
    nongit_ws.mkdir()
    (nongit_ws / "a.py").write_text("x = 1\n", encoding="utf-8")
    nongit_tools = _index_map(nongit_ws)
    nongit_out = nongit_tools["impact_analysis"].invoke({})
    assert "Not a Git repository" in nongit_out
    assert "Pass explicit `paths`" in nongit_out

    # Clean git repository
    ws = tmp_path / "git_impact_ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "both.py").write_text("def val() -> int:\n    return 1\n", encoding="utf-8")
    (ws / "pkg" / "old_name.py").write_text("def renamed_fn() -> int:\n    return 2\n", encoding="utf-8")
    (ws / "pkg" / "to_delete.py").write_text("def gone() -> int:\n    return 3\n", encoding="utf-8")
    (ws / "tests" / "test_both.py").write_text(
        "from pkg.both import val\n\ndef test_v():\n    assert val() == 1\n",
        encoding="utf-8",
    )

    _git(ws, "init")
    _git(ws, "config", "core.autocrlf", "false")
    _git(ws, "config", "user.email", "test@example.com")
    _git(ws, "config", "user.name", "Test User")
    _git(ws, "add", ".")
    _git(ws, "commit", "-m", "initial")

    tools = _index_map(ws)
    clean_out = tools["impact_analysis"].invoke({})
    assert "No uncommitted Git changes found." in clean_out

    # 1. Both staged and unstaged modification to pkg/both.py (must deduplicate)
    (ws / "pkg" / "both.py").write_text("def val() -> int:\n    return 10\n", encoding="utf-8")
    _git(ws, "add", "pkg/both.py")
    (ws / "pkg" / "both.py").write_text("def val() -> int:\n    return 11\n", encoding="utf-8")

    # 2. Staged rename pkg/old_name.py -> pkg/new_name.py
    _git(ws, "mv", "pkg/old_name.py", "pkg/new_name.py")

    # 3. Deleted tracked file pkg/to_delete.py
    (ws / "pkg" / "to_delete.py").unlink()

    # 4. Untracked file pkg/fresh.py
    (ws / "pkg" / "fresh.py").write_text("def brand_new() -> int:\n    return 4\n", encoding="utf-8")

    is_repo, msg, changes, truncated = collect_workspace_git_changes(ws)
    assert is_repo is True
    assert msg is None
    assert truncated is False
    by_path = {c.path: c for c in changes}
    assert set(by_path.keys()) == {
        "pkg/both.py",
        "pkg/new_name.py",
        "pkg/to_delete.py",
        "pkg/fresh.py",
    }
    assert len([c for c in changes if c.path == "pkg/both.py"]) == 1
    assert set(by_path["pkg/both.py"].statuses) == {"staged:M", "unstaged:M"}
    assert by_path["pkg/new_name.py"].orig_path == "pkg/old_name.py"
    assert "staged:R" in by_path["pkg/new_name.py"].statuses
    assert "unstaged:D" in by_path["pkg/to_delete.py"].statuses
    assert "untracked" in by_path["pkg/fresh.py"].statuses

    dirty_out = tools["impact_analysis"].invoke({})
    assert "Git working-tree status (workspace-wide; distinct from current-turn /changes)" in dirty_out
    assert "pkg/both.py [existing_python; staged:M, unstaged:M]" in dirty_out
    assert "pkg/new_name.py [existing_python; staged:R; renamed from pkg/old_name.py]" in dirty_out
    assert "pkg/to_delete.py [deleted_or_missing_python; unstaged:D]" in dirty_out
    assert "pkg/fresh.py [existing_python; untracked]" in dirty_out
    assert "tests/test_both.py [confirmed_test_import; hop=1]" in dirty_out
    assert "pkg/new_name.py:L1 pkg.new_name.renamed_fn (function)" in dirty_out
    assert "Deleted/Missing Module Leads (unconfirmed; absent from current repository index):" in dirty_out


def test_impact_analysis_security_bounds_partial_scan_and_runtime_integration(tmp_path: Path) -> None:
    import CodingAgent
    from agent.recovery import canonicalize_tool_args
    from tools.repo_index import create_repo_intelligence_tools

    ws = tmp_path / "impact_sec_ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / ".venv").mkdir()
    (ws / ".env").write_text("SECRET=abc\n", encoding="utf-8")
    (ws / ".venv" / "x.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "pkg" / "a.py").write_text("def fn_a() -> int:\n    return 1\n", encoding="utf-8")
    (ws / "pkg" / "b.py").write_text("from pkg.a import fn_a\n", encoding="utf-8")
    (ws / "pkg" / "c.py").write_text("from pkg.a import fn_a\n", encoding="utf-8")

    tools = _index_map(ws)
    assert "Error [path_security]" in tools["impact_analysis"].invoke({"paths": ["../outside.py"]})
    assert "Error [path_security]" in tools["impact_analysis"].invoke({"paths": [".env"]})
    assert "Error [path_security]" in tools["impact_analysis"].invoke({"paths": [".venv/x.py"]})
    assert "Error [invalid_arguments]" in tools["impact_analysis"].invoke({"paths": ["pkg"]})
    assert "Error [invalid_arguments]" in tools["impact_analysis"].invoke({"paths": []})
    assert "Error [invalid_arguments]" in tools["impact_analysis"].invoke({"paths": ["pkg/a.py"], "depth": 0})
    assert "Error [invalid_arguments]" in tools["impact_analysis"].invoke({"paths": ["pkg/a.py"], "max_results": 0})

    # Partial scan honesty when max_index_files=1
    partial_tools = {
        t.name: t for t in create_repo_intelligence_tools(ws, max_index_files=1)
    }
    partial_out = partial_tools["impact_analysis"].invoke({"paths": ["pkg/a.py"]})
    assert "Partial Scan Warning:" in partial_out

    # Deterministic output truncation notice when max_output_chars is small
    capped_tools = {
        t.name: t for t in create_repo_intelligence_tools(ws, max_output_chars=260)
    }
    capped_out = capped_tools["impact_analysis"].invoke({"paths": ["pkg/a.py"]})
    assert "... [output truncated at " in capped_out

    # Runtime registration and canonicalization
    assert "impact_analysis" in CodingAgent.KNOWN_TOOL_NAMES
    assert "impact_analysis" not in CodingAgent.NEEDS_PERMISSION
    norm = canonicalize_tool_args("impact_analysis", {"paths": ["./pkg\\a.py", "pkg/b.py"]})
    assert norm["paths"] == ["pkg/a.py", "pkg/b.py"]


def test_impact_analysis_ambiguous_edges_not_promoted_to_confirmed(tmp_path: Path) -> None:
    ws = tmp_path / "impact_ambig_ws"
    (ws / "src" / "dup").mkdir(parents=True)
    (ws / "dup").mkdir()

    # Two competing source roots for `dup.mod` produce an "ambiguous" GraphEdge
    (ws / "src" / "dup" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "src" / "dup" / "mod.py").write_text("def fn() -> int:\n    return 1\n", encoding="utf-8")
    (ws / "dup" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "dup" / "mod.py").write_text("def fn() -> int:\n    return 2\n", encoding="utf-8")
    (ws / "consumer.py").write_text(
        "from dup.mod import fn\n\ndef use_fn() -> int:\n    return fn()\n",
        encoding="utf-8",
    )
    (ws / "downstream.py").write_text(
        "from consumer import use_fn\n\ndef call() -> int:\n    return use_fn()\n",
        encoding="utf-8",
    )

    tools = _index_map(ws)
    out = tools["impact_analysis"].invoke({"paths": ["src/dup/mod.py"], "depth": 3})

    assert "consumer.py [confirmed_import" not in out
    assert "downstream.py [confirmed_import" not in out
    assert "Ambiguous Dependent Modules (unconfirmed)" in out
    assert "consumer.py [ambiguous_import; hop=1]" in out
    assert "downstream.py [ambiguous_import; hop=2]" in out


def test_impact_analysis_deleted_module_filters_local_and_separates_ambiguous(tmp_path: Path) -> None:
    ws = tmp_path / "impact_del_class_ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "dup").mkdir()
    (ws / "src" / "dup").mkdir(parents=True)

    # Single-root pkg: `from pkg import missing_only` resolves locally to pkg/__init__.py ("local")
    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "local_user.py").write_text("from pkg import missing_only\n", encoding="utf-8")
    # Genuinely unresolved import
    (ws / "unres_user.py").write_text("from pkg.missing_only import gone\n", encoding="utf-8")

    # Two-root dup: `from dup import helper` is "ambiguous" between dup/__init__.py and src/dup/__init__.py
    (ws / "dup" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "src" / "dup" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "src" / "dup" / "helper.py").write_text("def h() -> int:\n    return 1\n", encoding="utf-8")
    (ws / "ambig_user.py").write_text("from dup import helper\n", encoding="utf-8")

    tools = _index_map(ws)
    out = tools["impact_analysis"].invoke(
        {"paths": ["pkg/missing_only.py", "dup/helper.py"]}
    )

    assert "[confirmed_import" not in out
    assert "local_user.py [unresolved_or_heuristic]" not in out
    assert "local_user.py [ambiguous_or_heuristic]" not in out
    assert "unres_user.py [unresolved_or_heuristic] references missing module 'pkg.missing_only'" in out
    assert "ambig_user.py [ambiguous_or_heuristic] may reference missing module 'dup.helper'" in out


def test_impact_analysis_shared_max_results_budget(tmp_path: Path) -> None:
    ws = tmp_path / "impact_budget_ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir()

    (ws / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "pkg" / "a.py").write_text(
        "def f1(): pass\ndef f2(): pass\ndef f3(): pass\n",
        encoding="utf-8",
    )
    (ws / "pkg" / "b.py").write_text("from pkg.a import f1\n", encoding="utf-8")
    (ws / "pkg" / "c.py").write_text("from pkg.a import f2\n", encoding="utf-8")
    (ws / "tests" / "test_a.py").write_text("from pkg.a import f1\ndef test_1(): pass\n", encoding="utf-8")

    tools = _index_map(ws)
    out = tools["impact_analysis"].invoke({"paths": ["pkg/a.py", "pkg/b.py"], "max_results": 3})

    assert "Changed Files:" in out
    assert "Confirmed Dependent Modules" in out
    assert "Affected File Symbols" in out
    assert "Recommended Test Targets" in out
    assert "Result Budget Notice: total results truncated (" in out
    assert "shared max_results=3 budget exhausted)." in out

    item_lines = [
        ln
        for ln in out.splitlines()
        if ln.startswith("  - ")
        and "(none identified" not in ln
        and "No static import edges" not in ln
    ]
    assert len(item_lines) == 3


def test_impact_analysis_input_cap_honesty_exact_vs_exceeded(tmp_path: Path, monkeypatch) -> None:
    import tools.repo_index as repo_index_mod
    from tools.git import WorkspaceGitChange
    from tools.repo_index import DEFAULT_MAX_RESULTS

    ws = tmp_path / "impact_cap_honesty_ws"
    ws.mkdir()
    all_paths: list[str] = []
    for i in range(DEFAULT_MAX_RESULTS + 1):
        name = f"m_{i:03d}.py"
        (ws / name).write_text(f"X_{i} = {i}\n", encoding="utf-8")
        all_paths.append(name)

    tools = _index_map(ws)

    # 1. Explicit paths at exact DEFAULT_MAX_RESULTS limit must NOT report truncation
    exact_explicit_out = tools["impact_analysis"].invoke(
        {"paths": all_paths[:DEFAULT_MAX_RESULTS]}
    )
    assert f"Input paths capped at {DEFAULT_MAX_RESULTS}" not in exact_explicit_out
    assert "Scan: complete" in exact_explicit_out

    # 2. Git-status records at exact DEFAULT_MAX_RESULTS limit must NOT report truncation
    exact_git_changes = [
        WorkspaceGitChange(path=p, statuses=("unstaged:M",), unstaged=True)
        for p in all_paths[:DEFAULT_MAX_RESULTS]
    ]
    monkeypatch.setattr(
        repo_index_mod,
        "collect_workspace_git_changes",
        lambda _wd: (True, None, exact_git_changes, False),
    )
    exact_git_out = tools["impact_analysis"].invoke({})
    assert f"Input paths capped at {DEFAULT_MAX_RESULTS}" not in exact_git_out
    assert "Scan: complete" in exact_git_out

    # 3. More than DEFAULT_MAX_RESULTS Git-status records MUST report input-cap truncation
    over_git_changes = [
        WorkspaceGitChange(path=p, statuses=("unstaged:M",), unstaged=True)
        for p in all_paths
    ]
    monkeypatch.setattr(
        repo_index_mod,
        "collect_workspace_git_changes",
        lambda _wd: (True, None, over_git_changes, False),
    )
    over_git_out = tools["impact_analysis"].invoke({})
    assert f"Input paths capped at {DEFAULT_MAX_RESULTS}" in over_git_out
    assert "Scan: partial (" in over_git_out


def test_repo_map_relevance_prioritization_and_deterministic_ties(tmp_path: Path) -> None:
    ws = tmp_path / "repo_map_prio_ws"
    (ws / "aaa_leaves").mkdir(parents=True)
    (ws / "zzz_core").mkdir(parents=True)

    # 130 alphabetical leaf modules (> DEFAULT_MAX_MODULES_OUTPUT = 120)
    for i in range(130):
        (ws / "aaa_leaves" / f"leaf_{i:03d}.py").write_text(f"VAL_{i} = {i}\n", encoding="utf-8")

    # Structurally important late-alphabet package + entry point + high-in-degree core
    (ws / "zzz_core" / "__init__.py").write_text(
        "from .hub import run_hub\n", encoding="utf-8"
    )
    (ws / "zzz_core" / "hub.py").write_text(
        "def run_hub() -> int:\n    return 1\n", encoding="utf-8"
    )
    for j in range(5):
        (ws / "zzz_core" / f"caller_{j}.py").write_text(
            "from zzz_core.hub import run_hub\n", encoding="utf-8"
        )
    (ws / "zzz_core" / "main.py").write_text(
        "from zzz_core.hub import run_hub\n", encoding="utf-8"
    )

    tools = _index_map(ws)
    out = tools["repo_map"].invoke({"max_modules": 15})

    assert "ordered by structural relevance" in out
    assert "prioritized by relevance" in out
    assert "zzz_core/hub.py" in out
    assert "zzz_core/__init__.py" in out
    assert "zzz_core/main.py" in out
    # Equal-score alphabetical leaf tie-breaking: leaf_000 appears before leaf_129
    assert "aaa_leaves/leaf_000.py" in out
    assert "aaa_leaves/leaf_129.py" not in out

    # Non-truncated repo_map preserves exact alphabetical listing without relevance note
    small_ws = tmp_path / "repo_map_small_ws"
    small_ws.mkdir()
    (small_ws / "b.py").write_text("x = 1\n", encoding="utf-8")
    (small_ws / "a.py").write_text("import b\n", encoding="utf-8")
    small_tools = _index_map(small_ws)
    small_out = small_tools["repo_map"].invoke({"max_modules": 10})
    assert "ordered by structural relevance" not in small_out
    assert small_out.index("a.py") < small_out.index("b.py")
