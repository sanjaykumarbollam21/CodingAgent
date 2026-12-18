from __future__ import annotations

import os
from pathlib import Path

from tools.repo_index import (
    DEFAULT_MAX_OUTPUT_CHARS,
    MAX_GRAPH_EDGES_INDEX_LIMIT,
    MAX_INDEX_SYMBOLS,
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
