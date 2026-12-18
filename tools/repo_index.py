from __future__ import annotations

import ast
import os
import re
import sys
import time
import tomllib
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from langchain.tools import tool

from agent.approval_preview import default_redact_text
from tools.analysis import _extract_pkg_name
from tools.filesystem import (
    DEFAULT_IGNORED_DIRS,
    DEFAULT_MAX_FILE_BYTES,
    PathSecurityError,
    _iter_safe_workspace_entries,
    _read_text_safely,
    _to_rel_posix,
    is_protected_dotenv_path,
    resolve_workspace_path,
)

DEFAULT_MAX_INDEX_FILES = 600
MAX_INDEX_FILES_LIMIT = 2000
DEFAULT_MAX_GRAPH_NODES = 600
DEFAULT_MAX_GRAPH_EDGES = 3000
MAX_GRAPH_EDGES_INDEX_LIMIT = 10000
DEFAULT_MAX_TRAVERSAL_DEPTH = 4
DEFAULT_MAX_RESULTS = 200
DEFAULT_MAX_MODULES_OUTPUT = 120
MAX_MODULES_OUTPUT_LIMIT = 500
DEFAULT_GRAPH_MAX_EDGES = 150
MAX_GRAPH_EDGES_LIMIT = 500
DEFAULT_MAX_OUTPUT_CHARS = 16000
DEFAULT_SCAN_DEADLINE_SECONDS = 10.0
_MANIFEST_MAX_BYTES = 64 * 1024

ImportClassification = Literal[
    "local",
    "stdlib",
    "external",
    "unresolved",
    "unresolved_relative_escape",
    "ambiguous",
]

GraphDirection = Literal["both", "imports", "imported_by"]

_VALID_DIRECTIONS: frozenset[str] = frozenset({"both", "imports", "imported_by"})

_IMPORT_TO_DIST_ALIASES: dict[str, str] = {
    "dotenv": "python-dotenv",
    "yaml": "pyyaml",
    "pil": "pillow",
    "cv2": "opencv-python",
    "bs4": "beautifulsoup4",
    "sklearn": "scikit-learn",
    "google": "langchain-google-genai",
    "tavily": "langchain-tavily",
}


@dataclass(frozen=True)
class ImportRecord:
    """Single static import statement entry extracted from Python AST."""

    source_path: str
    source_module: str
    lineno: int
    form: Literal["import", "from"]
    level: int
    module: str
    name: str
    alias: str | None
    classification: ImportClassification
    resolved_targets: tuple[str, ...] = ()
    candidate_modules: tuple[str, ...] = ()
    external_declared: bool | None = None
    detail: str = ""


@dataclass(frozen=True)
class ModuleRecord:
    """Indexed Python source or stub module inside the validated workspace."""

    rel_path: str
    module_name: str
    package_name: str
    source_root: str
    is_package: bool
    package_kind: Literal["regular", "namespace", "root_module", "non_package"]
    imports: tuple[ImportRecord, ...] = ()
    parse_error: str | None = None


@dataclass(frozen=True)
class GraphEdge:
    """Directed dependency edge between two indexed workspace Python files."""

    source: str
    target: str
    classification: Literal["local", "ambiguous"]
    detail: str = ""


@dataclass(frozen=True)
class RepoIndexSnapshot:
    """Bounded, immutable snapshot of indexed Python modules and import relationships."""

    search_root_rel: str
    source_roots: tuple[str, ...]
    modules_by_path: dict[str, ModuleRecord]
    module_to_paths: dict[str, tuple[str, ...]]
    regular_packages: frozenset[str]
    namespace_packages: dict[str, tuple[str, ...]]
    edges: tuple[GraphEdge, ...]
    forward_adj: dict[str, tuple[GraphEdge, ...]]
    reverse_adj: dict[str, tuple[GraphEdge, ...]]
    cycles: tuple[tuple[str, ...], ...]
    declared_deps: frozenset[str]
    has_manifests: bool
    total_discovered_candidates: int
    files_truncated: bool
    edges_truncated: bool
    deadline_reached: bool
    skipped_unreadable: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _ParsedRawFile:
    """Cached raw AST import tuples before cross-file resolution."""

    rel_path: str
    mtime_ns: int
    ctime_ns: int
    size: int
    raw_imports: tuple[tuple[int, Literal["import", "from"], int, str, str, str | None], ...]
    parse_error: str | None


def _format_unresolved_import(rec: ImportRecord) -> str:
    prefix = "." * rec.level
    if rec.module and rec.name:
        return f"{prefix}{rec.module}.{rec.name}"
    return f"{prefix}{rec.module or rec.name}"


def _apply_redaction(
    text: str,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Apply default credential redaction plus any caller-provided secret redactor."""
    redacted = default_redact_text(text)
    if redact_fn is not None:
        redacted = redact_fn(redacted)
    return redacted


def _bound_output(text: str, max_chars: int, *, notice: str | None = None) -> str:
    """Deterministically cap tool output within max_chars."""
    if max_chars < 1:
        return ""
    if len(text) <= max_chars:
        return text
    suffix = notice if notice is not None else f"\n... [output truncated at {max_chars} chars]"
    if len(suffix) >= max_chars:
        return text[:max_chars]
    budget = max_chars - len(suffix)
    return text[:budget].rstrip() + suffix


def _validate_int_param(
    value: Any,
    name: str,
    *,
    min_value: int,
    max_value: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Error [invalid_arguments]: {name} must be an integer.")
    if value < min_value or value > max_value:
        raise ValueError(
            f"Error [invalid_arguments]: {name} must be between {min_value} and {max_value}."
        )
    return value


def _read_declared_dependencies(
    search_root: Path,
    resolved_workdir: Path,
) -> tuple[frozenset[str], bool]:
    """Read declared Python package dependencies from safe workspace manifests."""
    deps: set[str] = set()
    found_manifest = False

    candidates = [
        search_root / "pyproject.toml",
        search_root / "requirements.txt",
        search_root / "requirements-dev.txt",
    ]
    if search_root != resolved_workdir:
        candidates.extend(
            [
                resolved_workdir / "pyproject.toml",
                resolved_workdir / "requirements.txt",
                resolved_workdir / "requirements-dev.txt",
            ]
        )

    seen_paths: set[Path] = set()
    for mpath in candidates:
        resolved_m = mpath.resolve(strict=False)
        if resolved_m in seen_paths or not resolved_m.is_file():
            continue
        seen_paths.add(resolved_m)
        if not resolved_m.is_relative_to(resolved_workdir):
            continue
        if is_protected_dotenv_path(resolved_m, resolved_workdir):
            continue
        rel = _to_rel_posix(resolved_m, resolved_workdir)
        try:
            text = _read_text_safely(resolved_m, rel, resolved_workdir, _MANIFEST_MAX_BYTES)
        except (ValueError, OSError):
            continue

        found_manifest = True
        lname = resolved_m.name.lower()
        if lname.startswith("requirements") and lname.endswith(".txt"):
            for line in text.splitlines():
                pkg = _extract_pkg_name(line)
                if pkg:
                    deps.add(pkg)
        elif lname == "pyproject.toml":
            try:
                data = tomllib.loads(text)
            except tomllib.TOMLDecodeError:
                continue
            project = data.get("project")
            if isinstance(project, dict):
                for item in project.get("dependencies") or []:
                    if isinstance(item, str):
                        pkg = _extract_pkg_name(item)
                        if pkg:
                            deps.add(pkg)
                opt = project.get("optional-dependencies") or {}
                if isinstance(opt, dict):
                    for group_items in opt.values():
                        if isinstance(group_items, list):
                            for item in group_items:
                                if isinstance(item, str):
                                    pkg = _extract_pkg_name(item)
                                    if pkg:
                                        deps.add(pkg)
            tool_sec = data.get("tool")
            if isinstance(tool_sec, dict) and "pytest" in tool_sec:
                deps.add("pytest")

    return frozenset(deps), found_manifest


def _is_dependency_declared(top_pkg: str, declared_deps: frozenset[str]) -> bool:
    norm = top_pkg.strip().lower().replace("_", "-")
    if norm in declared_deps:
        return True
    alias = _IMPORT_TO_DIST_ALIASES.get(top_pkg.strip().lower())
    return bool(alias and alias in declared_deps)


def _detect_source_roots(
    resolved_workdir: Path,
    py_candidates: list[Path],
    ignored_dirs: frozenset[str],
) -> tuple[Path, ...]:
    """Identify Python source roots for the workspace (supporting flat and src/ layouts)."""
    roots: list[Path] = []
    src_dir = (resolved_workdir / "src").resolve(strict=False)
    src_is_regular_pkg = (
        (src_dir / "__init__.py").is_file() or (src_dir / "__init__.pyi").is_file()
    )
    if src_dir.is_dir() and src_dir.is_relative_to(resolved_workdir) and not src_is_regular_pkg:
        has_src_files = any(
            f.resolve(strict=False).is_relative_to(src_dir)
            for f in py_candidates
        )
        if not has_src_files:
            for kind, entry in _iter_safe_workspace_entries(src_dir, resolved_workdir, ignored_dirs):
                if kind == "file" and entry.suffix.lower() in {".py", ".pyi"}:
                    has_src_files = True
                    break
        if has_src_files:
            roots.append(src_dir)
    roots.append(resolved_workdir)
    return tuple(roots)


def _classify_module_location(
    fpath: Path,
    source_roots: tuple[Path, ...],
    resolved_workdir: Path,
) -> tuple[str, str, str, bool, Literal["regular", "namespace", "root_module", "non_package"]]:
    """Map a workspace Python file to module_name, package_name, and package_kind."""
    chosen_root = source_roots[-1]
    for candidate_root in source_roots:
        if fpath.is_relative_to(candidate_root):
            chosen_root = candidate_root
            break

    source_root_rel = _to_rel_posix(chosen_root, resolved_workdir)
    rel_under_root = fpath.relative_to(chosen_root)
    parts = rel_under_root.parts
    filename = parts[-1]
    dir_parts = parts[:-1]
    is_pkg_init = filename in {"__init__.py", "__init__.pyi"}
    stem = fpath.stem

    valid_pkg_chain = bool(dir_parts) and all(part.isidentifier() for part in dir_parts)
    if not dir_parts:
        # Top-level module directly under source root
        return stem, "", source_root_rel, False, "root_module"

    if not valid_pkg_chain:
        # Non-package directory (e.g. hyphenated/numbered script folders): do not fabricate package path.
        return stem, "", source_root_rel, False, "non_package"

    # Classify this directory directly so a regular subpackage nested inside a
    # PEP 420 namespace ancestor remains a regular package.
    parent_dir = fpath.parent
    dir_is_regular = (
        (parent_dir / "__init__.py").is_file() or (parent_dir / "__init__.pyi").is_file()
    )

    pkg_dotted = ".".join(dir_parts)
    pkg_kind: Literal["regular", "namespace"] = "regular" if dir_is_regular else "namespace"
    if is_pkg_init:
        return pkg_dotted, pkg_dotted, source_root_rel, True, pkg_kind

    if stem.isidentifier():
        return f"{pkg_dotted}.{stem}", pkg_dotted, source_root_rel, False, pkg_kind
    return stem, pkg_dotted, source_root_rel, False, pkg_kind


def _extract_raw_imports_from_source(
    source: str,
    rel_path: str,
) -> tuple[tuple[tuple[int, Literal["import", "from"], int, str, str, str | None], ...], str | None]:
    """Parse Python AST safely without executing code and extract import statements."""
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        loc = f"L{exc.lineno}" if exc.lineno else "unknown location"
        return (), f"SyntaxError at {loc}: {exc.msg}"
    except RecursionError:
        return (), "RecursionError: AST nesting depth exceeded Python limit"

    extracted: list[tuple[int, Literal["import", "from"], int, str, str, str | None]] = []
    try:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    extracted.append(
                        (node.lineno, "import", 0, alias.name, "", alias.asname)
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for alias in node.names:
                    extracted.append(
                        (node.lineno, "from", int(node.level or 0), mod, alias.name, alias.asname)
                    )
    except RecursionError:
        return (), "RecursionError: AST walk depth exceeded Python limit"

    extracted.sort(key=lambda item: (item[0], item[1], item[3], item[4]))
    return tuple(extracted), None


def _compute_tarjan_cycles(
    nodes: list[str],
    forward_adj: dict[str, tuple[GraphEdge, ...]],
) -> tuple[tuple[str, ...], ...]:
    """Iterative Tarjan SCC algorithm returning deterministic multi-node or self-loop cycles."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[tuple[str, ...]] = []

    adj_targets: dict[str, tuple[str, ...]] = {
        u: tuple(sorted({e.target for e in forward_adj.get(u, ())}))
        for u in nodes
    }

    for start in sorted(nodes):
        if start in indices:
            continue

        call_stack: list[tuple[str, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, edge_idx = call_stack[-1]
            neighbors = adj_targets.get(v, ())
            if edge_idx < len(neighbors):
                call_stack[-1] = (v, edge_idx + 1)
                w = neighbors[edge_idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]

                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.discard(w)
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) > 1 or (len(comp) == 1 and comp[0] in adj_targets.get(comp[0], ())):
                        sccs.append(tuple(sorted(comp)))

    sccs.sort(key=lambda c: c[0])
    return tuple(sccs)


def create_repo_intelligence_tools(
    workdir: Path,
    *,
    redact_fn: Callable[[str], str] | None = None,
    max_index_files: int = DEFAULT_MAX_INDEX_FILES,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_graph_nodes: int = DEFAULT_MAX_GRAPH_NODES,
    max_graph_edges: int = DEFAULT_MAX_GRAPH_EDGES,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    scan_deadline_seconds: float = DEFAULT_SCAN_DEADLINE_SECONDS,
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
) -> list[Any]:
    """Create strictly read-only, static cross-file Python repository intelligence tools."""
    resolved_workdir = workdir.resolve()
    eff_file_cap = max(1, min(int(max_index_files), MAX_INDEX_FILES_LIMIT))
    eff_bytes_cap = max(128, int(max_file_bytes))
    eff_node_cap = max(1, min(int(max_graph_nodes), MAX_INDEX_FILES_LIMIT))
    eff_edge_cap = max(1, min(int(max_graph_edges), MAX_GRAPH_EDGES_INDEX_LIMIT))
    eff_output_cap = max(300, min(int(max_output_chars), DEFAULT_MAX_OUTPUT_CHARS))
    eff_deadline = max(0.0, float(scan_deadline_seconds))

    # Closure-scoped in-memory parse cache keyed strictly by canonical rel_path and validated stat metadata.
    parsed_cache: dict[str, _ParsedRawFile] = {}

    def _format_error_text(raw_msg: str) -> str:
        return _bound_output(_apply_redaction(raw_msg, redact_fn), eff_output_cap)

    def _safe_error(exc: BaseException, category: str = "internal_error") -> str:
        msg = str(exc).strip()
        if msg.startswith("Error ["):
            return _format_error_text(msg)
        if msg.startswith("Error:"):
            return _format_error_text(f"Error [{category}]: {msg[len('Error:'):].strip()}")
        return _format_error_text(f"Error [{category}]: {msg or type(exc).__name__}")

    def _build_index(search_root: Path) -> RepoIndexSnapshot:
        started = time.monotonic()
        search_root_rel = _to_rel_posix(search_root, resolved_workdir)

        py_candidates: list[Path] = []
        files_truncated = False
        deadline_reached = False

        for kind, entry in _iter_safe_workspace_entries(search_root, resolved_workdir, ignored_dirs):
            if (time.monotonic() - started) > eff_deadline:
                deadline_reached = True
                break
            if kind != "file":
                continue
            if entry.suffix.lower() not in {".py", ".pyi"}:
                continue
            if len(py_candidates) >= eff_file_cap:
                files_truncated = True
                break
            py_candidates.append(entry)

        total_discovered = len(py_candidates)
        if len(py_candidates) > eff_node_cap:
            py_candidates = py_candidates[:eff_node_cap]
            files_truncated = True

        source_roots = _detect_source_roots(resolved_workdir, py_candidates, ignored_dirs)
        source_root_rels = tuple(_to_rel_posix(sr, resolved_workdir) for sr in source_roots)
        declared_deps, has_manifests = _read_declared_dependencies(search_root, resolved_workdir)

        skipped_unreadable: list[tuple[str, str]] = []
        preliminary_modules: dict[str, tuple[str, str, str, bool, Literal["regular", "namespace", "root_module", "non_package"], _ParsedRawFile]] = {}

        for fpath in py_candidates:
            if (time.monotonic() - started) > eff_deadline:
                deadline_reached = True
                break

            rel_path = _to_rel_posix(fpath, resolved_workdir)
            try:
                st = fpath.stat()
            except OSError as exc:
                skipped_unreadable.append((rel_path, f"unreadable ({type(exc).__name__})"))
                parsed_cache.pop(rel_path, None)
                continue

            if st.st_size > eff_bytes_cap:
                skipped_unreadable.append((rel_path, f"oversized (>{eff_bytes_cap} bytes)"))
                parsed_cache.pop(rel_path, None)
                continue

            cached = parsed_cache.get(rel_path)
            if (
                cached is not None
                and cached.mtime_ns == st.st_mtime_ns
                and cached.ctime_ns == st.st_ctime_ns
                and cached.size == st.st_size
            ):
                parsed = cached
            else:
                try:
                    source = _read_text_safely(fpath, rel_path, resolved_workdir, eff_bytes_cap)
                except (PathSecurityError, FileNotFoundError, IsADirectoryError, ValueError, OSError) as exc:
                    reason = "binary_or_encoding_error" if isinstance(exc, ValueError) else type(exc).__name__
                    skipped_unreadable.append((rel_path, reason))
                    parsed_cache.pop(rel_path, None)
                    continue

                raw_imps, parse_err = _extract_raw_imports_from_source(source, rel_path)
                parsed = _ParsedRawFile(
                    rel_path=rel_path,
                    mtime_ns=st.st_mtime_ns,
                    ctime_ns=st.st_ctime_ns,
                    size=st.st_size,
                    raw_imports=raw_imps,
                    parse_error=parse_err,
                )
                parsed_cache[rel_path] = parsed

            mod_name, pkg_name, sr_rel, is_pkg, pkg_kind = _classify_module_location(
                fpath, source_roots, resolved_workdir
            )
            preliminary_modules[rel_path] = (mod_name, pkg_name, sr_rel, is_pkg, pkg_kind, parsed)

        # Prune stale cache entries belonging to deleted files under search_root
        prefix = "" if search_root_rel == "." else f"{search_root_rel}/"
        live_set = set(preliminary_modules)
        for stale_key in list(parsed_cache):
            in_scope = True if not prefix else stale_key.startswith(prefix)
            if in_scope and stale_key not in live_set:
                parsed_cache.pop(stale_key, None)

        # Build module name lookup preferring .py over .pyi for duplicate same-stem stub+source pairs
        mod_paths_mut: dict[str, list[str]] = {}
        reg_pkgs: set[str] = set()
        ns_pkgs_mut: dict[str, set[str]] = {}

        for rel_path in sorted(preliminary_modules):
            mod_name, pkg_name, _sr_rel, is_pkg, pkg_kind, _parsed = preliminary_modules[rel_path]
            if pkg_kind != "non_package":
                mod_paths_mut.setdefault(mod_name, []).append(rel_path)
            if is_pkg and pkg_kind == "regular":
                reg_pkgs.add(pkg_name)

        for rel_path in sorted(preliminary_modules):
            _mod_name, pkg_name, _sr_rel, _is_pkg, _pkg_kind, _parsed = preliminary_modules[rel_path]
            if pkg_name:
                parts = pkg_name.split(".")
                for i in range(1, len(parts) + 1):
                    ancestor = ".".join(parts[:i])
                    if ancestor not in reg_pkgs:
                        ns_pkgs_mut.setdefault(ancestor, set()).add(rel_path)

        module_to_paths: dict[str, tuple[str, ...]] = {}
        for mod_name, paths in mod_paths_mut.items():
            # If a single module has only foo.py + foo.pyi in same directory, treat foo.py as primary
            py_only = [p for p in paths if p.endswith(".py")]
            if len(py_only) == 1 and len(paths) == 2 and Path(paths[0]).with_suffix("") == Path(paths[1]).with_suffix(""):
                module_to_paths[mod_name] = (py_only[0],)
            else:
                module_to_paths[mod_name] = tuple(sorted(paths))

        namespace_packages: dict[str, tuple[str, ...]] = {
            k: tuple(sorted(v))
            for k, v in ns_pkgs_mut.items()
            if k not in reg_pkgs
        }
        local_top_names: set[str] = {
            m.split(".", 1)[0]
            for m in (*module_to_paths, *reg_pkgs, *namespace_packages)
            if m
        }

        def _resolve_module_targets(dotted: str) -> tuple[ImportClassification, tuple[str, ...], str]:
            """Resolve a candidate dotted module name against indexed local modules and namespace pkgs."""
            exact = module_to_paths.get(dotted)
            if exact:
                if len(exact) == 1:
                    return "local", exact, ""
                return "ambiguous", exact, "duplicate_module_name"
            ns_hits = namespace_packages.get(dotted)
            if ns_hits:
                return "local", ns_hits[:8], "namespace_package"
            return "unresolved", (), ""

        def _classify_external_or_unresolved(dotted: str) -> tuple[ImportClassification, bool | None, str]:
            top = dotted.split(".", 1)[0]
            if top in sys.stdlib_module_names:
                return "stdlib", None, ""
            if top in local_top_names:
                return "unresolved", None, "missing_local_module"
            declared = _is_dependency_declared(top, declared_deps) if has_manifests else None
            if has_manifests and not declared:
                return "external", False, "undeclared_external"
            return "external", declared, ("declared_external" if declared else "")

        modules_by_path: dict[str, ModuleRecord] = {}
        raw_edge_map: dict[tuple[str, str], tuple[Literal["local", "ambiguous"], str]] = {}
        edges_truncated = False

        for rel_path in sorted(preliminary_modules):
            mod_name, pkg_name, sr_rel, is_pkg, pkg_kind, parsed = preliminary_modules[rel_path]
            pkg_parts = tuple(pkg_name.split(".")) if pkg_name else ()
            resolved_imports: list[ImportRecord] = []

            for lineno, form, level, raw_mod, raw_name, alias in parsed.raw_imports:
                if form == "import":
                    cls, targets, detail = _resolve_module_targets(raw_mod)
                    ext_decl: bool | None = None
                    cand_mods = (raw_mod,) if targets else ()
                    if cls == "unresolved":
                        cls, ext_decl, detail = _classify_external_or_unresolved(raw_mod)
                    resolved_imports.append(
                        ImportRecord(
                            source_path=rel_path,
                            source_module=mod_name,
                            lineno=lineno,
                            form="import",
                            level=0,
                            module=raw_mod,
                            name="",
                            alias=alias,
                            classification=cls,
                            resolved_targets=targets,
                            candidate_modules=cand_mods,
                            external_declared=ext_decl,
                            detail=detail,
                        )
                    )
                else:
                    # `ast.ImportFrom`
                    if level > 0:
                        if (level - 1) >= len(pkg_parts):
                            resolved_imports.append(
                                ImportRecord(
                                    source_path=rel_path,
                                    source_module=mod_name,
                                    lineno=lineno,
                                    form="from",
                                    level=level,
                                    module=raw_mod,
                                    name=raw_name,
                                    alias=alias,
                                    classification="unresolved_relative_escape",
                                    detail="relative_import_beyond_package_root",
                                )
                            )
                            continue
                        base_parts = pkg_parts[: len(pkg_parts) - (level - 1)]
                        mod_parts = tuple(raw_mod.split(".")) if raw_mod else ()
                        base_dotted = ".".join((*base_parts, *mod_parts))
                        is_relative = True
                    else:
                        base_dotted = raw_mod
                        is_relative = False

                    if raw_name == "*":
                        cls, targets, detail = _resolve_module_targets(base_dotted)
                        ext_decl = None
                        if cls == "unresolved" and not is_relative:
                            cls, ext_decl, detail = _classify_external_or_unresolved(base_dotted)
                        resolved_imports.append(
                            ImportRecord(
                                source_path=rel_path,
                                source_module=mod_name,
                                lineno=lineno,
                                form="from",
                                level=level,
                                module=raw_mod,
                                name="*",
                                alias=None,
                                classification=cls,
                                resolved_targets=targets,
                                candidate_modules=(base_dotted,) if targets else (),
                                external_declared=ext_decl,
                                detail=detail or "star_import",
                            )
                        )
                        continue

                    # Candidate 1: `base_dotted.raw_name` as submodule/subpackage
                    sub_dotted = f"{base_dotted}.{raw_name}" if base_dotted else raw_name
                    sub_cls, sub_targets, sub_detail = _resolve_module_targets(sub_dotted)
                    # Candidate 2: `base_dotted` as a module or package __init__
                    base_cls, base_targets, base_detail = (
                        _resolve_module_targets(base_dotted) if base_dotted else ("unresolved", (), "")
                    )

                    base_is_reg_pkg = base_dotted in reg_pkgs
                    # Package initializers must never receive a self-loop edge solely because
                    # the __init__.py file is also a candidate symbol-export location.
                    non_self_base_targets = tuple(t for t in base_targets if t != rel_path)
                    base_targets_self_only = bool(base_targets) and not non_self_base_targets

                    if sub_targets and base_targets and base_is_reg_pkg:
                        if base_targets_self_only:
                            # `pkg/__init__.py` importing `from . import helper` resolves directly to submodule.
                            cls = sub_cls
                            targets = sub_targets
                            cand_mods = (sub_dotted,)
                            detail = sub_detail
                            ext_decl = None
                        elif is_pkg and is_relative:
                            # Nested package initializer (e.g. `pkg/sub/__init__.py`: `from .. import helper`):
                            # preserve ambiguity metadata and sibling submodule edge without fabricating a parent-init edge.
                            cls = "ambiguous"
                            targets = sub_targets
                            cand_mods = (sub_dotted, base_dotted)
                            detail = "submodule_or_package_init_symbol"
                            ext_decl = None
                        else:
                            # Both submodule `pkg/Item.py` AND `pkg/__init__.py` exist -> explicitly ambiguous.
                            combined = tuple(sorted(set(sub_targets) | set(non_self_base_targets)))
                            cls = "ambiguous"
                            targets = combined
                            cand_mods = (sub_dotted, base_dotted)
                            detail = "submodule_or_package_init_symbol"
                            ext_decl = None
                    elif sub_targets:
                        cls = sub_cls
                        targets = sub_targets
                        cand_mods = (sub_dotted,)
                        detail = sub_detail
                        ext_decl = None
                    elif base_targets:
                        if base_is_reg_pkg or base_dotted in namespace_packages:
                            if base_targets_self_only:
                                # `from . import sym` inside `pkg/__init__.py`: record ambiguity without self-loop edge.
                                cls = "ambiguous"
                                targets = ()
                                cand_mods = (base_dotted,)
                                detail = "package_init_self_symbol_unverified"
                                ext_decl = None
                            else:
                                # Package exists, no submodule named `raw_name`: without symbol execution/index,
                                # `Item` may be a symbol inside `__init__.py` or missing -> represent ambiguity explicitly.
                                cls = "ambiguous" if base_is_reg_pkg else "unresolved"
                                targets = non_self_base_targets if base_is_reg_pkg else ()
                                cand_mods = (base_dotted,) if base_is_reg_pkg else ()
                                detail = (
                                    "package_init_symbol_unverified"
                                    if base_is_reg_pkg
                                    else "missing_namespace_submodule"
                                )
                                ext_decl = None
                        else:
                            if base_targets_self_only:
                                cls = "ambiguous"
                                targets = ()
                                cand_mods = (base_dotted,)
                                detail = "self_module_member_unverified"
                                ext_decl = None
                            else:
                                cls = base_cls
                                targets = non_self_base_targets
                                cand_mods = (base_dotted,)
                                detail = base_detail or "module_member_unverified"
                                ext_decl = None
                    elif is_relative:
                        cls = "unresolved"
                        targets = ()
                        cand_mods = ()
                        detail = "missing_relative_target"
                        ext_decl = None
                    else:
                        cls, ext_decl, detail = _classify_external_or_unresolved(base_dotted)
                        targets = ()
                        cand_mods = ()

                    resolved_imports.append(
                        ImportRecord(
                            source_path=rel_path,
                            source_module=mod_name,
                            lineno=lineno,
                            form="from",
                            level=level,
                            module=raw_mod,
                            name=raw_name,
                            alias=alias,
                            classification=cls,
                            resolved_targets=targets,
                            candidate_modules=cand_mods,
                            external_declared=ext_decl,
                            detail=detail,
                        )
                    )

                last_rec = resolved_imports[-1]
                if last_rec.classification in {"local", "ambiguous"}:
                    edge_cls: Literal["local", "ambiguous"] = (
                        "ambiguous" if last_rec.classification == "ambiguous" else "local"
                    )
                    for target_path in last_rec.resolved_targets:
                        key = (rel_path, target_path)
                        if key not in raw_edge_map:
                            if len(raw_edge_map) >= eff_edge_cap:
                                edges_truncated = True
                            else:
                                raw_edge_map[key] = (edge_cls, last_rec.detail)

            modules_by_path[rel_path] = ModuleRecord(
                rel_path=rel_path,
                module_name=mod_name,
                package_name=pkg_name,
                source_root=sr_rel,
                is_package=is_pkg,
                package_kind=pkg_kind,
                imports=tuple(resolved_imports),
                parse_error=parsed.parse_error,
            )

        edges = tuple(
            GraphEdge(source=src, target=dst, classification=cls, detail=det)
            for (src, dst), (cls, det) in sorted(raw_edge_map.items())
        )
        fwd_mut: dict[str, list[GraphEdge]] = {p: [] for p in modules_by_path}
        rev_mut: dict[str, list[GraphEdge]] = {p: [] for p in modules_by_path}
        for edge in edges:
            fwd_mut.setdefault(edge.source, []).append(edge)
            rev_mut.setdefault(edge.target, []).append(edge)

        forward_adj = {k: tuple(v) for k, v in fwd_mut.items()}
        reverse_adj = {k: tuple(v) for k, v in rev_mut.items()}
        cycles = _compute_tarjan_cycles(list(modules_by_path), forward_adj)

        return RepoIndexSnapshot(
            search_root_rel=search_root_rel,
            source_roots=source_root_rels,
            modules_by_path=modules_by_path,
            module_to_paths=module_to_paths,
            regular_packages=frozenset(reg_pkgs),
            namespace_packages=namespace_packages,
            edges=edges,
            forward_adj=forward_adj,
            reverse_adj=reverse_adj,
            cycles=cycles,
            declared_deps=declared_deps,
            has_manifests=has_manifests,
            total_discovered_candidates=total_discovered,
            files_truncated=files_truncated,
            edges_truncated=edges_truncated,
            deadline_reached=deadline_reached,
            skipped_unreadable=tuple(skipped_unreadable),
        )

    def _resolve_target_path(
        snap: RepoIndexSnapshot,
        raw_target: str,
    ) -> str:
        """Resolve an import_graph target specified as workspace file path or dotted module name."""
        if not isinstance(raw_target, str):
            raise ValueError("Error [invalid_arguments]: target must be a string or None.")
        cleaned = raw_target.strip()
        if not cleaned:
            raise ValueError("Error [invalid_arguments]: target must not be empty.")
        if "\x00" in cleaned or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
            raise PathSecurityError("Error [path_security]: target contains invalid control characters.")

        looks_like_path = (
            "/" in cleaned
            or "\\" in cleaned
            or ".." in cleaned
            or cleaned.endswith((".py", ".pyi"))
            or cleaned.startswith(".")
        )
        if looks_like_path:
            resolved = resolve_workspace_path(resolved_workdir, cleaned)
            rel = _to_rel_posix(resolved, resolved_workdir)
            if rel in snap.modules_by_path:
                return rel
            raise FileNotFoundError(
                f"Error [not_found]: target '{cleaned}' is not an indexed Python file in this scope."
            )

        # Dotted module name lookup
        if not all(part.isidentifier() for part in cleaned.split(".")):
            raise ValueError(
                f"Error [invalid_arguments]: malformed module or file target '{cleaned}'."
            )
        candidates = snap.module_to_paths.get(cleaned)
        if not candidates:
            raise FileNotFoundError(
                f"Error [not_found]: module '{cleaned}' was not found in the workspace index."
            )
        if len(candidates) == 1:
            return candidates[0]
        listed = ", ".join(candidates[:10])
        extra = f" (+{len(candidates) - 10} more)" if len(candidates) > 10 else ""
        raise ValueError(
            f"Error [invalid_arguments]: ambiguous module target '{cleaned}' matches multiple files: "
            f"{listed}{extra}. Specify a workspace file path instead."
        )

    @tool
    def repo_map(
        path: str = "/",
        max_modules: int = DEFAULT_MAX_MODULES_OUTPUT,
        include_symbols: bool = False,
    ) -> str:
        """Map Python packages, source roots, and modules inside the active workspace without executing code."""
        try:
            eff_max = _validate_int_param(
                max_modules,
                "max_modules",
                min_value=1,
                max_value=MAX_MODULES_OUTPUT_LIMIT,
            )
            if not isinstance(include_symbols, bool):
                return _format_error_text(
                    "Error [invalid_arguments]: include_symbols must be a boolean."
                )
            search_root = resolve_workspace_path(resolved_workdir, path, allow_root=True)
            if not search_root.exists():
                return _format_error_text(f"Error [not_found]: path '{path}' does not exist.")
            if not search_root.is_dir():
                return _format_error_text(
                    f"Error [invalid_arguments]: path '{path}' is not a directory."
                )

            snap = _build_index(search_root)
        except PathSecurityError as exc:
            return _safe_error(exc, "path_security")
        except (ValueError, OSError) as exc:
            return _safe_error(exc, "invalid_arguments" if isinstance(exc, ValueError) else "internal_error")

        parse_errors = [m for m in snap.modules_by_path.values() if m.parse_error]
        total_mods = len(snap.modules_by_path)
        partial_flags: list[str] = []
        if snap.files_truncated:
            partial_flags.append(f"file_limit={eff_file_cap}")
        if snap.edges_truncated:
            partial_flags.append(f"graph_edge_limit={eff_edge_cap}")
        if snap.deadline_reached:
            partial_flags.append(f"deadline={eff_deadline}s")

        graph_incomplete = snap.files_truncated or snap.edges_truncated or snap.deadline_reached
        header_status = (
            f"partial ({', '.join(partial_flags)})" if partial_flags else "complete"
        )
        edge_label = f"{len(snap.edges)} (truncated)" if snap.edges_truncated else f"{len(snap.edges)}"
        if graph_incomplete:
            cycle_label = (
                f">={len(snap.cycles)} (partial graph; unverified)"
                if snap.cycles
                else "unverified (partial graph; truncation may hide cycles)"
            )
        else:
            cycle_label = str(len(snap.cycles))

        lines: list[str] = [
            f"Repository Python Map (scope: {snap.search_root_rel}, scan: {header_status})",
            f"Source Roots: {', '.join(snap.source_roots)}",
            (
                f"Indexed Modules: {total_mods} | Regular Packages: {len(snap.regular_packages)} | "
                f"Namespace Packages: {len(snap.namespace_packages)} | Local Edges: {edge_label} | "
                f"Cycles: {cycle_label}"
            ),
        ]
        if include_symbols:
            lines.append(
                "Note: symbol indexing is reserved for Phase 8B.2; displaying module/package structure only."
            )

        if snap.skipped_unreadable or parse_errors:
            lines.append(
                f"Diagnostics: {len(parse_errors)} syntax/parse failure(s), "
                f"{len(snap.skipped_unreadable)} skipped/unreadable file(s)"
            )

        if snap.namespace_packages:
            ns_names = sorted(snap.namespace_packages)[:15]
            extra_ns = len(snap.namespace_packages) - len(ns_names)
            ns_str = ", ".join(ns_names) + (f" (+{extra_ns} more)" if extra_ns > 0 else "")
            lines.append(f"Namespace Packages (PEP 420): {ns_str}")

        mod_list = sorted(snap.modules_by_path.values(), key=lambda m: m.rel_path)
        if not mod_list:
            lines.append("Modules: (no Python modules found)")
        else:
            shown = mod_list[:eff_max]
            lines.append(f"Modules ({len(shown)} of {total_mods}):")
            for mod in shown:
                fwd_cnt = len(snap.forward_adj.get(mod.rel_path, ()))
                rev_cnt = len(snap.reverse_adj.get(mod.rel_path, ()))
                pkg_tag = "pkg:__init__" if mod.is_package else mod.package_kind
                err_tag = f" [PARSE ERROR: {mod.parse_error}]" if mod.parse_error else ""
                lines.append(
                    f"  {mod.rel_path} -> {mod.module_name} ({pkg_tag}, root={mod.source_root}, "
                    f"imports={fwd_cnt}, imported_by={rev_cnt}){err_tag}"
                )
            if total_mods > eff_max:
                lines.append(f"  ... ({total_mods - eff_max} additional module(s) omitted; max_modules={eff_max})")

        if snap.skipped_unreadable:
            lines.append("Skipped/Unreadable Files:")
            for rpath, reason in snap.skipped_unreadable[:15]:
                lines.append(f"  {rpath}: {reason}")
            if len(snap.skipped_unreadable) > 15:
                lines.append(f"  ... ({len(snap.skipped_unreadable) - 15} more skipped)")

        return _bound_output(_apply_redaction("\n".join(lines), redact_fn), eff_output_cap)

    @tool
    def import_graph(
        target: str | None = None,
        path: str = "/",
        direction: GraphDirection = "both",
        depth: int = 1,
        include_external: bool = False,
        max_edges: int = DEFAULT_GRAPH_MAX_EDGES,
    ) -> str:
        """Inspect static Python import relationships, cycles, and external/unresolved imports inside workspace."""
        try:
            if not isinstance(direction, str) or direction not in _VALID_DIRECTIONS:
                return _format_error_text(
                    "Error [invalid_arguments]: direction must be one of 'both', 'imports', or 'imported_by'."
                )
            eff_depth = _validate_int_param(
                depth, "depth", min_value=1, max_value=DEFAULT_MAX_TRAVERSAL_DEPTH
            )
            eff_max_edges = _validate_int_param(
                max_edges, "max_edges", min_value=1, max_value=MAX_GRAPH_EDGES_LIMIT
            )
            if not isinstance(include_external, bool):
                return _format_error_text(
                    "Error [invalid_arguments]: include_external must be a boolean."
                )

            search_root = resolve_workspace_path(resolved_workdir, path, allow_root=True)
            if not search_root.exists():
                return _format_error_text(f"Error [not_found]: path '{path}' does not exist.")
            if not search_root.is_dir():
                return _format_error_text(
                    f"Error [invalid_arguments]: path '{path}' is not a directory."
                )

            snap = _build_index(search_root)
            resolved_target = _resolve_target_path(snap, target) if target is not None else None
        except PathSecurityError as exc:
            return _safe_error(exc, "path_security")
        except FileNotFoundError as exc:
            return _safe_error(exc, "not_found")
        except (ValueError, OSError) as exc:
            return _safe_error(exc, "invalid_arguments" if isinstance(exc, ValueError) else "internal_error")

        partial_notes: list[str] = []
        if snap.files_truncated:
            partial_notes.append(f"file_limit={eff_file_cap}")
        if snap.edges_truncated:
            partial_notes.append(f"graph_edge_limit={eff_edge_cap}")
        if snap.deadline_reached:
            partial_notes.append(f"deadline={eff_deadline}s")
        graph_incomplete = snap.files_truncated or snap.edges_truncated or snap.deadline_reached
        scan_label = f"partial ({', '.join(partial_notes)})" if partial_notes else "complete"

        lines: list[str] = []
        if resolved_target is not None:
            mod = snap.modules_by_path[resolved_target]
            lines.append(
                f"Import Graph for {mod.rel_path} ({mod.module_name}, scan={scan_label}, direction={direction}, depth={eff_depth}):"
            )
            if mod.parse_error:
                lines.append(f"Parse Error: {mod.parse_error}")

            def _bfs_edges(use_reverse: bool, budget: int) -> tuple[list[tuple[int, GraphEdge]], bool]:
                adj = snap.reverse_adj if use_reverse else snap.forward_adj
                seen_nodes: set[str] = {resolved_target}
                queue: deque[tuple[str, int]] = deque([(resolved_target, 0)])
                collected: list[tuple[int, GraphEdge]] = []
                seen_edge_keys: set[tuple[str, str]] = set()
                truncated = False

                while queue:
                    cur, cur_depth = queue.popleft()
                    if cur_depth >= eff_depth:
                        continue
                    for edge in adj.get(cur, ()):
                        ek = (edge.source, edge.target)
                        if ek not in seen_edge_keys:
                            if len(collected) >= budget:
                                truncated = True
                                return collected, truncated
                            seen_edge_keys.add(ek)
                            collected.append((cur_depth + 1, edge))
                        nxt = edge.source if use_reverse else edge.target
                        if nxt not in seen_nodes:
                            seen_nodes.add(nxt)
                            queue.append((nxt, cur_depth + 1))
                return collected, truncated

            remaining_edge_budget = eff_max_edges
            if direction in {"both", "imports"}:
                fwd_edges, fwd_trunc = _bfs_edges(False, remaining_edge_budget)
                remaining_edge_budget = max(0, remaining_edge_budget - len(fwd_edges))
                if fwd_edges:
                    lines.append(f"Forward Local Imports ({len(fwd_edges)} edge(s)):")
                    for hop, edge in fwd_edges:
                        tag = f" [{edge.classification}: {edge.detail}]" if edge.detail or edge.classification != "local" else ""
                        lines.append(f"  [hop {hop}] {edge.source} -> {edge.target}{tag}")
                    if fwd_trunc:
                        lines.append(f"  ... (forward edges truncated at max_edges={eff_max_edges})")
                else:
                    lines.append("Forward Local Imports: (none)")

            if direction in {"both", "imported_by"}:
                rev_edges, rev_trunc = _bfs_edges(True, remaining_edge_budget)
                if rev_edges:
                    lines.append(f"Reverse Importers ({len(rev_edges)} edge(s)):")
                    for hop, edge in rev_edges:
                        tag = f" [{edge.classification}: {edge.detail}]" if edge.detail or edge.classification != "local" else ""
                        lines.append(f"  [hop {hop}] {edge.source} -> {edge.target}{tag}")
                    if rev_trunc:
                        lines.append(f"  ... (reverse edges truncated at max_edges={eff_max_edges})")
                elif rev_trunc:
                    lines.append(
                        f"Reverse Importers: (truncated; combined max_edges={eff_max_edges} exhausted)"
                    )
                else:
                    lines.append("Reverse Importers: (none)")

            unresolved_recs = [
                r
                for r in mod.imports
                if r.classification in {"unresolved", "unresolved_relative_escape"}
            ]
            if unresolved_recs:
                lines.append(f"Unresolved Imports ({len(unresolved_recs)}):")
                for r in unresolved_recs[:40]:
                    lines.append(f"  L{r.lineno}: {_format_unresolved_import(r)} [{r.classification}; {r.detail}]")

            if include_external:
                ext_recs = [r for r in mod.imports if r.classification in {"stdlib", "external"}]
                if ext_recs:
                    lines.append(f"Stdlib & External Imports ({len(ext_recs)}):")
                    for r in ext_recs[:40]:
                        decl_note = (
                            ""
                            if r.external_declared is None
                            else ("; declared" if r.external_declared else "; undeclared")
                        )
                        lines.append(f"  L{r.lineno}: {r.module} [{r.classification}{decl_note}]")

            touching_cycles = [c for c in snap.cycles if resolved_target in c]
            if touching_cycles:
                cyc_note = "; partial graph" if graph_incomplete else ""
                lines.append(f"Cycles Involving Target ({len(touching_cycles)}{cyc_note}):")
                for idx, cyc in enumerate(touching_cycles, start=1):
                    lines.append(f"  Cycle {idx}: {' <-> '.join(cyc)}")
            elif graph_incomplete:
                lines.append("Cycles Involving Target: unverified (partial graph; truncation may hide cycles)")
            else:
                lines.append("Cycles Involving Target: none")
        else:
            # Workspace-wide graph summary
            edge_summary = f"{len(snap.edges)} (truncated at {eff_edge_cap})" if snap.edges_truncated else f"{len(snap.edges)}"
            if graph_incomplete:
                cycle_summary = (
                    f">={len(snap.cycles)} (partial graph; unverified)"
                    if snap.cycles
                    else "unverified (partial graph; truncation may hide cycles)"
                )
            else:
                cycle_summary = str(len(snap.cycles))

            lines.append(
                f"Workspace Import Graph Summary (scope={snap.search_root_rel}, scan={scan_label}):"
            )
            lines.append(
                f"Modules: {len(snap.modules_by_path)} | Local Directed Edges: {edge_summary} | Cycles: {cycle_summary}"
            )
            if snap.edges:
                shown_edges = snap.edges[:eff_max_edges]
                lines.append(f"Local Dependency Edges ({len(shown_edges)} of {len(snap.edges)}):")
                for edge in shown_edges:
                    tag = f" [{edge.classification}: {edge.detail}]" if edge.detail or edge.classification != "local" else ""
                    lines.append(f"  {edge.source} -> {edge.target}{tag}")
                if len(snap.edges) > eff_max_edges:
                    lines.append(f"  ... ({len(snap.edges) - eff_max_edges} additional edge(s) omitted; max_edges={eff_max_edges})")
            else:
                lines.append("Local Dependency Edges: (none)")

            if snap.cycles:
                cyc_hdr_note = "+; partial graph" if graph_incomplete else ""
                lines.append(f"Detected Import Cycles ({len(snap.cycles)}{cyc_hdr_note}):")
                for idx, cyc in enumerate(snap.cycles[:20], start=1):
                    lines.append(f"  Cycle {idx} ({len(cyc)} modules): {', '.join(cyc)}")
            elif graph_incomplete:
                lines.append("Detected Import Cycles: unverified (partial graph; truncation may hide cycles)")
            else:
                lines.append("Detected Import Cycles: none")

            unresolved_all: list[ImportRecord] = []
            ext_all: list[ImportRecord] = []
            for mod in snap.modules_by_path.values():
                for rec in mod.imports:
                    if rec.classification in {"unresolved", "unresolved_relative_escape"}:
                        unresolved_all.append(rec)
                    elif include_external and rec.classification in {"stdlib", "external"}:
                        ext_all.append(rec)

            if unresolved_all:
                lines.append(f"Unresolved Local/Relative Imports ({len(unresolved_all)}):")
                for rec in unresolved_all[:40]:
                    lines.append(
                        f"  {rec.source_path}:L{rec.lineno} {_format_unresolved_import(rec)} "
                        f"[{rec.classification}; {rec.detail}]"
                    )
                if len(unresolved_all) > 40:
                    lines.append(f"  ... ({len(unresolved_all) - 40} additional unresolved import(s) omitted)")

            if include_external and ext_all:
                lines.append(f"Stdlib & External Imports ({len(ext_all)}):")
                shown_ext: set[tuple[str, str, bool | None]] = set()
                for rec in ext_all:
                    top = rec.module.split(".", 1)[0]
                    ek = (top, rec.classification, rec.external_declared)
                    if ek in shown_ext:
                        continue
                    shown_ext.add(ek)
                    if len(shown_ext) > 50:
                        lines.append("  ... (additional external imports omitted)")
                        break
                    decl_note = (
                        ""
                        if rec.external_declared is None
                        else ("; declared" if rec.external_declared else "; undeclared")
                    )
                    lines.append(f"  {top} [{rec.classification}{decl_note}]")

        return _bound_output(_apply_redaction("\n".join(lines), redact_fn), eff_output_cap)

    return [repo_map, import_graph]
