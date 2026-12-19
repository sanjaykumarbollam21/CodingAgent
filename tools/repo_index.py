from __future__ import annotations

import ast
import os
import re
import sys
import threading
import time
import tomllib
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from langchain.tools import tool
from pydantic import StrictInt, StrictStr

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
from tools.git import collect_workspace_git_changes

DEFAULT_MAX_INDEX_FILES = 600
MAX_INDEX_FILES_LIMIT = 2000
MAX_PARSED_CACHE_ENTRIES = MAX_INDEX_FILES_LIMIT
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

MAX_SYMBOLS_PER_FILE = 500
MAX_INDEX_SYMBOLS = 20000
MAX_SYMBOL_META_CHARS = 160
DEFAULT_SYMBOL_SEARCH_RESULTS = 50
MAX_SYMBOL_QUERY_CHARS = 200

DEFAULT_SYMBOL_REF_RESULTS = 100
MAX_REFS_PER_FILE = 2000
MAX_BINDINGS_PER_FILE = 2000
MAX_INDEX_REFERENCES = 40000
MAX_REEXPORT_HOPS = 4
MAX_MRO_HOPS = 4
MAX_REF_PREVIEW_CHARS = 120
MAX_SYMBOL_TARGET_CHARS = 300

ReferenceConfidence = Literal[
    "confirmed",
    "ambiguous",
    "heuristic_attr",
    "unresolved",
]

ReferenceKind = Literal[
    "call",
    "constructor",
    "inheritance",
    "attribute",
    "decorator",
    "annotation",
    "import",
    "reexport",
    "name_read",
]

SymbolKind = Literal[
    "class",
    "function",
    "async_function",
    "method",
    "async_method",
    "nested_function",
    "nested_async_function",
    "constant",
    "variable",
    "class_attribute",
    "type_alias",
]

_VALID_SYMBOL_KINDS: frozenset[str] = frozenset(
    {
        "class",
        "function",
        "async_function",
        "method",
        "async_method",
        "nested_function",
        "nested_async_function",
        "constant",
        "variable",
        "class_attribute",
        "type_alias",
    }
)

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
class _RawSymbolDef:
    """Cached raw AST symbol definition prior to module/path identity resolution."""

    name: str
    qualname: str
    parent_qualname: str | None
    parent_lineno: int | None
    parent_col: int | None
    kind: SymbolKind
    lineno: int
    end_lineno: int
    col_offset: int
    decorators: tuple[str, ...] = ()
    signature: str = ""
    return_annotation: str = ""
    annotation: str = ""
    bases: tuple[str, ...] = ()
    is_conditional: bool = False


@dataclass(frozen=True)
class SymbolRecord:
    """Indexed Python symbol inside a validated workspace module."""

    symbol_id: str
    canonical_qname: str
    name: str
    qualname: str
    module_name: str
    rel_path: str
    kind: SymbolKind
    lineno: int
    end_lineno: int
    parent_symbol_id: str | None = None
    decorators: tuple[str, ...] = ()
    signature: str = ""
    return_annotation: str = ""
    annotation: str = ""
    bases: tuple[str, ...] = ()
    is_conditional: bool = False
    is_duplicate_in_scope: bool = False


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
    symbols: tuple[SymbolRecord, ...] = ()
    symbols_truncated: bool = False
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
    symbols_by_id: dict[str, SymbolRecord]
    symbols_truncated: bool = False
    per_file_symbols_truncated: bool = False
    nodes_truncated: bool = False


@dataclass(frozen=True)
class _RawScopeFrame:
    """Lexical scope frame captured during static AST traversal."""

    scope_id: int
    parent_scope_id: int | None
    scope_kind: Literal["module", "class", "function", "comprehension"]
    qualname: str
    is_class_scope: bool
    lineno: int
    col_offset: int
    enclosing_sym_key: tuple[str, int, int] | None = None
    first_param_name: str | None = None


@dataclass(frozen=True)
class _RawScopeBinding:
    """Static binding declaration or import within a lexical scope."""

    scope_id: int
    name: str
    kind: Literal["param", "local", "global", "nonlocal", "def", "import", "from_import"]
    lineno: int
    col_offset: int
    level: int = 0
    module: str = ""
    import_name: str = ""
    has_alias: bool = False


@dataclass(frozen=True)
class _RawRefSite:
    """Bounded AST reference occurrence prior to cross-file symbol linking."""

    scope_id: int
    lineno: int
    col_offset: int
    expr_kind: ReferenceKind
    root_name: str
    attr_chain: tuple[str, ...]
    expr_preview: str
    is_monkeypatch_write: bool = False
    dynamic_detail: str = ""
    dynamic_name_hint: str = ""


@dataclass(frozen=True)
class SymbolReferenceRecord:
    """Resolved cross-file reference targeting a statically indexed symbol."""

    target_symbol_id: str | None
    candidate_symbol_ids: tuple[str, ...]
    source_path: str
    source_module: str
    enclosing_symbol_id: str | None
    lineno: int
    col_offset: int
    ref_kind: ReferenceKind
    confidence: ReferenceConfidence
    expr_preview: str
    detail: str = ""


@dataclass(frozen=True)
class _ParsedRawFile:
    """Cached raw AST import, symbol, scope, binding, and reference tuples."""

    rel_path: str
    mtime_ns: int
    ctime_ns: int
    size: int
    raw_imports: tuple[tuple[int, Literal["import", "from"], int, str, str, str | None], ...]
    raw_symbols: tuple[_RawSymbolDef, ...]
    symbols_truncated: bool
    parse_error: str | None
    raw_scopes: tuple[_RawScopeFrame, ...] = ()
    raw_bindings: tuple[_RawScopeBinding, ...] = ()
    raw_refs: tuple[_RawRefSite, ...] = ()
    literal_all: tuple[str, ...] | None = None
    all_is_dynamic: bool = False
    refs_truncated: bool = False
    bindings_truncated: bool = False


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


def _truncate_meta(text: str, max_chars: int = MAX_SYMBOL_META_CHARS) -> str:
    """Collapse whitespace and bound symbol metadata fields safely."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    if max_chars <= 3:
        return collapsed[:max_chars]
    return collapsed[: max_chars - 3].rstrip() + "..."


def _safe_unparse(node: ast.AST, max_chars: int = MAX_SYMBOL_META_CHARS) -> str:
    """Unparse an AST expression safely without crashes or unbounded output."""
    try:
        raw = ast.unparse(node)
    except (RecursionError, ValueError, TypeError):
        return "<unparseable>"
    return _truncate_meta(raw, max_chars)


def _format_symbol_signature(
    args: ast.arguments,
    max_chars: int = MAX_SYMBOL_META_CHARS,
) -> str:
    """Format a Python function parameter list with bounded annotations and defaults."""
    parts: list[str] = []

    def _fmt_arg(a: ast.arg, default: ast.expr | None = None, prefix: str = "") -> str:
        ann = f": {_safe_unparse(a.annotation, 64)}" if a.annotation is not None else ""
        if default is not None:
            dflt = _safe_unparse(default, 40)
            eq = " = " if ann else "="
            return f"{prefix}{a.arg}{ann}{eq}{dflt}"
        return f"{prefix}{a.arg}{ann}"

    pos_and_reg = list(args.posonlyargs) + list(args.args)
    num_pos_reg = len(pos_and_reg)
    defaults = list(args.defaults)
    first_default_idx = num_pos_reg - len(defaults)

    for idx, a in enumerate(pos_and_reg):
        if args.posonlyargs and idx == len(args.posonlyargs):
            parts.append("/")
        dflt = defaults[idx - first_default_idx] if idx >= first_default_idx else None
        parts.append(_fmt_arg(a, dflt))
    if args.posonlyargs and not args.args:
        parts.append("/")

    if args.vararg is not None:
        parts.append(_fmt_arg(args.vararg, prefix="*"))
    elif args.kwonlyargs:
        parts.append("*")

    for a, kw_dflt in zip(args.kwonlyargs, args.kw_defaults):
        parts.append(_fmt_arg(a, kw_dflt))

    if args.kwarg is not None:
        parts.append(_fmt_arg(args.kwarg, prefix="**"))

    return _truncate_meta(f"({', '.join(parts)})", max_chars)


def _is_constant_name(name: str) -> bool:
    """Return True if a module-level identifier follows UPPER_CASE constant convention."""
    return bool(name) and name.isupper() and any(ch.isalpha() for ch in name)


def _extract_assign_names(targets: list[ast.expr]) -> list[str]:
    """Extract bound variable names from Assign targets, skipping attributes/subscripts."""
    names: list[str] = []
    stack: list[ast.expr] = list(reversed(targets))
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Name):
            if node.id != "_":
                names.append(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in reversed(node.elts):
                stack.append(elt)
        elif isinstance(node, ast.Starred):
            stack.append(node.value)
    return names


def _unwind_attr_chain(node: ast.AST) -> tuple[str, tuple[str, ...], ast.AST | None]:
    """Unwind `a.b.c` into (root_name, ('b', 'c'), None) or ('', ('c', ...), non_name_base)."""
    attrs: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    attrs.reverse()
    if isinstance(cur, ast.Name):
        return cur.id, tuple(attrs), None
    return "", tuple(attrs), cur


def _extract_target_names_recursive(target: ast.AST) -> list[str]:
    """Extract all bound identifier names from any Python assignment/loop/with target."""
    names: list[str] = []
    stack: list[ast.AST] = [target]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in reversed(node.elts):
                stack.append(elt)
        elif isinstance(node, ast.Starred):
            stack.append(node.value)
    return names


def _collect_all_param_names(args: ast.arguments) -> tuple[list[str], str | None]:
    """Collect all bound parameter names and the first positional parameter name."""
    params: list[str] = []
    first_param: str | None = None
    for a in args.posonlyargs:
        if first_param is None:
            first_param = a.arg
        params.append(a.arg)
    for a in args.args:
        if first_param is None:
            first_param = a.arg
        params.append(a.arg)
    if args.vararg is not None:
        params.append(args.vararg.arg)
    for a in args.kwonlyargs:
        params.append(a.arg)
    if args.kwarg is not None:
        params.append(args.kwarg.arg)
    return params, first_param


def _extract_literal_string_seq(node: ast.AST) -> tuple[tuple[str, ...] | None, bool]:
    """Extract literal string sequence for `__all__ = [...]`; returns (values, is_dynamic)."""
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        vals: list[str] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                vals.append(elt.value)
            else:
                return None, True
        return tuple(vals), False
    return None, True


def _extract_raw_file_ast(
    source: str,
    rel_path: str,
    *,
    max_symbols_per_file: int = MAX_SYMBOLS_PER_FILE,
    max_refs_per_file: int = MAX_REFS_PER_FILE,
    max_bindings_per_file: int = MAX_BINDINGS_PER_FILE,
) -> tuple[
    tuple[tuple[int, Literal["import", "from"], int, str, str, str | None], ...],
    tuple[_RawSymbolDef, ...],
    bool,
    str | None,
    tuple[_RawScopeFrame, ...],
    tuple[_RawScopeBinding, ...],
    tuple[_RawRefSite, ...],
    tuple[str, ...] | None,
    bool,
    bool,
    bool,
]:
    """Parse Python AST safely without executing code; extract imports, symbols, scopes, and refs."""
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        loc = f"L{exc.lineno}" if exc.lineno else "unknown location"
        return (), (), False, f"SyntaxError at {loc}: {exc.msg}", (), (), (), None, False, False, False
    except RecursionError:
        return (
            (),
            (),
            False,
            "RecursionError: AST nesting depth exceeded Python limit",
            (),
            (),
            (),
            None,
            False,
            False,
            False,
        )

    extracted_imports: list[tuple[int, Literal["import", "from"], int, str, str, str | None]] = []
    raw_symbols: list[_RawSymbolDef] = []
    symbols_truncated = False

    raw_scopes: list[_RawScopeFrame] = [
        _RawScopeFrame(
            scope_id=0,
            parent_scope_id=None,
            scope_kind="module",
            qualname="",
            is_class_scope=False,
            lineno=1,
            col_offset=0,
            enclosing_sym_key=None,
        )
    ]
    raw_bindings: list[_RawScopeBinding] = []
    raw_refs: list[_RawRefSite] = []
    refs_truncated = False
    bindings_truncated = False
    literal_all: tuple[str, ...] | None = None
    seen_literal_all = False
    all_is_dynamic = False

    type_alias_cls = getattr(ast, "TypeAlias", None)

    def _add_symbol(sym: _RawSymbolDef) -> bool:
        nonlocal symbols_truncated
        if len(raw_symbols) >= max_symbols_per_file:
            symbols_truncated = True
            return False
        raw_symbols.append(sym)
        return True

    def _new_scope(
        *,
        parent_scope_id: int,
        scope_kind: Literal["module", "class", "function", "comprehension"],
        qualname: str,
        is_class_scope: bool,
        lineno: int,
        col_offset: int,
        enclosing_sym_key: tuple[str, int, int] | None = None,
        first_param_name: str | None = None,
    ) -> int:
        sid = len(raw_scopes)
        raw_scopes.append(
            _RawScopeFrame(
                scope_id=sid,
                parent_scope_id=parent_scope_id,
                scope_kind=scope_kind,
                qualname=qualname,
                is_class_scope=is_class_scope,
                lineno=lineno,
                col_offset=col_offset,
                enclosing_sym_key=enclosing_sym_key,
                first_param_name=first_param_name,
            )
        )
        return sid

    def _add_binding(binding: _RawScopeBinding) -> None:
        nonlocal bindings_truncated
        if len(raw_bindings) >= max_bindings_per_file:
            bindings_truncated = True
            return
        raw_bindings.append(binding)

    def _add_ref(ref: _RawRefSite) -> None:
        nonlocal refs_truncated
        if len(raw_refs) >= max_refs_per_file:
            refs_truncated = True
            return
        raw_refs.append(ref)

    def _enclosing_non_comp_scope(scope_id: int) -> int:
        cur = scope_id
        while cur > 0 and raw_scopes[cur].scope_kind == "comprehension":
            parent = raw_scopes[cur].parent_scope_id
            if parent is None:
                break
            cur = parent
        return cur

    def _collect_expr_refs(
        root_expr: ast.AST,
        base_scope_id: int,
        base_kind: ReferenceKind = "name_read",
    ) -> None:
        """Iteratively walk expression AST to capture lexical refs, attributes, calls, and lambdas."""
        nonlocal all_is_dynamic
        expr_stack: list[tuple[ast.AST, int, ReferenceKind]] = [(root_expr, base_scope_id, base_kind)]
        while expr_stack:
            node, sid, kind_hint = expr_stack.pop()
            ln = getattr(node, "lineno", 1)
            col = getattr(node, "col_offset", 0) or 0

            if isinstance(node, ast.Call):
                # Check __all__.append / extend mutations
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "__all__"
                    and node.func.attr in {"append", "extend", "insert", "remove", "clear"}
                    and sid == 0
                ):
                    all_is_dynamic = True

                # Check dynamic builtins / import calls
                if isinstance(node.func, ast.Name) and node.func.id == "getattr":
                    hint = ""
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                        hint = node.args[1].value
                    _add_ref(
                        _RawRefSite(
                            scope_id=sid,
                            lineno=ln,
                            col_offset=col,
                            expr_kind="attribute",
                            root_name="",
                            attr_chain=(),
                            expr_preview=_safe_unparse(node, MAX_REF_PREVIEW_CHARS),
                            dynamic_detail="getattr_call",
                            dynamic_name_hint=hint,
                        )
                    )
                    for kw in reversed(node.keywords):
                        expr_stack.append((kw.value, sid, "name_read"))
                    for arg in reversed(node.args):
                        expr_stack.append((arg, sid, "name_read"))
                    continue

                if (
                    (isinstance(node.func, ast.Name) and node.func.id == "__import__")
                    or (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
                ):
                    hint = ""
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        hint = node.args[0].value
                    _add_ref(
                        _RawRefSite(
                            scope_id=sid,
                            lineno=ln,
                            col_offset=col,
                            expr_kind="import",
                            root_name="",
                            attr_chain=(),
                            expr_preview=_safe_unparse(node, MAX_REF_PREVIEW_CHARS),
                            dynamic_detail="dynamic_import",
                            dynamic_name_hint=hint,
                        )
                    )
                    if isinstance(node.func, ast.Attribute):
                        expr_stack.append((node.func, sid, "attribute"))
                    for kw in reversed(node.keywords):
                        expr_stack.append((kw.value, sid, "name_read"))
                    for arg in reversed(node.args):
                        expr_stack.append((arg, sid, "name_read"))
                    continue

                # Push arguments first (LIFO: visited after func)
                for kw in reversed(node.keywords):
                    expr_stack.append((kw.value, sid, "name_read"))
                for arg in reversed(node.args):
                    expr_stack.append((arg, sid, "name_read"))

                r_name, chain, tail = _unwind_attr_chain(node.func)
                call_kind: ReferenceKind = kind_hint if kind_hint == "decorator" else "call"
                if tail is None and r_name:
                    _add_ref(
                        _RawRefSite(
                            scope_id=sid,
                            lineno=ln,
                            col_offset=col,
                            expr_kind=call_kind,
                            root_name=r_name,
                            attr_chain=chain,
                            expr_preview=_safe_unparse(node.func, MAX_REF_PREVIEW_CHARS),
                        )
                    )
                elif isinstance(node.func, ast.Attribute):
                    _add_ref(
                        _RawRefSite(
                            scope_id=sid,
                            lineno=ln,
                            col_offset=col,
                            expr_kind=call_kind,
                            root_name="",
                            attr_chain=(node.func.attr,),
                            expr_preview=_safe_unparse(node.func, MAX_REF_PREVIEW_CHARS),
                        )
                    )
                    expr_stack.append((node.func.value, sid, "name_read"))
                else:
                    expr_stack.append((node.func, sid, call_kind))
                continue

            if isinstance(node, ast.Attribute):
                r_name, chain, tail = _unwind_attr_chain(node)
                attr_kind: ReferenceKind = (
                    kind_hint
                    if kind_hint in {"inheritance", "decorator", "annotation"}
                    else "attribute"
                )
                if tail is None and r_name:
                    _add_ref(
                        _RawRefSite(
                            scope_id=sid,
                            lineno=ln,
                            col_offset=col,
                            expr_kind=attr_kind,
                            root_name=r_name,
                            attr_chain=chain,
                            expr_preview=_safe_unparse(node, MAX_REF_PREVIEW_CHARS),
                        )
                    )
                else:
                    _add_ref(
                        _RawRefSite(
                            scope_id=sid,
                            lineno=ln,
                            col_offset=col,
                            expr_kind=attr_kind,
                            root_name="",
                            attr_chain=(node.attr,),
                            expr_preview=_safe_unparse(node, MAX_REF_PREVIEW_CHARS),
                        )
                    )
                    expr_stack.append((node.value, sid, "name_read"))
                continue

            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Load):
                    _add_ref(
                        _RawRefSite(
                            scope_id=sid,
                            lineno=ln,
                            col_offset=col,
                            expr_kind=kind_hint,
                            root_name=node.id,
                            attr_chain=(),
                            expr_preview=node.id[:MAX_REF_PREVIEW_CHARS],
                        )
                    )
                continue

            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                comp_sid = _new_scope(
                    parent_scope_id=sid,
                    scope_kind="comprehension",
                    qualname=f"{raw_scopes[sid].qualname}.<comp>",
                    is_class_scope=False,
                    lineno=ln,
                    col_offset=col,
                    enclosing_sym_key=raw_scopes[sid].enclosing_sym_key,
                )
                generators = node.generators
                if generators:
                    expr_stack.append((generators[0].iter, sid, "name_read"))
                for g_idx, gen in enumerate(generators):
                    for tname in _extract_target_names_recursive(gen.target):
                        _add_binding(
                            _RawScopeBinding(
                                scope_id=comp_sid,
                                name=tname,
                                kind="local",
                                lineno=getattr(gen.target, "lineno", ln),
                                col_offset=getattr(gen.target, "col_offset", col) or 0,
                            )
                        )
                    if g_idx > 0:
                        expr_stack.append((gen.iter, comp_sid, "name_read"))
                    for if_expr in reversed(gen.ifs):
                        expr_stack.append((if_expr, comp_sid, "name_read"))
                if isinstance(node, ast.DictComp):
                    if node.value is not None:
                        expr_stack.append((node.value, comp_sid, "name_read"))
                    expr_stack.append((node.key, comp_sid, "name_read"))
                else:
                    expr_stack.append((node.elt, comp_sid, "name_read"))
                continue

            if isinstance(node, ast.Lambda):
                for dflt in reversed(node.args.defaults):
                    expr_stack.append((dflt, sid, "name_read"))
                for kdflt in reversed(node.args.kw_defaults):
                    if kdflt is not None:
                        expr_stack.append((kdflt, sid, "name_read"))
                lam_params, _ = _collect_all_param_names(node.args)
                lam_sid = _new_scope(
                    parent_scope_id=sid,
                    scope_kind="function",
                    qualname=f"{raw_scopes[sid].qualname}.<lambda>",
                    is_class_scope=False,
                    lineno=ln,
                    col_offset=col,
                    enclosing_sym_key=raw_scopes[sid].enclosing_sym_key,
                )
                for pname in lam_params:
                    _add_binding(
                        _RawScopeBinding(
                            scope_id=lam_sid,
                            name=pname,
                            kind="param",
                            lineno=ln,
                            col_offset=col,
                        )
                    )
                expr_stack.append((node.body, lam_sid, "name_read"))
                continue

            if isinstance(node, ast.NamedExpr):
                bind_sid = _enclosing_non_comp_scope(sid)
                _add_binding(
                    _RawScopeBinding(
                        scope_id=bind_sid,
                        name=node.target.id,
                        kind="local",
                        lineno=ln,
                        col_offset=col,
                    )
                )
                expr_stack.append((node.value, sid, "name_read"))
                continue

            children = list(ast.iter_child_nodes(node))
            for child in reversed(children):
                next_hint: ReferenceKind = (
                    kind_hint if kind_hint in {"annotation", "inheritance", "decorator"} else "name_read"
                )
                expr_stack.append((child, sid, next_hint))

    def _collect_assign_target_effects(
        target: ast.AST,
        scope_id: int,
        bind_kind: Literal["local", "def"],
        lineno: int,
        col_offset: int,
        *,
        record_monkeypatch: bool = True,
    ) -> None:
        stack: list[ast.AST] = [target]
        while stack:
            t = stack.pop()
            t_ln = getattr(t, "lineno", lineno)
            t_col = getattr(t, "col_offset", col_offset) or 0
            if isinstance(t, ast.Name):
                _add_binding(
                    _RawScopeBinding(
                        scope_id=scope_id,
                        name=t.id,
                        kind=bind_kind,
                        lineno=t_ln,
                        col_offset=t_col,
                    )
                )
            elif isinstance(t, (ast.Tuple, ast.List)):
                for elt in reversed(t.elts):
                    stack.append(elt)
            elif isinstance(t, ast.Starred):
                stack.append(t.value)
            elif isinstance(t, ast.Subscript):
                _collect_expr_refs(t.value, scope_id, "name_read")
                _collect_expr_refs(t.slice, scope_id, "name_read")
            elif isinstance(t, ast.Attribute):
                r_name, chain, tail = _unwind_attr_chain(t)
                is_self_write = tail is None and r_name in {"self", "cls"}
                if record_monkeypatch and not is_self_write and tail is None and r_name:
                    _add_ref(
                        _RawRefSite(
                            scope_id=scope_id,
                            lineno=t_ln,
                            col_offset=t_col,
                            expr_kind="attribute",
                            root_name=r_name,
                            attr_chain=chain,
                            expr_preview=_safe_unparse(t, MAX_REF_PREVIEW_CHARS),
                            is_monkeypatch_write=True,
                            dynamic_detail="monkeypatch_assign",
                        )
                    )
                elif tail is not None:
                    _collect_expr_refs(t.value, scope_id, "name_read")

    def _collect_match_pattern_effects(
        pattern: ast.AST,
        scope_id: int,
        default_lineno: int,
        default_col: int,
    ) -> None:
        """Iteratively capture local bindings and symbol refs inside a match case pattern."""
        pattern_stack: list[ast.AST] = [pattern]
        while pattern_stack:
            pat = pattern_stack.pop()
            p_ln = getattr(pat, "lineno", default_lineno)
            p_col = getattr(pat, "col_offset", default_col) or 0
            p_name = type(pat).__name__

            if p_name == "MatchAs":
                cap_name = getattr(pat, "name", None)
                if isinstance(cap_name, str) and cap_name:
                    _add_binding(
                        _RawScopeBinding(
                            scope_id=scope_id,
                            name=cap_name,
                            kind="local",
                            lineno=p_ln,
                            col_offset=p_col,
                        )
                    )
                sub_pat = getattr(pat, "pattern", None)
                if sub_pat is not None:
                    pattern_stack.append(sub_pat)
            elif p_name == "MatchStar":
                star_name = getattr(pat, "name", None)
                if isinstance(star_name, str) and star_name:
                    _add_binding(
                        _RawScopeBinding(
                            scope_id=scope_id,
                            name=star_name,
                            kind="local",
                            lineno=p_ln,
                            col_offset=p_col,
                        )
                    )
            elif p_name == "MatchMapping":
                rest_name = getattr(pat, "rest", None)
                if isinstance(rest_name, str) and rest_name:
                    _add_binding(
                        _RawScopeBinding(
                            scope_id=scope_id,
                            name=rest_name,
                            kind="local",
                            lineno=p_ln,
                            col_offset=p_col,
                        )
                    )
                for key_expr in getattr(pat, "keys", ()):
                    if key_expr is not None:
                        _collect_expr_refs(key_expr, scope_id, "name_read")
                for sub_pat in reversed(list(getattr(pat, "patterns", ()))):
                    if sub_pat is not None:
                        pattern_stack.append(sub_pat)
            elif p_name == "MatchClass":
                cls_expr = getattr(pat, "cls", None)
                if cls_expr is not None:
                    _collect_expr_refs(cls_expr, scope_id, "name_read")
                for kwd_pat in reversed(list(getattr(pat, "kwd_patterns", ()))):
                    if kwd_pat is not None:
                        pattern_stack.append(kwd_pat)
                for pos_pat in reversed(list(getattr(pat, "patterns", ()))):
                    if pos_pat is not None:
                        pattern_stack.append(pos_pat)
            elif p_name == "MatchValue":
                val_expr = getattr(pat, "value", None)
                if val_expr is not None:
                    _collect_expr_refs(val_expr, scope_id, "name_read")
            elif p_name in {"MatchSequence", "MatchOr"}:
                for sub_pat in reversed(list(getattr(pat, "patterns", ()))):
                    if sub_pat is not None:
                        pattern_stack.append(sub_pat)

    def _iter_block_statements(stmt: ast.stmt) -> list[tuple[list[ast.stmt], bool]]:
        """Return child control-flow blocks under a non-definition compound statement."""
        blocks: list[tuple[list[ast.stmt], bool]] = []
        if isinstance(stmt, ast.If):
            blocks.append((stmt.body, True))
            if stmt.orelse:
                blocks.append((stmt.orelse, True))
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            blocks.append((stmt.body, True))
            if stmt.orelse:
                blocks.append((stmt.orelse, True))
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            blocks.append((stmt.body, False))
        elif isinstance(stmt, ast.Try):
            blocks.append((stmt.body, True))
            for h in stmt.handlers:
                blocks.append((h.body, True))
            if stmt.orelse:
                blocks.append((stmt.orelse, True))
            if stmt.finalbody:
                blocks.append((stmt.finalbody, False))
        elif type(stmt).__name__ == "TryStar":
            ts_body: list[ast.stmt] = list(getattr(stmt, "body", ()))
            if ts_body:
                blocks.append((ts_body, True))
            for h in getattr(stmt, "handlers", ()):
                h_body: list[ast.stmt] = list(getattr(h, "body", ()))
                if h_body:
                    blocks.append((h_body, True))
            ts_orelse: list[ast.stmt] = list(getattr(stmt, "orelse", ()))
            if ts_orelse:
                blocks.append((ts_orelse, True))
            ts_final: list[ast.stmt] = list(getattr(stmt, "finalbody", ()))
            if ts_final:
                blocks.append((ts_final, False))
        elif type(stmt).__name__ == "Match":
            for case in getattr(stmt, "cases", ()):
                case_body: list[ast.stmt] = list(getattr(case, "body", ()))
                if case_body:
                    blocks.append((case_body, True))
        return blocks

    # Explicit iterative work stack:
    # (stmts, scope_parts, scope_kind, parent_qualname, parent_lineno, parent_col, is_conditional, scope_id)
    work_stack: list[
        tuple[
            list[ast.stmt],
            tuple[str, ...],
            Literal["module", "class", "function"],
            str | None,
            int | None,
            int | None,
            bool,
            int,
        ]
    ] = [(list(tree.body), (), "module", None, None, None, False, 0)]

    while work_stack:
        stmts, scope_parts, scope_kind, p_qual, p_lineno, p_col, is_cond, cur_sid = work_stack.pop()
        for stmt in stmts:
            lineno = getattr(stmt, "lineno", 1)
            end_lineno = getattr(stmt, "end_lineno", lineno) or lineno
            col_offset = getattr(stmt, "col_offset", 0) or 0

            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    extracted_imports.append(
                        (lineno, "import", 0, alias.name, "", alias.asname)
                    )
                    bound_name = alias.asname or alias.name.split(".", 1)[0]
                    _add_binding(
                        _RawScopeBinding(
                            scope_id=cur_sid,
                            name=bound_name,
                            kind="import",
                            lineno=lineno,
                            col_offset=col_offset,
                            level=0,
                            module=alias.name,
                            import_name="",
                            has_alias=alias.asname is not None,
                        )
                    )
                    _add_ref(
                        _RawRefSite(
                            scope_id=cur_sid,
                            lineno=lineno,
                            col_offset=col_offset,
                            expr_kind="import",
                            root_name=bound_name,
                            attr_chain=(),
                            expr_preview=_safe_unparse(stmt, MAX_REF_PREVIEW_CHARS),
                        )
                    )
            elif isinstance(stmt, ast.ImportFrom):
                mod = stmt.module or ""
                lvl = int(stmt.level or 0)
                for alias in stmt.names:
                    extracted_imports.append(
                        (lineno, "from", lvl, mod, alias.name, alias.asname)
                    )
                    if alias.name == "*":
                        _add_binding(
                            _RawScopeBinding(
                                scope_id=cur_sid,
                                name="*",
                                kind="from_import",
                                lineno=lineno,
                                col_offset=col_offset,
                                level=lvl,
                                module=mod,
                                import_name="*",
                            )
                        )
                    else:
                        bound_name = alias.asname or alias.name
                        _add_binding(
                            _RawScopeBinding(
                                scope_id=cur_sid,
                                name=bound_name,
                                kind="from_import",
                                lineno=lineno,
                                col_offset=col_offset,
                                level=lvl,
                                module=mod,
                                import_name=alias.name,
                                has_alias=alias.asname is not None,
                            )
                        )
                        _add_ref(
                            _RawRefSite(
                                scope_id=cur_sid,
                                lineno=lineno,
                                col_offset=col_offset,
                                expr_kind="import",
                                root_name=bound_name,
                                attr_chain=(),
                                expr_preview=_safe_unparse(stmt, MAX_REF_PREVIEW_CHARS),
                            )
                        )
            elif isinstance(stmt, ast.ClassDef):
                qual = ".".join((*scope_parts, stmt.name))
                decs = tuple(_safe_unparse(d) for d in stmt.decorator_list[:10])
                bases = tuple(_safe_unparse(b) for b in stmt.bases[:10])
                _add_symbol(
                    _RawSymbolDef(
                        name=stmt.name,
                        qualname=qual,
                        parent_qualname=p_qual,
                        parent_lineno=p_lineno,
                        parent_col=p_col,
                        kind="class",
                        lineno=lineno,
                        end_lineno=end_lineno,
                        col_offset=col_offset,
                        decorators=decs,
                        bases=bases,
                        is_conditional=is_cond,
                    )
                )
                _add_binding(
                    _RawScopeBinding(
                        scope_id=cur_sid,
                        name=stmt.name,
                        kind="def" if scope_kind in {"module", "class"} else "local",
                        lineno=lineno,
                        col_offset=col_offset,
                    )
                )
                for dec in stmt.decorator_list:
                    _collect_expr_refs(dec, cur_sid, "decorator")
                for base in stmt.bases:
                    _collect_expr_refs(base, cur_sid, "inheritance")
                for kw in stmt.keywords:
                    _collect_expr_refs(kw.value, cur_sid, "name_read")

                child_parts = (*scope_parts, stmt.name)
                cls_sid = _new_scope(
                    parent_scope_id=cur_sid,
                    scope_kind="class",
                    qualname=qual,
                    is_class_scope=True,
                    lineno=lineno,
                    col_offset=col_offset,
                    enclosing_sym_key=(qual, lineno, col_offset),
                )
                work_stack.append(
                    (list(stmt.body), child_parts, "class", qual, lineno, col_offset, is_cond, cls_sid)
                )
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                is_async = isinstance(stmt, ast.AsyncFunctionDef)
                if scope_kind == "class":
                    kind: SymbolKind = "async_method" if is_async else "method"
                elif scope_kind == "function":
                    kind = "nested_async_function" if is_async else "nested_function"
                else:
                    kind = "async_function" if is_async else "function"

                qual = ".".join((*scope_parts, stmt.name))
                decs = tuple(_safe_unparse(d) for d in stmt.decorator_list[:10])
                sig = _format_symbol_signature(stmt.args)
                ret = _safe_unparse(stmt.returns) if stmt.returns is not None else ""
                _add_symbol(
                    _RawSymbolDef(
                        name=stmt.name,
                        qualname=qual,
                        parent_qualname=p_qual,
                        parent_lineno=p_lineno,
                        parent_col=p_col,
                        kind=kind,
                        lineno=lineno,
                        end_lineno=end_lineno,
                        col_offset=col_offset,
                        decorators=decs,
                        signature=sig,
                        return_annotation=ret,
                        is_conditional=is_cond,
                    )
                )
                _add_binding(
                    _RawScopeBinding(
                        scope_id=cur_sid,
                        name=stmt.name,
                        kind="def" if scope_kind in {"module", "class"} else "local",
                        lineno=lineno,
                        col_offset=col_offset,
                    )
                )
                for dec in stmt.decorator_list:
                    _collect_expr_refs(dec, cur_sid, "decorator")
                for arg_node in (*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs):
                    if arg_node.annotation is not None:
                        _collect_expr_refs(arg_node.annotation, cur_sid, "annotation")
                if stmt.args.vararg is not None and stmt.args.vararg.annotation is not None:
                    _collect_expr_refs(stmt.args.vararg.annotation, cur_sid, "annotation")
                if stmt.args.kwarg is not None and stmt.args.kwarg.annotation is not None:
                    _collect_expr_refs(stmt.args.kwarg.annotation, cur_sid, "annotation")
                if stmt.returns is not None:
                    _collect_expr_refs(stmt.returns, cur_sid, "annotation")
                for dflt in stmt.args.defaults:
                    _collect_expr_refs(dflt, cur_sid, "name_read")
                for kdflt in stmt.args.kw_defaults:
                    if kdflt is not None:
                        _collect_expr_refs(kdflt, cur_sid, "name_read")

                params, first_param = _collect_all_param_names(stmt.args)
                child_parts = (*scope_parts, stmt.name, "<locals>")
                fn_sid = _new_scope(
                    parent_scope_id=cur_sid,
                    scope_kind="function",
                    qualname=qual,
                    is_class_scope=False,
                    lineno=lineno,
                    col_offset=col_offset,
                    enclosing_sym_key=(qual, lineno, col_offset),
                    first_param_name=first_param,
                )
                for pname in params:
                    _add_binding(
                        _RawScopeBinding(
                            scope_id=fn_sid,
                            name=pname,
                            kind="param",
                            lineno=lineno,
                            col_offset=col_offset,
                        )
                    )
                work_stack.append(
                    (list(stmt.body), child_parts, "function", qual, lineno, col_offset, is_cond, fn_sid)
                )
            elif type_alias_cls is not None and isinstance(stmt, type_alias_cls):
                alias_name_node = getattr(stmt, "name", None)
                alias_val_node = getattr(stmt, "value", None)
                if isinstance(alias_name_node, ast.Name) and alias_val_node is not None:
                    _add_binding(
                        _RawScopeBinding(
                            scope_id=cur_sid,
                            name=alias_name_node.id,
                            kind="def" if scope_kind in {"module", "class"} else "local",
                            lineno=lineno,
                            col_offset=col_offset,
                        )
                    )
                    if scope_kind in {"module", "class"}:
                        qual = ".".join((*scope_parts, alias_name_node.id))
                        _add_symbol(
                            _RawSymbolDef(
                                name=alias_name_node.id,
                                qualname=qual,
                                parent_qualname=p_qual,
                                parent_lineno=p_lineno,
                                parent_col=p_col,
                                kind="type_alias",
                                lineno=lineno,
                                end_lineno=end_lineno,
                                col_offset=col_offset,
                                annotation=_safe_unparse(alias_val_node),
                                is_conditional=is_cond,
                            )
                        )
                    _collect_expr_refs(alias_val_node, cur_sid, "annotation")
            elif isinstance(stmt, ast.AnnAssign):
                if (
                    scope_kind == "module"
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == "__all__"
                    and stmt.value is not None
                ):
                    if seen_literal_all:
                        all_is_dynamic = True
                        literal_all = None
                    else:
                        vals, dyn = _extract_literal_string_seq(stmt.value)
                        if dyn:
                            all_is_dynamic = True
                        else:
                            literal_all = vals
                            seen_literal_all = True

                if scope_kind in {"module", "class"} and isinstance(stmt.target, ast.Name):
                    tname = stmt.target.id
                    if tname != "_":
                        ann_str = _safe_unparse(stmt.annotation)
                        if scope_kind == "class":
                            var_kind: SymbolKind = "class_attribute"
                        elif ann_str in {"TypeAlias", "typing.TypeAlias"}:
                            var_kind = "type_alias"
                        elif _is_constant_name(tname):
                            var_kind = "constant"
                        else:
                            var_kind = "variable"
                        qual = ".".join((*scope_parts, tname))
                        _add_symbol(
                            _RawSymbolDef(
                                name=tname,
                                qualname=qual,
                                parent_qualname=p_qual,
                                parent_lineno=p_lineno,
                                parent_col=p_col,
                                kind=var_kind,
                                lineno=lineno,
                                end_lineno=end_lineno,
                                col_offset=col_offset,
                                annotation=ann_str,
                                is_conditional=is_cond,
                            )
                        )
                _collect_expr_refs(stmt.annotation, cur_sid, "annotation")
                _collect_assign_target_effects(
                    stmt.target,
                    cur_sid,
                    "def" if scope_kind in {"module", "class"} else "local",
                    lineno,
                    col_offset,
                )
                if stmt.value is not None:
                    _collect_expr_refs(stmt.value, cur_sid, "name_read")
            elif isinstance(stmt, ast.Assign):
                if (
                    scope_kind == "module"
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "__all__"
                ):
                    if seen_literal_all:
                        all_is_dynamic = True
                        literal_all = None
                    else:
                        vals, dyn = _extract_literal_string_seq(stmt.value)
                        if dyn:
                            all_is_dynamic = True
                        else:
                            literal_all = vals
                            seen_literal_all = True

                if scope_kind in {"module", "class"}:
                    for idx, tname in enumerate(_extract_assign_names(stmt.targets)):
                        if scope_kind == "class":
                            assign_kind: SymbolKind = "class_attribute"
                        elif _is_constant_name(tname):
                            assign_kind = "constant"
                        else:
                            assign_kind = "variable"
                        qual = ".".join((*scope_parts, tname))
                        _add_symbol(
                            _RawSymbolDef(
                                name=tname,
                                qualname=qual,
                                parent_qualname=p_qual,
                                parent_lineno=p_lineno,
                                parent_col=p_col,
                                kind=assign_kind,
                                lineno=lineno,
                                end_lineno=end_lineno,
                                col_offset=col_offset + idx,
                                is_conditional=is_cond,
                            )
                        )
                for tgt in stmt.targets:
                    _collect_assign_target_effects(
                        tgt,
                        cur_sid,
                        "def" if scope_kind in {"module", "class"} else "local",
                        lineno,
                        col_offset,
                    )
                _collect_expr_refs(stmt.value, cur_sid, "name_read")
            elif isinstance(stmt, ast.AugAssign):
                if (
                    scope_kind == "module"
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == "__all__"
                ):
                    all_is_dynamic = True
                    literal_all = None
                _collect_assign_target_effects(
                    stmt.target,
                    cur_sid,
                    "def" if scope_kind in {"module", "class"} else "local",
                    lineno,
                    col_offset,
                )
                _collect_expr_refs(stmt.value, cur_sid, "name_read")
            elif isinstance(stmt, ast.Global):
                for gname in stmt.names:
                    _add_binding(
                        _RawScopeBinding(
                            scope_id=cur_sid,
                            name=gname,
                            kind="global",
                            lineno=lineno,
                            col_offset=col_offset,
                        )
                    )
            elif isinstance(stmt, ast.Nonlocal):
                for nname in stmt.names:
                    _add_binding(
                        _RawScopeBinding(
                            scope_id=cur_sid,
                            name=nname,
                            kind="nonlocal",
                            lineno=lineno,
                            col_offset=col_offset,
                        )
                    )
            elif isinstance(stmt, (ast.Expr, ast.Return)):
                if stmt.value is not None:
                    _collect_expr_refs(stmt.value, cur_sid, "name_read")
            elif isinstance(stmt, ast.Raise):
                if stmt.exc is not None:
                    _collect_expr_refs(stmt.exc, cur_sid, "name_read")
                if stmt.cause is not None:
                    _collect_expr_refs(stmt.cause, cur_sid, "name_read")
            elif isinstance(stmt, ast.Assert):
                _collect_expr_refs(stmt.test, cur_sid, "name_read")
                if stmt.msg is not None:
                    _collect_expr_refs(stmt.msg, cur_sid, "name_read")
            elif isinstance(stmt, ast.Delete):
                for tgt in stmt.targets:
                    if isinstance(tgt, (ast.Attribute, ast.Subscript)):
                        _collect_expr_refs(tgt.value, cur_sid, "name_read")
                        if isinstance(tgt, ast.Subscript):
                            _collect_expr_refs(tgt.slice, cur_sid, "name_read")
            else:
                # Extract expressions & targets from compound statements before entering child blocks
                if isinstance(stmt, ast.If):
                    _collect_expr_refs(stmt.test, cur_sid, "name_read")
                elif isinstance(stmt, ast.While):
                    _collect_expr_refs(stmt.test, cur_sid, "name_read")
                elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                    _collect_expr_refs(stmt.iter, cur_sid, "name_read")
                    _collect_assign_target_effects(
                        stmt.target,
                        cur_sid,
                        "def" if scope_kind in {"module", "class"} else "local",
                        lineno,
                        col_offset,
                        record_monkeypatch=False,
                    )
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        _collect_expr_refs(item.context_expr, cur_sid, "name_read")
                        if item.optional_vars is not None:
                            _collect_assign_target_effects(
                                item.optional_vars,
                                cur_sid,
                                "def" if scope_kind in {"module", "class"} else "local",
                                lineno,
                                col_offset,
                                record_monkeypatch=False,
                            )
                elif isinstance(stmt, ast.Try) or type(stmt).__name__ == "TryStar":
                    for h in getattr(stmt, "handlers", ()):
                        h_type = getattr(h, "type", None)
                        if h_type is not None:
                            _collect_expr_refs(h_type, cur_sid, "annotation")
                        h_name = getattr(h, "name", None)
                        if isinstance(h_name, str) and h_name:
                            _add_binding(
                                _RawScopeBinding(
                                    scope_id=cur_sid,
                                    name=h_name,
                                    kind="local",
                                    lineno=getattr(h, "lineno", lineno),
                                    col_offset=getattr(h, "col_offset", col_offset) or 0,
                                )
                            )
                elif type(stmt).__name__ == "Match":
                    subj = getattr(stmt, "subject", None)
                    if subj is not None:
                        _collect_expr_refs(subj, cur_sid, "name_read")
                    for case in getattr(stmt, "cases", ()):
                        case_pat = getattr(case, "pattern", None)
                        if case_pat is not None:
                            _collect_match_pattern_effects(case_pat, cur_sid, lineno, col_offset)
                        guard = getattr(case, "guard", None)
                        if guard is not None:
                            _collect_expr_refs(guard, cur_sid, "name_read")

                # Recurse iteratively into compound statements while keeping parent symbol context.
                child_blocks = _iter_block_statements(stmt)
                for block_stmts, makes_cond in reversed(child_blocks):
                    work_stack.append(
                        (
                            block_stmts,
                            scope_parts,
                            scope_kind,
                            p_qual,
                            p_lineno,
                            p_col,
                            is_cond or makes_cond,
                            cur_sid,
                        )
                    )

    extracted_imports.sort(key=lambda item: (item[0], item[1], item[3], item[4]))
    raw_symbols.sort(key=lambda s: (s.lineno, s.col_offset, s.qualname))
    raw_refs.sort(key=lambda r: (r.lineno, r.col_offset, r.expr_kind, r.root_name))
    return (
        tuple(extracted_imports),
        tuple(raw_symbols),
        symbols_truncated,
        None,
        tuple(raw_scopes),
        tuple(raw_bindings),
        tuple(raw_refs),
        literal_all,
        all_is_dynamic,
        refs_truncated,
        bindings_truncated,
    )


def _build_module_symbols(
    raw_symbols: tuple[_RawSymbolDef, ...],
    rel_path: str,
    module_name: str,
    package_kind: Literal["regular", "namespace", "root_module", "non_package"],
) -> tuple[tuple[SymbolRecord, ...], dict[tuple[str, int, int], str]]:
    """Assign deterministic collision-safe canonical symbol IDs and parent links."""
    qual_counts: dict[str, int] = {}
    for raw in raw_symbols:
        qual_counts[raw.qualname] = qual_counts.get(raw.qualname, 0) + 1

    def _compute_symbol_id(qualname: str, lineno: int, col: int, same_line_dup: bool) -> str:
        if qual_counts.get(qualname, 0) > 1:
            if same_line_dup:
                return f"{rel_path}::{qualname}#L{lineno}:{col}"
            return f"{rel_path}::{qualname}#L{lineno}"
        return f"{rel_path}::{qualname}"

    qual_line_counts: dict[tuple[str, int], int] = {}
    for raw in raw_symbols:
        key = (raw.qualname, raw.lineno)
        qual_line_counts[key] = qual_line_counts.get(key, 0) + 1

    id_by_key: dict[tuple[str, int, int], str] = {}
    for raw in raw_symbols:
        same_line_dup = qual_line_counts.get((raw.qualname, raw.lineno), 0) > 1
        id_by_key[(raw.qualname, raw.lineno, raw.col_offset)] = _compute_symbol_id(
            raw.qualname, raw.lineno, raw.col_offset, same_line_dup
        )

    out: list[SymbolRecord] = []
    for raw in raw_symbols:
        sid = id_by_key[(raw.qualname, raw.lineno, raw.col_offset)]
        parent_id: str | None = None
        if raw.parent_qualname is not None and raw.parent_lineno is not None and raw.parent_col is not None:
            parent_id = id_by_key.get((raw.parent_qualname, raw.parent_lineno, raw.parent_col))
        qname = (
            f"{rel_path}::{raw.qualname}"
            if package_kind == "non_package" or not module_name
            else f"{module_name}.{raw.qualname}"
        )
        is_dup = qual_counts.get(raw.qualname, 0) > 1
        out.append(
            SymbolRecord(
                symbol_id=sid,
                canonical_qname=qname,
                name=raw.name,
                qualname=raw.qualname,
                module_name=module_name,
                rel_path=rel_path,
                kind=raw.kind,
                lineno=raw.lineno,
                end_lineno=raw.end_lineno,
                parent_symbol_id=parent_id,
                decorators=raw.decorators,
                signature=raw.signature,
                return_annotation=raw.return_annotation,
                annotation=raw.annotation,
                bases=raw.bases,
                is_conditional=raw.is_conditional,
                is_duplicate_in_scope=is_dup,
            )
        )
    return tuple(out), id_by_key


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


_PYTHON_EXTENSIONS = frozenset({".py", ".pyi"})


def _is_conftest_rel_path(rel_path: str) -> bool:
    return Path(rel_path).name.casefold() == "conftest.py"


def _is_test_rel_path(rel_path: str) -> bool:
    p = Path(rel_path)
    name = p.name.casefold()
    if name == "conftest.py" or p.suffix.casefold() not in _PYTHON_EXTENSIONS:
        return False
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    return any(part.casefold() in {"tests", "test"} for part in p.parts[:-1])


def _candidate_module_names_for_rel_path(
    rel_path: str,
    source_roots: tuple[str, ...],
) -> tuple[str, ...]:
    p = Path(rel_path)
    if p.suffix.casefold() not in _PYTHON_EXTENSIONS:
        return ()
    candidates: list[str] = []
    for root in source_roots:
        rel_to_root = rel_path if root == "." else (
            rel_path[len(root) + 1 :] if rel_path.startswith(f"{root}/") else ""
        )
        if not rel_to_root:
            continue
        rp = Path(rel_to_root)
        parts = list(rp.parts)
        if not parts:
            continue
        stem = rp.stem
        if parts[-1].casefold() == "__init__.py":
            mod_parts = parts[:-1]
        else:
            mod_parts = [*parts[:-1], stem]
        if mod_parts:
            mod = ".".join(mod_parts)
            if mod not in candidates:
                candidates.append(mod)
    return tuple(candidates)


def _discover_test_targets(
    snap: RepoIndexSnapshot,
    changed_python_paths: list[str],
    confirmed_dependents: list[str],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Separate changed tests, confirmed test importers, heuristic matches, and conftest context."""
    changed_tests: list[str] = []
    seen_changed: set[str] = set()
    for p in changed_python_paths:
        if _is_test_rel_path(p) and p not in seen_changed:
            seen_changed.add(p)
            changed_tests.append(p)

    confirmed_test_importers: list[str] = []
    seen_confirmed_tests: set[str] = set()
    for dep in confirmed_dependents:
        if _is_test_rel_path(dep) and dep not in seen_changed and dep not in seen_confirmed_tests:
            seen_confirmed_tests.add(dep)
            confirmed_test_importers.append(dep)

    non_test_stems: list[str] = []
    for p in changed_python_paths:
        if _is_test_rel_path(p) or _is_conftest_rel_path(p):
            continue
        stem = Path(p).stem.casefold()
        if stem == "__init__" and len(Path(p).parts) >= 2:
            stem = Path(p).parts[-2].casefold()
        if len(stem) >= 2 and stem not in non_test_stems:
            non_test_stems.append(stem)

    heuristic_test_matches: list[str] = []
    seen_heur: set[str] = set()
    if non_test_stems:
        for mod_path in sorted(snap.modules_by_path):
            if (
                mod_path in seen_changed
                or mod_path in seen_confirmed_tests
                or not _is_test_rel_path(mod_path)
            ):
                continue
            test_stem = Path(mod_path).stem.casefold()
            for src_stem in non_test_stems:
                if (
                    test_stem == f"test_{src_stem}"
                    or test_stem.startswith(f"test_{src_stem}_")
                    or test_stem == f"{src_stem}_test"
                    or test_stem.endswith(f"_{src_stem}_test")
                ):
                    if mod_path not in seen_heur:
                        seen_heur.add(mod_path)
                        heuristic_test_matches.append(mod_path)
                    break

    supporting_conftest: list[str] = []
    for mod_path in sorted(snap.modules_by_path):
        if _is_conftest_rel_path(mod_path):
            supporting_conftest.append(mod_path)

    return changed_tests, confirmed_test_importers, heuristic_test_matches, supporting_conftest


_ENTRY_MODULE_STEMS: frozenset[str] = frozenset({"__main__", "main", "app", "cli", "server"})


def _repo_map_relevance_key(
    mod: ModuleRecord,
    snap: RepoIndexSnapshot,
) -> tuple[int, int, int, int, str]:
    """Deterministic structural relevance key for truncated repo_map output."""
    confirmed_in = sum(
        1 for e in snap.reverse_adj.get(mod.rel_path, ()) if e.classification == "local"
    )
    confirmed_out = sum(
        1 for e in snap.forward_adj.get(mod.rel_path, ()) if e.classification == "local"
    )
    is_entry = (
        1
        if (mod.is_package or Path(mod.rel_path).stem.casefold() in _ENTRY_MODULE_STEMS)
        else 0
    )
    score = (confirmed_in * 4) + (is_entry * 3) + min(confirmed_out, 5)
    return (-score, -confirmed_in, -is_entry, -confirmed_out, mod.rel_path)


def create_repo_intelligence_tools(
    workdir: Path,
    *,
    redact_fn: Callable[[str], str] | None = None,
    max_index_files: int = DEFAULT_MAX_INDEX_FILES,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_graph_nodes: int = DEFAULT_MAX_GRAPH_NODES,
    max_graph_edges: int = DEFAULT_MAX_GRAPH_EDGES,
    max_symbols_per_file: int = MAX_SYMBOLS_PER_FILE,
    max_index_symbols: int = MAX_INDEX_SYMBOLS,
    max_refs_per_file: int = MAX_REFS_PER_FILE,
    max_bindings_per_file: int = MAX_BINDINGS_PER_FILE,
    max_index_references: int = MAX_INDEX_REFERENCES,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    scan_deadline_seconds: float = DEFAULT_SCAN_DEADLINE_SECONDS,
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
    max_parsed_cache_entries: int = MAX_PARSED_CACHE_ENTRIES,
) -> list[Any]:
    """Create strictly read-only, static cross-file Python repository intelligence tools."""
    resolved_workdir = workdir.resolve()
    eff_file_cap = max(1, min(int(max_index_files), MAX_INDEX_FILES_LIMIT))
    eff_bytes_cap = max(128, int(max_file_bytes))
    eff_node_cap = max(1, min(int(max_graph_nodes), MAX_INDEX_FILES_LIMIT))
    eff_edge_cap = max(1, min(int(max_graph_edges), MAX_GRAPH_EDGES_INDEX_LIMIT))
    eff_symbols_per_file = max(1, min(int(max_symbols_per_file), MAX_SYMBOLS_PER_FILE))
    eff_index_symbols = max(1, min(int(max_index_symbols), MAX_INDEX_SYMBOLS))
    eff_refs_per_file = max(1, min(int(max_refs_per_file), MAX_REFS_PER_FILE))
    eff_bindings_per_file = max(1, min(int(max_bindings_per_file), MAX_BINDINGS_PER_FILE))
    eff_index_refs = max(1, min(int(max_index_references), MAX_INDEX_REFERENCES))
    eff_output_cap = max(300, min(int(max_output_chars), DEFAULT_MAX_OUTPUT_CHARS))
    eff_deadline = max(0.0, float(scan_deadline_seconds))
    eff_cache_cap = max(1, min(int(max_parsed_cache_entries), MAX_PARSED_CACHE_ENTRIES))

    # Closure-scoped bounded LRU parse cache keyed by canonical rel_path and stat metadata.
    parsed_cache: OrderedDict[str, _ParsedRawFile] = OrderedDict()
    cache_lock = threading.RLock()
    max_cache_reconcile_attempts = 3

    def _stat_fingerprint(stat_res: os.stat_result) -> tuple[int, int, int]:
        return (stat_res.st_mtime_ns, stat_res.st_ctime_ns, stat_res.st_size)

    def _entry_fingerprint(entry: _ParsedRawFile) -> tuple[int, int, int]:
        return (entry.mtime_ns, entry.ctime_ns, entry.size)

    def _reconcile_cache_insert(
        fpath: Path,
        rel_path: str,
        parsed: _ParsedRawFile,
        seen_cached: _ParsedRawFile | None,
    ) -> None:
        """Commit a parse only when validated against the live file without stale overwrite."""
        parsed_fp = _entry_fingerprint(parsed)
        current_seen = seen_cached
        for _ in range(max_cache_reconcile_attempts):
            try:
                live_fp: tuple[int, int, int] | None = _stat_fingerprint(fpath.stat())
            except OSError:
                live_fp = None

            with cache_lock:
                existing = parsed_cache.get(rel_path)
                if live_fp != parsed_fp:
                    if existing is not None:
                        if live_fp is not None and _entry_fingerprint(existing) == live_fp:
                            parsed_cache.move_to_end(rel_path)
                        else:
                            parsed_cache.pop(rel_path, None)
                    return

                if existing is None or existing is current_seen:
                    parsed_cache[rel_path] = parsed
                    parsed_cache.move_to_end(rel_path)
                    while len(parsed_cache) > eff_cache_cap:
                        parsed_cache.popitem(last=False)
                    return

                if _entry_fingerprint(existing) == live_fp:
                    parsed_cache.move_to_end(rel_path)
                    return

                # Another thread replaced the entry while `live_fp` was being observed;
                # update `current_seen` and re-stat outside `cache_lock`.
                current_seen = existing

    def _format_error_text(raw_msg: str) -> str:
        return _bound_output(_apply_redaction(raw_msg, redact_fn), eff_output_cap)

    def _safe_error(exc: BaseException, category: str = "internal_error") -> str:
        msg = str(exc).strip()
        if msg.startswith("Error ["):
            return _format_error_text(msg)
        if msg.startswith("Error:"):
            return _format_error_text(f"Error [{category}]: {msg[len('Error:'):].strip()}")
        return _format_error_text(f"Error [{category}]: {msg or type(exc).__name__}")

    def _ensure_not_ignored_scope(target: Path, raw_path: str, *, is_dir: bool) -> None:
        """Reject explicit workspace scopes inside ignored directories."""
        rel_parts = target.relative_to(resolved_workdir).parts
        dir_parts = rel_parts if is_dir else rel_parts[:-1]
        if any(part in ignored_dirs for part in dir_parts):
            raise PathSecurityError(
                f"Error [path_security]: path '{raw_path}' is inside an ignored directory."
            )

    def _partial_reasons(
        snap: RepoIndexSnapshot,
        *,
        include_edges: bool = False,
        include_symbols: bool = False,
        include_skipped_unreadable: bool = False,
        include_parse_errors: bool = False,
        target_rel_path: str | None = None,
    ) -> list[str]:
        """Collect bounded, target-relevant partial-scan or incompleteness flags."""
        reasons: list[str] = []
        if target_rel_path is not None:
            indexed_mod = snap.modules_by_path.get(target_rel_path)
            if indexed_mod is not None:
                if include_symbols and indexed_mod.symbols_truncated:
                    if snap.symbols_truncated:
                        reasons.append(f"symbol_limit={eff_index_symbols}")
                    if snap.per_file_symbols_truncated or not snap.symbols_truncated:
                        reasons.append(f"per_file_symbol_limit={eff_symbols_per_file}")
                if include_parse_errors and indexed_mod.parse_error:
                    reasons.append("parse_errors=1")
                return reasons
            if snap.files_truncated:
                reasons.append(f"file_limit={eff_file_cap}")
            if snap.nodes_truncated:
                reasons.append(f"graph_node_limit={eff_node_cap}")
            if snap.deadline_reached:
                reasons.append(f"deadline={eff_deadline}s")
            if include_skipped_unreadable and any(
                p == target_rel_path for p, _ in snap.skipped_unreadable
            ):
                reasons.append("skipped_files=1")
            return reasons

        if snap.files_truncated:
            reasons.append(f"file_limit={eff_file_cap}")
        if snap.nodes_truncated:
            reasons.append(f"graph_node_limit={eff_node_cap}")
        if include_edges and snap.edges_truncated:
            reasons.append(f"graph_edge_limit={eff_edge_cap}")
        if include_symbols and snap.symbols_truncated:
            reasons.append(f"symbol_limit={eff_index_symbols}")
        if include_symbols and snap.per_file_symbols_truncated:
            reasons.append(f"per_file_symbol_limit={eff_symbols_per_file}")
        if snap.deadline_reached:
            reasons.append(f"deadline={eff_deadline}s")
        if include_skipped_unreadable and snap.skipped_unreadable:
            reasons.append(f"skipped_files={len(snap.skipped_unreadable)}")
        if include_parse_errors:
            parse_err_count = sum(1 for m in snap.modules_by_path.values() if m.parse_error)
            if parse_err_count:
                reasons.append(f"parse_errors={parse_err_count}")
        return reasons

    def _resolve_optional_rel_file(raw_file_part: str) -> str | None:
        cleaned = raw_file_part.strip()
        if not cleaned:
            return None
        try:
            resolved = resolve_workspace_path(resolved_workdir, cleaned)
            return _to_rel_posix(resolved, resolved_workdir)
        except (PathSecurityError, OSError, ValueError):
            return None

    def _format_not_found_error(
        exc: FileNotFoundError,
        snap: RepoIndexSnapshot | None,
        *,
        include_symbols: bool,
        target_rel_path: str | None = None,
    ) -> str:
        if snap is None:
            return _safe_error(exc, "not_found")
        reasons = _partial_reasons(
            snap,
            include_symbols=include_symbols,
            include_skipped_unreadable=True,
            include_parse_errors=include_symbols,
            target_rel_path=target_rel_path,
        )
        if not reasons:
            return _safe_error(exc, "not_found")
        base = str(exc).strip()
        kind_label = "symbol" if include_symbols else "target"
        return _format_error_text(
            f"{base} Incomplete index scan ({', '.join(reasons)}); "
            f"the requested {kind_label} may have been omitted from the index."
        )

    def _build_index_with_context(
        search_root: Path,
        *,
        only_file: Path | None = None,
    ) -> tuple[
        RepoIndexSnapshot,
        dict[str, _ParsedRawFile],
        dict[str, dict[tuple[str, int, int], str]],
    ]:
        started = time.monotonic()
        search_root_rel = (
            _to_rel_posix(only_file, resolved_workdir)
            if only_file is not None
            else _to_rel_posix(search_root, resolved_workdir)
        )

        py_candidates: list[Path] = []
        files_truncated = False
        nodes_truncated = False
        deadline_reached = False

        if only_file is not None:
            if (time.monotonic() - started) > eff_deadline:
                deadline_reached = True
            else:
                py_candidates.append(only_file)
        else:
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
            nodes_truncated = True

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
                with cache_lock:
                    parsed_cache.pop(rel_path, None)
                continue

            if st.st_size > eff_bytes_cap:
                skipped_unreadable.append((rel_path, f"oversized (>{eff_bytes_cap} bytes)"))
                with cache_lock:
                    parsed_cache.pop(rel_path, None)
                continue

            parsed: _ParsedRawFile | None = None
            seen_cached: _ParsedRawFile | None = None
            initial_fp = _stat_fingerprint(st)
            with cache_lock:
                seen_cached = parsed_cache.get(rel_path)
                if seen_cached is not None and _entry_fingerprint(seen_cached) == initial_fp:
                    parsed_cache.move_to_end(rel_path)
                    parsed = seen_cached

            if parsed is None:
                try:
                    source = _read_text_safely(fpath, rel_path, resolved_workdir, eff_bytes_cap)
                except (PathSecurityError, FileNotFoundError, IsADirectoryError, ValueError, OSError) as exc:
                    reason = "binary_or_encoding_error" if isinstance(exc, ValueError) else type(exc).__name__
                    skipped_unreadable.append((rel_path, reason))
                    with cache_lock:
                        parsed_cache.pop(rel_path, None)
                    continue

                (
                    raw_imps,
                    raw_syms,
                    file_syms_trunc,
                    parse_err,
                    raw_scopes,
                    raw_bindings,
                    raw_refs,
                    lit_all,
                    dyn_all,
                    file_refs_trunc,
                    file_binds_trunc,
                ) = _extract_raw_file_ast(
                    source,
                    rel_path,
                    max_symbols_per_file=eff_symbols_per_file,
                    max_refs_per_file=eff_refs_per_file,
                    max_bindings_per_file=eff_bindings_per_file,
                )
                parsed = _ParsedRawFile(
                    rel_path=rel_path,
                    mtime_ns=st.st_mtime_ns,
                    ctime_ns=st.st_ctime_ns,
                    size=st.st_size,
                    raw_imports=raw_imps,
                    raw_symbols=raw_syms,
                    symbols_truncated=file_syms_trunc,
                    parse_error=parse_err,
                    raw_scopes=raw_scopes,
                    raw_bindings=raw_bindings,
                    raw_refs=raw_refs,
                    literal_all=lit_all,
                    all_is_dynamic=dyn_all,
                    refs_truncated=file_refs_trunc,
                    bindings_truncated=file_binds_trunc,
                )
                _reconcile_cache_insert(fpath, rel_path, parsed, seen_cached)

            mod_name, pkg_name, sr_rel, is_pkg, pkg_kind = _classify_module_location(
                fpath, source_roots, resolved_workdir
            )
            preliminary_modules[rel_path] = (mod_name, pkg_name, sr_rel, is_pkg, pkg_kind, parsed)

        # Prune stale cache entries belonging to deleted files under scope
        live_set = set(preliminary_modules)
        if only_file is None:
            prefix = "" if search_root_rel == "." else f"{search_root_rel}/"
            with cache_lock:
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
        symbols_by_id: dict[str, SymbolRecord] = {}
        parsed_by_path: dict[str, _ParsedRawFile] = {}
        id_by_key_by_path: dict[str, dict[tuple[str, int, int], str]] = {}
        raw_edge_map: dict[tuple[str, str], tuple[Literal["local", "ambiguous"], str]] = {}
        edges_truncated = False
        symbols_truncated = False
        per_file_symbols_truncated = False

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

            if parsed.symbols_truncated:
                per_file_symbols_truncated = True

            all_mod_symbols, sym_id_key_map = _build_module_symbols(
                parsed.raw_symbols,
                rel_path,
                mod_name,
                pkg_kind,
            )
            parsed_by_path[rel_path] = parsed
            id_by_key_by_path[rel_path] = sym_id_key_map
            kept_mod_symbols: list[SymbolRecord] = []
            mod_syms_trunc = parsed.symbols_truncated
            for sym in all_mod_symbols:
                if len(symbols_by_id) >= eff_index_symbols:
                    symbols_truncated = True
                    mod_syms_trunc = True
                    break
                symbols_by_id[sym.symbol_id] = sym
                kept_mod_symbols.append(sym)

            modules_by_path[rel_path] = ModuleRecord(
                rel_path=rel_path,
                module_name=mod_name,
                package_name=pkg_name,
                source_root=sr_rel,
                is_package=is_pkg,
                package_kind=pkg_kind,
                imports=tuple(resolved_imports),
                symbols=tuple(kept_mod_symbols),
                symbols_truncated=mod_syms_trunc,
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

        snap = RepoIndexSnapshot(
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
            symbols_by_id=symbols_by_id,
            symbols_truncated=symbols_truncated,
            per_file_symbols_truncated=per_file_symbols_truncated,
            nodes_truncated=nodes_truncated,
        )
        return snap, parsed_by_path, id_by_key_by_path

    def _build_index(search_root: Path, *, only_file: Path | None = None) -> RepoIndexSnapshot:
        snap, _parsed, _id_map = _build_index_with_context(search_root, only_file=only_file)
        return snap

    def _resolve_symbol_query(full_snap: RepoIndexSnapshot, raw_symbol: str) -> SymbolRecord:
        """Resolve a symbol target to one canonical SymbolRecord or fail with explicit ambiguity."""
        if not isinstance(raw_symbol, str):
            raise ValueError("Error [invalid_arguments]: symbol must be a string.")
        cleaned = raw_symbol.strip()
        if not cleaned:
            raise ValueError("Error [invalid_arguments]: symbol must not be empty.")
        if "\x00" in cleaned or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
            raise PathSecurityError("Error [path_security]: symbol contains invalid control characters.")
        if len(cleaned) > MAX_SYMBOL_TARGET_CHARS:
            raise ValueError(
                f"Error [invalid_arguments]: symbol exceeds maximum length of {MAX_SYMBOL_TARGET_CHARS} characters."
            )

        if "::" in cleaned:
            file_part = cleaned.split("::", 1)[0]
            if file_part:
                resolve_workspace_path(resolved_workdir, file_part)
            exact = full_snap.symbols_by_id.get(cleaned)
            if exact is not None:
                return exact
            prefix = f"{cleaned}#"
            line_variants = sorted(
                (sym for sid, sym in full_snap.symbols_by_id.items() if sid.startswith(prefix)),
                key=lambda s: (s.rel_path, s.lineno, s.symbol_id),
            )
            if len(line_variants) == 1:
                return line_variants[0]
            if len(line_variants) > 1:
                listed = ", ".join(s.symbol_id for s in line_variants[:10])
                extra = f" (+{len(line_variants) - 10} more)" if len(line_variants) > 10 else ""
                raise ValueError(
                    f"Error [invalid_arguments]: ambiguous symbol '{cleaned}' matches {len(line_variants)} definitions: "
                    f"{listed}{extra}. Specify an exact symbol_id instead."
                )
            raise FileNotFoundError(
                f"Error [not_found]: symbol '{cleaned}' was not found in the workspace index."
            )

        all_syms = list(full_snap.symbols_by_id.values())
        for matcher in (
            lambda s: s.canonical_qname == cleaned,
            lambda s: s.qualname == cleaned,
            lambda s: s.name == cleaned,
        ):
            hits = sorted(
                (s for s in all_syms if matcher(s)),
                key=lambda s: (s.rel_path, s.lineno, s.symbol_id),
            )
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                listed = ", ".join(s.symbol_id for s in hits[:10])
                extra = f" (+{len(hits) - 10} more)" if len(hits) > 10 else ""
                raise ValueError(
                    f"Error [invalid_arguments]: ambiguous symbol '{cleaned}' matches {len(hits)} definitions: "
                    f"{listed}{extra}. Specify an exact symbol_id instead."
                )

        raise FileNotFoundError(
            f"Error [not_found]: symbol '{cleaned}' was not found in the workspace index."
        )

    def _collect_symbol_references(
        full_snap: RepoIndexSnapshot,
        parsed_by_path: dict[str, _ParsedRawFile],
        id_by_key_by_path: dict[str, dict[tuple[str, int, int], str]],
        target_sym: SymbolRecord,
        caller_paths: list[str],
    ) -> tuple[
        list[SymbolReferenceRecord],
        list[SymbolReferenceRecord],
        list[SymbolReferenceRecord],
        list[SymbolReferenceRecord],
        bool,
        bool,
        bool,
        bool,
    ]:
        """Lazily resolve lexical, imported, re-exported, and attribute refs for target_sym."""
        started = time.monotonic()
        total_processed_refs = 0
        refs_truncated = False
        per_file_refs_truncated = False
        per_file_bindings_truncated = False
        deadline_reached = False

        confirmed: list[SymbolReferenceRecord] = []
        ambiguous: list[SymbolReferenceRecord] = []
        heuristic: list[SymbolReferenceRecord] = []
        unresolved: list[SymbolReferenceRecord] = []

        # Precompute per-module symbol lookup & scope binding tables cleanly
        mod_top_syms: dict[str, dict[str, tuple[SymbolRecord, ...]]] = {}
        cls_children_syms: dict[str, dict[str, tuple[SymbolRecord, ...]]] = {}
        for mod_path, mod_rec in full_snap.modules_by_path.items():
            top_mut: dict[str, list[SymbolRecord]] = {}
            for sym in mod_rec.symbols:
                if sym.parent_symbol_id is None:
                    top_mut.setdefault(sym.name, []).append(sym)
                else:
                    cls_children_syms.setdefault(sym.parent_symbol_id, {}).setdefault(sym.name, ())
            mod_top_syms[mod_path] = {k: tuple(v) for k, v in top_mut.items()}

        cls_children_mut: dict[str, dict[str, list[SymbolRecord]]] = {}
        for sym in full_snap.symbols_by_id.values():
            if sym.parent_symbol_id is not None:
                cls_children_mut.setdefault(sym.parent_symbol_id, {}).setdefault(sym.name, []).append(sym)
        cls_children_syms = {
            pid: {name: tuple(lst) for name, lst in inner.items()}
            for pid, inner in cls_children_mut.items()
        }

        # Pre-index per-file scope binding maps
        file_scope_tables: dict[str, dict[str, Any]] = {}
        for mpath, parsed in parsed_by_path.items():
            scope_locals: dict[int, set[str]] = {}
            scope_local_non_imports: dict[int, set[str]] = {}
            scope_globals: dict[int, set[str]] = {}
            scope_nonlocals: dict[int, set[str]] = {}
            scope_imports: dict[int, dict[str, list[_RawScopeBinding]]] = {}
            scope_stars: dict[int, list[_RawScopeBinding]] = {}
            for b in parsed.raw_bindings:
                if b.kind == "global":
                    scope_globals.setdefault(b.scope_id, set()).add(b.name)
                elif b.kind == "nonlocal":
                    scope_nonlocals.setdefault(b.scope_id, set()).add(b.name)
                elif b.kind in {"import", "from_import"}:
                    if b.import_name == "*":
                        scope_stars.setdefault(b.scope_id, []).append(b)
                    else:
                        scope_locals.setdefault(b.scope_id, set()).add(b.name)
                        scope_imports.setdefault(b.scope_id, {}).setdefault(b.name, []).append(b)
                else:
                    scope_locals.setdefault(b.scope_id, set()).add(b.name)
                    scope_local_non_imports.setdefault(b.scope_id, set()).add(b.name)
            file_scope_tables[mpath] = {
                "locals": scope_locals,
                "non_imports": scope_local_non_imports,
                "globals": scope_globals,
                "nonlocals": scope_nonlocals,
                "imports": scope_imports,
                "stars": scope_stars,
            }

        def _base_dotted_for_import(mod_rec: ModuleRecord, level: int, raw_mod: str) -> str | None:
            if level > 0:
                pkg_parts = tuple(mod_rec.package_name.split(".")) if mod_rec.package_name else ()
                if (level - 1) >= len(pkg_parts):
                    return None
                base_parts = pkg_parts[: len(pkg_parts) - (level - 1)]
                mod_parts = tuple(raw_mod.split(".")) if raw_mod else ()
                return ".".join((*base_parts, *mod_parts))
            return raw_mod

        reexport_memo: dict[tuple[str, str], tuple[str, tuple[str, ...], tuple[str, ...], str]] = {}

        def _resolve_module_member(
            mod_path: str,
            member_name: str,
            hop: int = 0,
            visited: frozenset[tuple[str, str]] = frozenset(),
        ) -> tuple[str, tuple[str, ...], tuple[str, ...], str]:
            """Resolve `mod.member_name` conservatively across definitions, submodules, and <=4 re-export hops."""
            nonlocal per_file_bindings_truncated
            if hop == 0 and (mod_path, member_name) in reexport_memo:
                return reexport_memo[(mod_path, member_name)]
            if hop > MAX_REEXPORT_HOPS:
                return ("ambiguous", (), (), "reexport_hop_limit")
            if (mod_path, member_name) in visited:
                return ("ambiguous", (), (), "reexport_cycle")

            mod_rec = full_snap.modules_by_path.get(mod_path)
            parsed = parsed_by_path.get(mod_path)
            if mod_rec is None or parsed is None:
                return ("missing", (), (), "")
            mod_bindings_trunc = parsed.bindings_truncated
            if mod_bindings_trunc:
                per_file_bindings_truncated = True

            direct_syms = mod_top_syms.get(mod_path, {}).get(member_name, ())
            sub_dotted = f"{mod_rec.module_name}.{member_name}" if mod_rec.module_name else member_name
            sub_paths = full_snap.module_to_paths.get(sub_dotted, ()) if mod_rec.is_package else ()

            if direct_syms and sub_paths:
                res = (
                    "ambiguous",
                    tuple(s.symbol_id for s in direct_syms),
                    sub_paths,
                    "submodule_or_package_init_symbol",
                )
                if hop == 0:
                    reexport_memo[(mod_path, member_name)] = res
                return res

            if direct_syms:
                if (
                    len(direct_syms) == 1
                    and not direct_syms[0].is_conditional
                    and not direct_syms[0].is_duplicate_in_scope
                    and not mod_bindings_trunc
                ):
                    res = ("confirmed", (direct_syms[0].symbol_id,), (), "direct_module_member")
                elif mod_bindings_trunc:
                    res = (
                        "ambiguous",
                        tuple(s.symbol_id for s in direct_syms),
                        (),
                        "direct_module_member; bindings_truncated",
                    )
                else:
                    res = (
                        "ambiguous",
                        tuple(s.symbol_id for s in direct_syms),
                        (),
                        "conditional_or_duplicate_member",
                    )
                if hop == 0:
                    reexport_memo[(mod_path, member_name)] = res
                return res

            tbl = file_scope_tables[mod_path]
            reexports = tbl["imports"].get(0, {}).get(member_name, [])
            if reexports:
                acc_ids: list[str] = []
                acc_mods: list[str] = []
                statuses: list[str] = []
                details: list[str] = []
                for b in reexports:
                    if b.kind == "import":
                        tgt_mod_name = b.module if b.has_alias else b.module.split(".", 1)[0]
                        tgt_paths = full_snap.module_to_paths.get(tgt_mod_name, ())
                        if tgt_paths:
                            acc_mods.extend(tgt_paths)
                            statuses.append("module" if len(tgt_paths) == 1 else "ambiguous")
                            details.append("reexported_module_alias" if b.has_alias else "reexported_module_import")
                        continue
                    base_dot = _base_dotted_for_import(mod_rec, b.level, b.module)
                    if not base_dot:
                        continue
                    sub_dot = f"{base_dot}.{b.import_name}"
                    sub_imp_paths = full_snap.module_to_paths.get(sub_dot, ())
                    base_paths = full_snap.module_to_paths.get(base_dot, ())
                    if len(base_paths) == 1:
                        st, tids, tmods, det = _resolve_module_member(
                            base_paths[0],
                            b.import_name,
                            hop + 1,
                            visited | {(mod_path, member_name)},
                        )
                        if tids or tmods or st in {"ambiguous", "unresolved"}:
                            acc_ids.extend(tids)
                            acc_mods.extend(tmods)
                            statuses.append(st)
                            details.append("reexport_chain" if hop == 0 and st == "confirmed" else (det or "reexport_chain"))
                            continue
                    elif len(base_paths) > 1:
                        statuses.append("ambiguous")
                        details.append("duplicate_module_name")
                        continue
                    if sub_imp_paths:
                        acc_mods.extend(sub_imp_paths)
                        statuses.append("module" if len(sub_imp_paths) == 1 else "ambiguous")
                        details.append("reexported_submodule")

                if acc_ids or acc_mods or statuses:
                    if sub_paths:
                        acc_mods.extend(sub_paths)
                        statuses.append("ambiguous")
                        details.insert(0, "submodule_or_package_init_symbol")
                    uniq_ids = tuple(dict.fromkeys(acc_ids))
                    uniq_mods = tuple(dict.fromkeys(acc_mods))
                    if (
                        len(statuses) == 1
                        and statuses[0] in {"confirmed", "module"}
                        and len(uniq_ids) <= 1
                        and len(uniq_mods) <= 1
                        and not mod_bindings_trunc
                    ):
                        final_st = statuses[0]
                    elif any(s == "unresolved" for s in statuses) and not sub_paths:
                        final_st = "unresolved" if all(s == "unresolved" for s in statuses) else "ambiguous"
                    else:
                        final_st = "ambiguous"
                    det_text = details[0] if details else "reexport_chain"
                    if mod_bindings_trunc and "bindings_truncated" not in det_text:
                        det_text = f"{det_text}; bindings_truncated"
                    res = (final_st, uniq_ids, uniq_mods, det_text)
                    if hop == 0:
                        reexport_memo[(mod_path, member_name)] = res
                    return res

            # Fallback to module-level star imports
            stars = tbl["stars"].get(0, [])
            if stars:
                star_ids: list[str] = []
                saw_dynamic_star = False
                for sb in stars:
                    base_dot = _base_dotted_for_import(mod_rec, sb.level, sb.module)
                    if not base_dot:
                        continue
                    star_paths = full_snap.module_to_paths.get(base_dot, ())
                    if len(star_paths) != 1:
                        saw_dynamic_star = True
                        continue
                    sp = star_paths[0]
                    sp_parsed = parsed_by_path.get(sp)
                    if sp_parsed is None:
                        continue
                    if sp_parsed.literal_all is not None:
                        if member_name in sp_parsed.literal_all:
                            st, tids, _tmods, _det = _resolve_module_member(
                                sp,
                                member_name,
                                hop + 1,
                                visited | {(mod_path, member_name)},
                            )
                            star_ids.extend(tids)
                    else:
                        saw_dynamic_star = True
                        # Candidate member exists in unchecked star target -> only ambiguous/unresolved
                        cand_syms = mod_top_syms.get(sp, {}).get(member_name, ())
                        star_ids.extend(s.symbol_id for s in cand_syms)
                uniq_star = tuple(dict.fromkeys(star_ids))
                if uniq_star:
                    det_star = "dynamic_star_import" if saw_dynamic_star else "star_import_literal_all"
                    if sub_paths:
                        det_star = "submodule_or_package_init_symbol"
                    res = (
                        "unresolved" if (saw_dynamic_star and not sub_paths) else "ambiguous",
                        uniq_star,
                        sub_paths,
                        det_star,
                    )
                    if hop == 0:
                        reexport_memo[(mod_path, member_name)] = res
                    return res

            if sub_paths:
                res = (
                    "ambiguous" if (mod_bindings_trunc or len(sub_paths) != 1) else "module",
                    (),
                    sub_paths,
                    "submodule_or_package_init_symbol; bindings_truncated" if mod_bindings_trunc else "package_submodule",
                )
                if hop == 0:
                    reexport_memo[(mod_path, member_name)] = res
                return res

            res = ("missing", (), (), "")
            if hop == 0:
                reexport_memo[(mod_path, member_name)] = res
            return res

        def _resolve_scope_name(
            caller_path: str,
            start_scope_id: int,
            name: str,
        ) -> tuple[str, int, tuple[_RawScopeBinding, ...]]:
            """Walk lexical scope frames matching Python scoping (class-scope skipping, global, nonlocal)."""
            parsed = parsed_by_path[caller_path]
            frames = parsed.raw_scopes
            tbl = file_scope_tables[caller_path]
            origin_kind = frames[start_scope_id].scope_kind

            if start_scope_id != 0 and name in tbl["globals"].get(start_scope_id, ()):
                cur_imp = tuple(tbl["imports"].get(0, {}).get(name, ()))
                if name in tbl["non_imports"].get(0, ()):
                    return ("module_def", 0, ())
                if cur_imp:
                    return ("import", 0, cur_imp)
                return ("unbound", 0, ())

            if start_scope_id != 0 and name in tbl["nonlocals"].get(start_scope_id, ()):
                return ("shadowed_by_local", start_scope_id, ())

            cur: int | None = start_scope_id
            while cur is not None:
                frame = frames[cur]
                if cur != start_scope_id and frame.is_class_scope and origin_kind in {"function", "comprehension"}:
                    cur = frame.parent_scope_id
                    continue
                if cur != 0 and cur != start_scope_id and name in tbl["globals"].get(cur, ()):
                    cur = 0
                    continue

                if name in tbl["locals"].get(cur, ()):
                    if cur != 0:
                        if name in tbl["non_imports"].get(cur, ()):
                            # Check for self/cls param binding on enclosing method
                            if (
                                frame.scope_kind == "function"
                                and frame.first_param_name == name
                                and frame.parent_scope_id is not None
                                and frames[frame.parent_scope_id].is_class_scope
                            ):
                                return ("self_or_cls", cur, ())
                            return ("local_sym_or_shadow", cur, ())
                        imp_b = tuple(tbl["imports"].get(cur, {}).get(name, ()))
                        if imp_b:
                            return ("import", cur, imp_b)
                    else:
                        if name in tbl["non_imports"].get(0, ()):
                            return ("module_def", 0, ())
                        imp_b = tuple(tbl["imports"].get(0, {}).get(name, ()))
                        if imp_b:
                            return ("import", 0, imp_b)

                cur = frame.parent_scope_id
            return ("unbound", 0, ())

        def _resolve_class_bases(cls_sym: SymbolRecord) -> tuple[list[SymbolRecord], bool, bool, bool]:
            """Resolve base class expressions from cls_sym's enclosing scope.

            Returns (base_syms, saw_unknown, saw_uncertain, saw_bindings_truncated).
            """
            nonlocal per_file_bindings_truncated
            parsed = parsed_by_path.get(cls_sym.rel_path)
            if parsed is None:
                return [], False, False, False
            mod_bindings_trunc = parsed.bindings_truncated
            if mod_bindings_trunc:
                per_file_bindings_truncated = True
            if not cls_sym.bases:
                return [], False, mod_bindings_trunc, mod_bindings_trunc

            # Locate the scope enclosing this ClassDef
            cls_scope_frame = next(
                (
                    f
                    for f in parsed.raw_scopes
                    if f.is_class_scope and f.qualname == cls_sym.qualname and f.lineno == cls_sym.lineno
                ),
                None,
            )
            parent_sid = cls_scope_frame.parent_scope_id if cls_scope_frame and cls_scope_frame.parent_scope_id is not None else 0

            base_syms: list[SymbolRecord] = []
            saw_unknown = False
            saw_uncertain = mod_bindings_trunc
            saw_trunc = mod_bindings_trunc
            for base_expr in cls_sym.bases:
                cleaned_b = base_expr.split("[", 1)[0].strip()
                parts = cleaned_b.split(".") if cleaned_b else []
                if not parts or not all(p.isidentifier() for p in parts):
                    saw_unknown = True
                    continue
                root = parts[0]
                chain = tuple(parts[1:])
                kind_r, _r_sid, bnds = _resolve_scope_name(cls_sym.rel_path, parent_sid, root)
                if kind_r == "module_def" and not chain:
                    cands = [s for s in mod_top_syms.get(cls_sym.rel_path, {}).get(root, ()) if s.kind == "class"]
                    if cands:
                        base_syms.extend(cands)
                        if len(cands) > 1 or cands[0].is_conditional or cands[0].is_duplicate_in_scope:
                            saw_uncertain = True
                    else:
                        saw_unknown = True
                elif kind_r == "import" and bnds:
                    resolved_base = _resolve_import_chain(cls_sym.rel_path, bnds, chain)
                    if resolved_base[0] != "confirmed":
                        saw_uncertain = True
                    if "bindings_truncated" in resolved_base[2]:
                        saw_trunc = True
                    added_cls = False
                    for cand_id in resolved_base[1]:
                        cand_sym = full_snap.symbols_by_id.get(cand_id)
                        if cand_sym is not None and cand_sym.kind == "class":
                            base_syms.append(cand_sym)
                            added_cls = True
                    if not added_cls or resolved_base[0] in {"unresolved", "heuristic_attr", "missing"}:
                        saw_unknown = True
                else:
                    saw_unknown = True
            return base_syms, saw_unknown, saw_uncertain, saw_trunc

        class_member_memo: dict[tuple[str, str], tuple[str, tuple[str, ...], str]] = {}

        def _resolve_class_member(
            cls_sym: SymbolRecord,
            member_name: str,
            hop: int = 0,
            visited: frozenset[str] = frozenset(),
        ) -> tuple[str, tuple[str, ...], str]:
            """Resolve `Cls.member` across local class hierarchy up to MAX_MRO_HOPS."""
            nonlocal per_file_bindings_truncated
            if hop == 0 and (cls_sym.symbol_id, member_name) in class_member_memo:
                return class_member_memo[(cls_sym.symbol_id, member_name)]
            if cls_sym.symbol_id in visited:
                return ("ambiguous", (), "inheritance_cycle")
            if hop > MAX_MRO_HOPS:
                return ("heuristic_attr", (), "inheritance_hop_limit")

            cls_parsed = parsed_by_path.get(cls_sym.rel_path)
            cls_bindings_trunc = bool(cls_parsed is not None and cls_parsed.bindings_truncated)
            if cls_bindings_trunc:
                per_file_bindings_truncated = True

            direct = cls_children_syms.get(cls_sym.symbol_id, {}).get(member_name, ())
            if direct:
                if (
                    len(direct) == 1
                    and not direct[0].is_conditional
                    and not direct[0].is_duplicate_in_scope
                    and not cls_bindings_trunc
                ):
                    res = ("confirmed", (direct[0].symbol_id,), "class_member")
                elif cls_bindings_trunc:
                    res = (
                        "ambiguous",
                        tuple(s.symbol_id for s in direct),
                        "class_member; bindings_truncated",
                    )
                else:
                    res = ("ambiguous", tuple(s.symbol_id for s in direct), "conditional_or_duplicate_class_member")
                if hop == 0:
                    class_member_memo[(cls_sym.symbol_id, member_name)] = res
                return res

            bases, saw_unknown_base, saw_uncertain_base, saw_trunc_base = _resolve_class_bases(cls_sym)
            matched_ids: list[str] = []
            matched_ambig = saw_uncertain_base or cls_bindings_trunc
            saw_unknown_descendant = saw_unknown_base
            saw_trunc_descendant = saw_trunc_base or cls_bindings_trunc
            for b_sym in bases:
                st, bids, bdet = _resolve_class_member(
                    b_sym, member_name, hop + 1, visited | {cls_sym.symbol_id}
                )
                if "bindings_truncated" in bdet:
                    saw_trunc_descendant = True
                if bids:
                    matched_ids.extend(bids)
                    if st != "confirmed":
                        matched_ambig = True
                elif st in {"ambiguous", "heuristic_attr"}:
                    matched_ambig = True
                    if st == "heuristic_attr":
                        saw_unknown_descendant = True

            uniq_ids = tuple(dict.fromkeys(matched_ids))
            if uniq_ids:
                if len(uniq_ids) == 1 and not matched_ambig and not saw_unknown_descendant:
                    res = ("confirmed", uniq_ids, "inherited_class_member")
                else:
                    det_text = (
                        "inherited_class_member; bindings_truncated"
                        if saw_trunc_descendant and not saw_unknown_descendant and len(uniq_ids) == 1
                        else (
                            "multiple_or_partial_inheritance; bindings_truncated"
                            if saw_trunc_descendant
                            else "multiple_or_partial_inheritance"
                        )
                    )
                    res = ("ambiguous", uniq_ids, det_text)
                if hop == 0:
                    class_member_memo[(cls_sym.symbol_id, member_name)] = res
                return res

            if saw_unknown_descendant:
                det_unk = "unknown_base_class; bindings_truncated" if saw_trunc_descendant else "unknown_base_class"
                res = ("heuristic_attr", (), det_unk)
                if hop == 0:
                    class_member_memo[(cls_sym.symbol_id, member_name)] = res
                return res

            if matched_ambig:
                det_amb = "uncertain_inheritance; bindings_truncated" if saw_trunc_descendant else "uncertain_inheritance"
                res = ("ambiguous", (), det_amb)
                if hop == 0:
                    class_member_memo[(cls_sym.symbol_id, member_name)] = res
                return res

            res = ("missing", (), "")
            if hop == 0:
                class_member_memo[(cls_sym.symbol_id, member_name)] = res
            return res

        def _resolve_import_chain(
            caller_path: str,
            bindings: tuple[_RawScopeBinding, ...],
            attr_chain: tuple[str, ...],
        ) -> tuple[str, tuple[str, ...], str]:
            """Resolve an imported identifier plus optional attribute chain cleanly."""
            caller_mod = full_snap.modules_by_path[caller_path]
            all_ids: list[str] = []
            statuses: list[str] = []
            details: list[str] = []

            def _resolve_attr_on_modules(
                mod_paths: tuple[str, ...],
                *,
                force_ambiguous_detail: str | None = None,
            ) -> None:
                if not mod_paths or not attr_chain:
                    return
                if len(mod_paths) != 1:
                    statuses.append("ambiguous")
                    details.append(force_ambiguous_detail or "duplicate_module_name")
                    for mp in mod_paths:
                        mst, mids, _tm, _dt = _resolve_module_member(mp, attr_chain[0])
                        if len(attr_chain) == 1:
                            all_ids.extend(mids)
                        elif len(attr_chain) == 2 and len(mids) == 1:
                            cls_sym = full_snap.symbols_by_id.get(mids[0])
                            if cls_sym is not None and cls_sym.kind == "class":
                                _cst, cids, _cdet = _resolve_class_member(cls_sym, attr_chain[1])
                                all_ids.extend(cids)
                    return
                mst, mids, _tm, mdet = _resolve_module_member(mod_paths[0], attr_chain[0])
                if len(attr_chain) == 1 and mids:
                    all_ids.extend(mids)
                    final_mst = "ambiguous" if (force_ambiguous_detail and mst == "confirmed") else mst
                    statuses.append(final_mst)
                    details.append(force_ambiguous_detail or mdet or "imported_submodule_member")
                elif len(attr_chain) >= 2 and len(mids) == 1:
                    cls_sym = full_snap.symbols_by_id.get(mids[0])
                    if cls_sym is not None and cls_sym.kind == "class":
                        cst, cids, cdet = _resolve_class_member(cls_sym, attr_chain[1])
                        if len(attr_chain) == 2 and cids:
                            all_ids.extend(cids)
                            ok_conf = mst == "confirmed" and cst == "confirmed" and not force_ambiguous_detail
                            statuses.append("confirmed" if ok_conf else "ambiguous")
                            details.append(force_ambiguous_detail or cdet or "imported_class_attr")
                        elif len(attr_chain) > 2:
                            statuses.append("heuristic_attr")
                            details.append("chained_attr_unknown_receiver")
                    else:
                        statuses.append("heuristic_attr")
                        details.append("chained_attr_unknown_receiver")

            eff_binding_count = 0
            seen_unaliased_import_bases: set[str] = set()
            for b in bindings:
                if b.kind == "import":
                    mod_base = b.module if b.has_alias else b.module.split(".", 1)[0]
                    if not b.has_alias:
                        if mod_base in seen_unaliased_import_bases:
                            continue
                        seen_unaliased_import_bases.add(mod_base)
                    eff_binding_count += 1
                    if not attr_chain:
                        continue
                    # Find longest module prefix matching an indexed workspace module
                    matched_prefix_len: int | None = None
                    matched_mod_paths: tuple[str, ...] = ()
                    for plen in range(len(attr_chain), -1, -1):
                        cand_dot = ".".join((mod_base, *attr_chain[:plen]))
                        cpaths = full_snap.module_to_paths.get(cand_dot, ())
                        if cpaths:
                            matched_prefix_len = plen
                            matched_mod_paths = cpaths
                            break
                    if matched_prefix_len is None or matched_prefix_len == len(attr_chain):
                        continue
                    rem_attrs = attr_chain[matched_prefix_len:]
                    if len(matched_mod_paths) != 1:
                        statuses.append("ambiguous")
                        details.append("duplicate_module_name")
                        for mp in matched_mod_paths:
                            st, tids, _tm, _dt = _resolve_module_member(mp, rem_attrs[0])
                            all_ids.extend(tids)
                        continue
                    mp = matched_mod_paths[0]
                    st, tids, _tm, det = _resolve_module_member(mp, rem_attrs[0])
                    if len(rem_attrs) == 1 and tids:
                        all_ids.extend(tids)
                        statuses.append(st)
                        details.append(det or "module_alias_attr")
                    elif len(rem_attrs) >= 2 and len(tids) == 1:
                        cls_sym = full_snap.symbols_by_id.get(tids[0])
                        if cls_sym is not None and cls_sym.kind == "class":
                            cst, cids, cdet = _resolve_class_member(cls_sym, rem_attrs[1])
                            if len(rem_attrs) == 2 and cids:
                                all_ids.extend(cids)
                                statuses.append("confirmed" if st == "confirmed" and cst == "confirmed" else "ambiguous")
                                details.append(cdet or "imported_class_attr")
                            elif len(rem_attrs) > 2:
                                statuses.append("heuristic_attr")
                                details.append("chained_attr_unknown_receiver")
                        else:
                            statuses.append("heuristic_attr")
                            details.append("chained_attr_unknown_receiver")
                else:
                    eff_binding_count += 1
                    # `from mod import X as alias`
                    base_dot = _base_dotted_for_import(caller_mod, b.level, b.module)
                    if not base_dot:
                        continue
                    base_paths = full_snap.module_to_paths.get(base_dot, ())
                    sub_dot = f"{base_dot}.{b.import_name}"
                    sub_paths = full_snap.module_to_paths.get(sub_dot, ())

                    if not base_paths:
                        # Namespace package (`pkg/sub.py` without `pkg/__init__.py`)
                        if sub_paths and attr_chain:
                            _resolve_attr_on_modules(sub_paths)
                        continue

                    if len(base_paths) != 1:
                        if not attr_chain:
                            found_bp_ids = False
                            for bp in base_paths:
                                _st, tids, _tm, _dt = _resolve_module_member(bp, b.import_name)
                                if tids:
                                    found_bp_ids = True
                                all_ids.extend(tids)
                            if found_bp_ids:
                                statuses.append("ambiguous")
                                details.append("duplicate_module_name")
                        else:
                            if sub_paths:
                                _resolve_attr_on_modules(sub_paths, force_ambiguous_detail="duplicate_module_name")
                            for bp in base_paths:
                                _st, tids, tmods, _dt = _resolve_module_member(bp, b.import_name)
                                for tid in tids:
                                    sym_obj = full_snap.symbols_by_id.get(tid)
                                    if sym_obj is not None and sym_obj.kind == "class" and len(attr_chain) == 1:
                                        _cst, cids, _cdet = _resolve_class_member(sym_obj, attr_chain[0])
                                        if cids:
                                            all_ids.extend(cids)
                                            statuses.append("ambiguous")
                                            details.append("duplicate_module_name")
                                if tmods:
                                    _resolve_attr_on_modules(tmods, force_ambiguous_detail="duplicate_module_name")
                        continue

                    st, tids, tmods, det = _resolve_module_member(base_paths[0], b.import_name)
                    if not attr_chain:
                        if tids:
                            all_ids.extend(tids)
                            statuses.append(st)
                            details.append(det or "from_import_binding")
                    else:
                        cand_mods = tuple(dict.fromkeys((*tmods, *sub_paths)))
                        collision_detail = (
                            "submodule_or_package_init_symbol"
                            if (tids and cand_mods) or st == "ambiguous"
                            else None
                        )
                        if tids:
                            for tid in tids:
                                sym_obj = full_snap.symbols_by_id.get(tid)
                                if sym_obj is not None and sym_obj.kind == "class":
                                    if len(attr_chain) == 1:
                                        cst, cids, cdet = _resolve_class_member(sym_obj, attr_chain[0])
                                        if cids:
                                            all_ids.extend(cids)
                                            ok_conf = (
                                                st == "confirmed"
                                                and cst == "confirmed"
                                                and not cand_mods
                                                and len(tids) == 1
                                            )
                                            statuses.append("confirmed" if ok_conf else "ambiguous")
                                            details.append(collision_detail or cdet or det)
                                    elif len(attr_chain) > 1 and not cand_mods:
                                        statuses.append("heuristic_attr")
                                        details.append("chained_attr_unknown_receiver")
                        if cand_mods:
                            mod_ambig_det = (
                                collision_detail
                                or (det if st == "ambiguous" else None)
                            )
                            _resolve_attr_on_modules(cand_mods, force_ambiguous_detail=mod_ambig_det)

            uniq_ids = tuple(dict.fromkeys(all_ids))
            if not uniq_ids:
                if statuses:
                    return (statuses[0], (), details[0] if details else "")
                return ("missing", (), "")
            if eff_binding_count == 1 and len(uniq_ids) == 1 and statuses == ["confirmed"]:
                return ("confirmed", uniq_ids, details[0])
            if all(s == "unresolved" for s in statuses):
                return ("unresolved", uniq_ids, details[0] if details else "dynamic_star_import")
            return ("ambiguous", uniq_ids, details[0] if details else "ambiguous_import_resolution")

        target_id = target_sym.symbol_id
        target_name = target_sym.name
        target_parent_cls = (
            full_snap.symbols_by_id.get(target_sym.parent_symbol_id)
            if target_sym.parent_symbol_id
            else None
        )

        caller_bindings_trunc = False

        def _record_hit(
            conf: ReferenceConfidence,
            ref_kind: ReferenceKind,
            c_path: str,
            c_mod_name: str,
            encl_sym_id: str | None,
            site: _RawRefSite,
            cands: tuple[str, ...],
            detail: str,
        ) -> None:
            eff_conf = conf
            eff_detail = detail
            # When scope bindings were truncated in caller_path, lexical non-shadowing cannot be proved.
            # Preserve confirmed only for explicit import statements whose binding itself was recorded
            # and whose resolution did not depend on incomplete re-export files.
            if caller_bindings_trunc and eff_conf == "confirmed" and site.expr_kind != "import":
                eff_conf = "ambiguous"
                eff_detail = f"{detail}; bindings_truncated" if detail else "bindings_truncated"
            rec = SymbolReferenceRecord(
                target_symbol_id=target_id if eff_conf == "confirmed" else None,
                candidate_symbol_ids=cands,
                source_path=c_path,
                source_module=c_mod_name,
                enclosing_symbol_id=encl_sym_id,
                lineno=site.lineno,
                col_offset=site.col_offset,
                ref_kind=ref_kind,
                confidence=eff_conf,
                expr_preview=site.expr_preview,
                detail=eff_detail,
            )
            if eff_conf == "confirmed":
                confirmed.append(rec)
            elif eff_conf == "ambiguous":
                ambiguous.append(rec)
            elif eff_conf == "heuristic_attr":
                heuristic.append(rec)
            else:
                unresolved.append(rec)

        for caller_path in sorted(caller_paths):
            if (time.monotonic() - started) > eff_deadline:
                deadline_reached = True
                break
            parsed = parsed_by_path.get(caller_path)
            caller_mod = full_snap.modules_by_path.get(caller_path)
            if parsed is None or caller_mod is None:
                continue
            if parsed.refs_truncated:
                per_file_refs_truncated = True
            caller_bindings_trunc = parsed.bindings_truncated
            if caller_bindings_trunc:
                per_file_bindings_truncated = True

            tbl = file_scope_tables[caller_path]
            id_map = id_by_key_by_path.get(caller_path, {})

            for site in parsed.raw_refs:
                if (time.monotonic() - started) > eff_deadline:
                    deadline_reached = True
                    break
                if total_processed_refs >= eff_index_refs:
                    refs_truncated = True
                    break
                total_processed_refs += 1

                frame = parsed.raw_scopes[site.scope_id]
                encl_id = id_map.get(frame.enclosing_sym_key) if frame.enclosing_sym_key else None

                # 1. Explicit dynamic / monkeypatch sites
                if site.dynamic_detail in {"getattr_call", "dynamic_import"}:
                    if site.dynamic_name_hint == target_name or (
                        site.dynamic_detail == "dynamic_import"
                        and target_sym.module_name
                        and site.dynamic_name_hint == target_sym.module_name
                    ):
                        _record_hit(
                            "unresolved",
                            site.expr_kind,
                            caller_path,
                            caller_mod.module_name,
                            encl_id,
                            site,
                            (target_id,),
                            site.dynamic_detail,
                        )
                    continue

                if site.is_monkeypatch_write:
                    # Monkeypatch write `mod.fn = wrapper` or `Cls.meth = ...`
                    if site.attr_chain and site.attr_chain[-1] == target_name:
                        _record_hit(
                            "unresolved",
                            "attribute",
                            caller_path,
                            caller_mod.module_name,
                            encl_id,
                            site,
                            (target_id,),
                            "monkeypatch_assign",
                        )
                    continue

                # 2. Import / reexport sites (`from mod import name`)
                if site.expr_kind == "import":
                    bnds = tuple(
                        b
                        for b in tbl["imports"].get(site.scope_id, {}).get(site.root_name, ())
                        if b.lineno == site.lineno
                    )
                    if not bnds:
                        continue
                    res_st, res_ids, res_det = _resolve_import_chain(caller_path, bnds, ())
                    if target_id in res_ids:
                        is_reexp = (
                            site.scope_id == 0
                            and (
                                caller_mod.is_package
                                or (parsed.literal_all is not None and site.root_name in parsed.literal_all)
                            )
                        )
                        final_rk: ReferenceKind = "reexport" if is_reexp else "import"
                        conf: ReferenceConfidence = (
                            "confirmed"
                            if res_st == "confirmed"
                            else ("unresolved" if res_st == "unresolved" else "ambiguous")
                        )
                        _record_hit(
                            conf,
                            final_rk,
                            caller_path,
                            caller_mod.module_name,
                            encl_id,
                            site,
                            res_ids,
                            res_det,
                        )
                    continue

                # 3. Unknown receiver expressions `get_obj().attr`
                if not site.root_name:
                    if site.attr_chain and site.attr_chain[-1] == target_name:
                        _record_hit(
                            "heuristic_attr",
                            site.expr_kind,
                            caller_path,
                            caller_mod.module_name,
                            encl_id,
                            site,
                            (target_id,),
                            "receiver_type_unknown",
                        )
                    continue

                # 4. Lexical resolution starting from site.root_name
                scope_res, res_sid, bnds = _resolve_scope_name(caller_path, site.scope_id, site.root_name)

                if scope_res == "self_or_cls":
                    encl_cls_sid = (
                        parsed.raw_scopes[res_sid].parent_scope_id
                    )
                    cls_key = parsed.raw_scopes[encl_cls_sid].enclosing_sym_key if encl_cls_sid is not None else None
                    cls_id = id_map.get(cls_key) if cls_key else None
                    cls_sym = full_snap.symbols_by_id.get(cls_id) if cls_id else None
                    if cls_sym is not None and len(site.attr_chain) == 1:
                        cst, cids, cdet = _resolve_class_member(cls_sym, site.attr_chain[0])
                        if target_id in cids:
                            conf = "confirmed" if cst == "confirmed" else "ambiguous"
                            _record_hit(
                                conf,
                                site.expr_kind,
                                caller_path,
                                caller_mod.module_name,
                                encl_id,
                                site,
                                cids,
                                "self_or_cls_" + cdet,
                            )
                            continue
                        if cst in {"heuristic_attr", "missing"} and site.attr_chain[0] == target_name:
                            _record_hit(
                                "heuristic_attr",
                                site.expr_kind,
                                caller_path,
                                caller_mod.module_name,
                                encl_id,
                                site,
                                (target_id,),
                                cdet or "self_or_cls_unverified",
                            )
                            continue
                    if site.attr_chain and site.attr_chain[-1] == target_name:
                        _record_hit(
                            "heuristic_attr",
                            site.expr_kind,
                            caller_path,
                            caller_mod.module_name,
                            encl_id,
                            site,
                            (target_id,),
                            "receiver_type_unknown",
                        )
                    continue

                if scope_res == "local_sym_or_shadow":
                    # Check if referring to a nested function/class defined in the same enclosing scope
                    enclosing_local_key = parsed.raw_scopes[res_sid].enclosing_sym_key
                    enclosing_local_id = (
                        id_map.get(enclosing_local_key) if enclosing_local_key is not None else None
                    )
                    if (
                        target_sym.rel_path == caller_path
                        and target_sym.parent_symbol_id == enclosing_local_id
                        and not site.attr_chain
                        and site.root_name == target_name
                    ):
                        rk = "constructor" if (site.expr_kind == "call" and target_sym.kind == "class") else site.expr_kind
                        _record_hit(
                            "ambiguous" if (target_sym.is_conditional or target_sym.is_duplicate_in_scope) else "confirmed",
                            rk,
                            caller_path,
                            caller_mod.module_name,
                            encl_id,
                            site,
                            (target_id,),
                            "nested_scope_ref",
                        )
                    elif site.attr_chain and site.attr_chain[-1] == target_name:
                        _record_hit(
                            "heuristic_attr",
                            site.expr_kind,
                            caller_path,
                            caller_mod.module_name,
                            encl_id,
                            site,
                            (target_id,),
                            "receiver_type_unknown",
                        )
                    continue

                if scope_res == "shadowed_by_local":
                    if site.attr_chain and site.attr_chain[-1] == target_name:
                        _record_hit(
                            "heuristic_attr",
                            site.expr_kind,
                            caller_path,
                            caller_mod.module_name,
                            encl_id,
                            site,
                            (target_id,),
                            "receiver_type_unknown",
                        )
                    continue

                if scope_res == "module_def":
                    same_syms = mod_top_syms.get(caller_path, {}).get(site.root_name, ())
                    # Also handle same-module class-body reference to sibling class attribute
                    if res_sid != 0 and parsed.raw_scopes[res_sid].is_class_scope:
                        ckey = parsed.raw_scopes[res_sid].enclosing_sym_key
                        cid = id_map.get(ckey) if ckey else None
                        same_syms = cls_children_syms.get(cid, {}).get(site.root_name, ()) if cid else ()
                    if not site.attr_chain:
                        cand_ids = tuple(s.symbol_id for s in same_syms)
                        if target_id in cand_ids:
                            conf = (
                                "confirmed"
                                if len(cand_ids) == 1 and not target_sym.is_conditional and not target_sym.is_duplicate_in_scope
                                else "ambiguous"
                            )
                            rk = "constructor" if (site.expr_kind == "call" and target_sym.kind == "class") else site.expr_kind
                            _record_hit(
                                conf,
                                rk,
                                caller_path,
                                caller_mod.module_name,
                                encl_id,
                                site,
                                cand_ids,
                                "same_module_direct",
                            )
                    else:
                        if len(same_syms) == 1 and same_syms[0].kind == "class" and len(site.attr_chain) == 1:
                            cst, cids, cdet = _resolve_class_member(same_syms[0], site.attr_chain[0])
                            if target_id in cids:
                                _record_hit(
                                    "confirmed" if cst == "confirmed" else "ambiguous",
                                    site.expr_kind,
                                    caller_path,
                                    caller_mod.module_name,
                                    encl_id,
                                    site,
                                    cids,
                                    cdet,
                                )
                                continue
                        if site.attr_chain[-1] == target_name:
                            _record_hit(
                                "heuristic_attr",
                                site.expr_kind,
                                caller_path,
                                caller_mod.module_name,
                                encl_id,
                                site,
                                (target_id,),
                                "receiver_type_unknown",
                            )
                    continue

                if scope_res == "import" and bnds:
                    res_st, res_ids, res_det = _resolve_import_chain(caller_path, bnds, site.attr_chain)
                    if target_id in res_ids:
                        all_cls = all(
                            full_snap.symbols_by_id.get(cid) is not None
                            and full_snap.symbols_by_id[cid].kind == "class"
                            for cid in res_ids
                        )
                        rk = "constructor" if (site.expr_kind == "call" and all_cls) else site.expr_kind
                        conf = (
                            "confirmed"
                            if res_st == "confirmed"
                            else ("unresolved" if res_st == "unresolved" else ("heuristic_attr" if res_st == "heuristic_attr" else "ambiguous"))
                        )
                        _record_hit(
                            conf,
                            rk,
                            caller_path,
                            caller_mod.module_name,
                            encl_id,
                            site,
                            res_ids,
                            res_det,
                        )
                    elif site.attr_chain and site.attr_chain[-1] == target_name and target_parent_cls is None:
                        pass
                    elif site.attr_chain and site.attr_chain[-1] == target_name and res_st in {"missing", "heuristic_attr"}:
                        _record_hit(
                            "heuristic_attr",
                            site.expr_kind,
                            caller_path,
                            caller_mod.module_name,
                            encl_id,
                            site,
                            (target_id,),
                            res_det or "receiver_type_unknown",
                        )
                    continue

                # Unbound identifier: check module star imports, else fallback attribute heuristic
                if not site.attr_chain and site.root_name == target_name:
                    stars = tbl["stars"].get(0, [])
                    for sb in stars:
                        base_dot = _base_dotted_for_import(caller_mod, sb.level, sb.module)
                        if not base_dot:
                            continue
                        star_paths = full_snap.module_to_paths.get(base_dot, ())
                        if len(star_paths) != 1:
                            continue
                        sp = star_paths[0]
                        sp_parsed = parsed_by_path.get(sp)
                        if sp_parsed is None:
                            continue
                        if sp_parsed.literal_all is not None:
                            if site.root_name not in sp_parsed.literal_all:
                                continue
                            _st, tids, _tm, _det = _resolve_module_member(sp, site.root_name)
                            if target_id in tids:
                                rk = "constructor" if (site.expr_kind == "call" and target_sym.kind == "class") else site.expr_kind
                                _record_hit(
                                    "ambiguous",
                                    rk,
                                    caller_path,
                                    caller_mod.module_name,
                                    encl_id,
                                    site,
                                    tids,
                                    "star_import_literal_all",
                                )
                                break
                        else:
                            _st, tids, _tm, _det = _resolve_module_member(sp, site.root_name)
                            if target_id in tids:
                                rk = "constructor" if (site.expr_kind == "call" and target_sym.kind == "class") else site.expr_kind
                                _record_hit(
                                    "unresolved",
                                    rk,
                                    caller_path,
                                    caller_mod.module_name,
                                    encl_id,
                                    site,
                                    tids,
                                    "dynamic_star_import",
                                )
                                break
                elif site.attr_chain and site.attr_chain[-1] == target_name:
                    _record_hit(
                        "heuristic_attr",
                        site.expr_kind,
                        caller_path,
                        caller_mod.module_name,
                        encl_id,
                        site,
                        (target_id,),
                        "receiver_type_unknown",
                    )

            if refs_truncated or deadline_reached:
                break

        def _sort_key(r: SymbolReferenceRecord) -> tuple[str, int, int, str, str]:
            return (r.source_path, r.lineno, r.col_offset, r.ref_kind, r.detail)

        confirmed.sort(key=_sort_key)
        ambiguous.sort(key=_sort_key)
        heuristic.sort(key=_sort_key)
        unresolved.sort(key=_sort_key)
        return (
            confirmed,
            ambiguous,
            heuristic,
            unresolved,
            refs_truncated,
            per_file_refs_truncated,
            per_file_bindings_truncated,
            deadline_reached,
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
        """Map workspace Python packages, source roots, modules, edges, and optional bounded symbol summaries via static AST without executing code. Check Scan header for partial limits."""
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
            _ensure_not_ignored_scope(search_root, path, is_dir=True)

            snap = _build_index(search_root)
        except PathSecurityError as exc:
            return _safe_error(exc, "path_security")
        except (ValueError, OSError) as exc:
            return _safe_error(exc, "invalid_arguments" if isinstance(exc, ValueError) else "internal_error")

        parse_errors = [m for m in snap.modules_by_path.values() if m.parse_error]
        total_mods = len(snap.modules_by_path)
        partial_flags = _partial_reasons(
            snap,
            include_edges=True,
            include_symbols=include_symbols,
        )

        graph_incomplete = (
            snap.files_truncated
            or snap.nodes_truncated
            or snap.edges_truncated
            or snap.deadline_reached
        )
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

        sym_summary = ""
        if include_symbols:
            sym_trunc_tag = " (truncated)" if (snap.symbols_truncated or snap.per_file_symbols_truncated) else ""
            sym_summary = f" | Indexed Symbols: {len(snap.symbols_by_id)}{sym_trunc_tag}"

        lines: list[str] = [
            f"Repository Python Map (scope: {snap.search_root_rel}, scan: {header_status})",
            f"Source Roots: {', '.join(snap.source_roots)}",
            (
                f"Indexed Modules: {total_mods} | Regular Packages: {len(snap.regular_packages)} | "
                f"Namespace Packages: {len(snap.namespace_packages)} | Local Edges: {edge_label} | "
                f"Cycles: {cycle_label}{sym_summary}"
            ),
        ]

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
            is_mod_truncated = total_mods > eff_max
            if is_mod_truncated:
                ranked = sorted(mod_list, key=lambda m: _repo_map_relevance_key(m, snap))
                shown = ranked[:eff_max]
                lines.append(
                    f"Modules ({len(shown)} of {total_mods}, ordered by structural relevance):"
                )
            else:
                shown = mod_list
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
                if include_symbols:
                    if mod.symbols:
                        mod_syms = mod.symbols[:8]
                        for sym in mod_syms:
                            sig_or_type = (
                                sym.signature
                                if sym.signature
                                else (f": {sym.annotation}" if sym.annotation else "")
                            )
                            bases_str = f"({', '.join(sym.bases)})" if sym.bases else ""
                            cond_tag = " [conditional]" if sym.is_conditional else ""
                            lines.append(
                                f"    sym: {sym.qualname}{bases_str}{sig_or_type} [{sym.kind}] L{sym.lineno}-L{sym.end_lineno}{cond_tag}"
                            )
                        if len(mod.symbols) > len(mod_syms) or mod.symbols_truncated:
                            rem = len(mod.symbols) - len(mod_syms)
                            extra_note = f"+{rem} more" if rem > 0 else ""
                            if mod.symbols_truncated:
                                extra_note = f"{extra_note}; truncated" if extra_note else "truncated"
                            lines.append(f"    ... ({extra_note})")
                    elif mod.symbols_truncated:
                        lines.append("    ... (symbols omitted; truncated)")
            if total_mods > eff_max:
                lines.append(
                    f"  ... ({total_mods - eff_max} additional module(s) omitted; max_modules={eff_max}, prioritized by relevance)"
                )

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
        """Inspect static AST import relationships, cycles, and external/unresolved imports for `target` or workspace `path`, bounded by `depth` and `max_edges`. Reports partial-graph truncation honestly."""
        snap: RepoIndexSnapshot | None = None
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
            _ensure_not_ignored_scope(search_root, path, is_dir=True)

            snap = _build_index(search_root)
            resolved_target = _resolve_target_path(snap, target) if target is not None else None
        except PathSecurityError as exc:
            return _safe_error(exc, "path_security")
        except FileNotFoundError as exc:
            target_rel: str | None = None
            if isinstance(target, str):
                cleaned_t = target.strip()
                if cleaned_t and (
                    "/" in cleaned_t
                    or "\\" in cleaned_t
                    or ".." in cleaned_t
                    or cleaned_t.endswith((".py", ".pyi"))
                    or cleaned_t.startswith(".")
                ):
                    target_rel = _resolve_optional_rel_file(cleaned_t)
            return _format_not_found_error(
                exc,
                snap,
                include_symbols=False,
                target_rel_path=target_rel,
            )
        except (ValueError, OSError) as exc:
            return _safe_error(exc, "invalid_arguments" if isinstance(exc, ValueError) else "internal_error")

        partial_notes = _partial_reasons(snap, include_edges=True)
        graph_incomplete = (
            snap.files_truncated
            or snap.nodes_truncated
            or snap.edges_truncated
            or snap.deadline_reached
        )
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

    @tool
    def symbol_search(
        query: str = "",
        path: str = "/",
        kind: str | None = None,
        max_results: int = DEFAULT_SYMBOL_SEARCH_RESULTS,
    ) -> str:
        """Search statically indexed Python symbols (classes, functions, methods, attributes, constants) filtered by `query`, workspace `path`, optional `kind`, and bounded by `max_results`. Check Scan header for partial truncation."""
        try:
            if not isinstance(query, str):
                return _format_error_text("Error [invalid_arguments]: query must be a string.")
            if "\x00" in query or any(ord(ch) < 32 or ord(ch) == 127 for ch in query):
                return _format_error_text(
                    "Error [invalid_arguments]: query contains invalid control characters."
                )
            cleaned_query = query.strip()
            if len(cleaned_query) > MAX_SYMBOL_QUERY_CHARS:
                return _format_error_text(
                    f"Error [invalid_arguments]: query exceeds maximum length of {MAX_SYMBOL_QUERY_CHARS} characters."
                )

            cleaned_kind: str | None = None
            if kind is not None:
                if not isinstance(kind, str):
                    return _format_error_text(
                        "Error [invalid_arguments]: kind must be a string or None."
                    )
                if "\x00" in kind or any(ord(ch) < 32 or ord(ch) == 127 for ch in kind):
                    return _format_error_text(
                        "Error [invalid_arguments]: kind contains invalid control characters."
                    )
                cleaned_kind = kind.strip().lower()
                if cleaned_kind not in _VALID_SYMBOL_KINDS:
                    valid_list = ", ".join(sorted(_VALID_SYMBOL_KINDS))
                    return _format_error_text(
                        f"Error [invalid_arguments]: invalid symbol kind '{kind}'. Valid kinds: {valid_list}."
                    )

            eff_max = _validate_int_param(
                max_results,
                "max_results",
                min_value=1,
                max_value=DEFAULT_MAX_RESULTS,
            )

            target_path = resolve_workspace_path(resolved_workdir, path, allow_root=True)
            if not target_path.exists():
                return _format_error_text(f"Error [not_found]: path '{path}' does not exist.")

            if target_path.is_dir():
                _ensure_not_ignored_scope(target_path, path, is_dir=True)
                snap = _build_index(target_path)
            elif target_path.is_file():
                if target_path.suffix.lower() not in {".py", ".pyi"}:
                    return _format_error_text(
                        f"Error [invalid_arguments]: file '{path}' is not a Python (.py/.pyi) file."
                    )
                _ensure_not_ignored_scope(target_path, path, is_dir=False)
                snap = _build_index(target_path.parent, only_file=target_path)
            else:
                return _format_error_text(
                    f"Error [invalid_arguments]: path '{path}' is not a valid directory or Python file."
                )
        except PathSecurityError as exc:
            return _safe_error(exc, "path_security")
        except (ValueError, OSError) as exc:
            return _safe_error(exc, "invalid_arguments" if isinstance(exc, ValueError) else "internal_error")

        partial_notes = _partial_reasons(snap, include_symbols=True)
        scan_label = f"partial ({', '.join(partial_notes)})" if partial_notes else "complete"

        q_lower = cleaned_query.lower()
        scored_matches: list[tuple[tuple[int, str, int, str, str], SymbolRecord]] = []
        for sym in snap.symbols_by_id.values():
            if cleaned_kind is not None and sym.kind != cleaned_kind:
                continue
            if not q_lower:
                rank = 0
            else:
                name_l = sym.name.lower()
                qual_l = sym.qualname.lower()
                qname_l = sym.canonical_qname.lower()
                sid_l = sym.symbol_id.lower()
                if name_l == q_lower:
                    rank = 0
                elif qual_l == q_lower or qname_l == q_lower or sid_l == q_lower:
                    rank = 1
                elif name_l.startswith(q_lower):
                    rank = 2
                elif qual_l.startswith(q_lower) or qname_l.startswith(q_lower):
                    rank = 3
                elif q_lower in name_l:
                    rank = 4
                elif q_lower in qual_l or q_lower in qname_l or q_lower in sid_l:
                    rank = 5
                else:
                    continue
            scored_matches.append(((rank, sym.rel_path, sym.lineno, sym.qualname, sym.symbol_id), sym))

        scored_matches.sort(key=lambda item: item[0])
        matched_syms = [item[1] for item in scored_matches]
        shown_syms = matched_syms[:eff_max]

        query_desc = repr(cleaned_query) if cleaned_query else "(all)"
        kind_desc = cleaned_kind or "any"
        lines: list[str] = [
            f"Symbol Search (scope: {snap.search_root_rel}, query: {query_desc}, kind: {kind_desc}, scan: {scan_label})",
            (
                f"Matched Symbols: {len(matched_syms)} (showing {len(shown_syms)}) | "
                f"Indexed Modules: {len(snap.modules_by_path)} | Indexed Symbols: {len(snap.symbols_by_id)}"
            ),
        ]

        parse_errors = [m for m in snap.modules_by_path.values() if m.parse_error]
        if snap.skipped_unreadable or parse_errors:
            lines.append(
                f"Diagnostics: {len(parse_errors)} syntax/parse failure(s), "
                f"{len(snap.skipped_unreadable)} skipped/unreadable file(s)"
            )

        if not shown_syms:
            lines.append("Results: (no matching symbols found)")
        else:
            lines.append("Results:")
            for sym in shown_syms:
                tags: list[str] = [sym.kind]
                if sym.is_conditional:
                    tags.append("conditional")
                if sym.is_duplicate_in_scope:
                    tags.append("duplicate_in_scope")

                meta_parts: list[str] = []
                if sym.signature:
                    sig_text = (
                        f"{sym.signature} -> {sym.return_annotation}"
                        if sym.return_annotation
                        else sym.signature
                    )
                    meta_parts.append(f"sig={sig_text}")
                elif sym.annotation:
                    meta_parts.append(f"type={sym.annotation}")
                if sym.bases:
                    meta_parts.append(f"bases=({', '.join(sym.bases)})")
                if sym.decorators:
                    meta_parts.append(f"decorators=@{', @'.join(sym.decorators)}")
                if sym.parent_symbol_id:
                    meta_parts.append(f"parent={sym.parent_symbol_id}")
                meta_suffix = f" | {'; '.join(meta_parts)}" if meta_parts else ""
                lines.append(
                    f"  {sym.symbol_id} [{', '.join(tags)}] L{sym.lineno}-L{sym.end_lineno}{meta_suffix}"
                )

            if len(matched_syms) > len(shown_syms):
                lines.append(
                    f"  ... ({len(matched_syms) - len(shown_syms)} additional symbol(s) omitted; max_results={eff_max})"
                )

        return _bound_output(_apply_redaction("\n".join(lines), redact_fn), eff_output_cap)

    @tool
    def symbol_references(
        symbol: str,
        path: str = "/",
        include_ambiguous: bool = True,
        max_results: int = DEFAULT_SYMBOL_REF_RESULTS,
    ) -> str:
        """Find static AST-only references for `symbol` (ID, canonical name, or name) across callers in `path`, ranked with confirmed hits first and bounded by `max_results`. Classifies confidence as confirmed, ambiguous, heuristic_attr, or unresolved; check Scan header for partial/truncated scans."""
        full_snap: RepoIndexSnapshot | None = None
        try:
            if not isinstance(include_ambiguous, bool):
                return _format_error_text(
                    "Error [invalid_arguments]: include_ambiguous must be a boolean."
                )
            eff_max = _validate_int_param(
                max_results,
                "max_results",
                min_value=1,
                max_value=DEFAULT_MAX_RESULTS,
            )

            scope_target = resolve_workspace_path(resolved_workdir, path, allow_root=True)
            if not scope_target.exists():
                return _format_error_text(f"Error [not_found]: path '{path}' does not exist.")
            if scope_target.is_file():
                if scope_target.suffix.lower() not in {".py", ".pyi"}:
                    return _format_error_text(
                        f"Error [invalid_arguments]: file '{path}' is not a Python (.py/.pyi) file."
                    )
                _ensure_not_ignored_scope(scope_target, path, is_dir=False)
                scope_is_file = True
            elif scope_target.is_dir():
                _ensure_not_ignored_scope(scope_target, path, is_dir=True)
                scope_is_file = False
            else:
                return _format_error_text(
                    f"Error [invalid_arguments]: path '{path}' is not a valid directory or Python file."
                )

            # Resolve targets against the full repository index using cached parses,
            # while keeping `path` strictly as the caller/reference filter scope.
            full_snap, parsed_by_path, id_by_key_by_path = _build_index_with_context(resolved_workdir)
            target_sym = _resolve_symbol_query(full_snap, symbol)
        except PathSecurityError as exc:
            return _safe_error(exc, "path_security")
        except FileNotFoundError as exc:
            target_rel = (
                _resolve_optional_rel_file(symbol.split("::", 1)[0])
                if isinstance(symbol, str) and "::" in symbol
                else None
            )
            return _format_not_found_error(
                exc,
                full_snap,
                include_symbols=True,
                target_rel_path=target_rel,
            )
        except (ValueError, OSError) as exc:
            return _safe_error(exc, "invalid_arguments" if isinstance(exc, ValueError) else "internal_error")

        scope_rel = _to_rel_posix(scope_target, resolved_workdir)
        if scope_rel == ".":
            caller_paths = sorted(full_snap.modules_by_path)
        elif scope_is_file:
            caller_paths = [scope_rel] if scope_rel in full_snap.modules_by_path else []
        else:
            prefix = f"{scope_rel}/"
            caller_paths = sorted(
                p for p in full_snap.modules_by_path if p == scope_rel or p.startswith(prefix)
            )

        (
            confirmed_refs,
            ambiguous_refs,
            heuristic_refs,
            unresolved_refs,
            refs_trunc,
            per_file_refs_trunc,
            per_file_bindings_trunc,
            ref_deadline,
        ) = _collect_symbol_references(
            full_snap,
            parsed_by_path,
            id_by_key_by_path,
            target_sym,
            caller_paths,
        )

        partial_notes = _partial_reasons(full_snap, include_symbols=True)
        if refs_trunc:
            partial_notes.append(f"ref_limit={eff_index_refs}")
        if per_file_refs_trunc:
            partial_notes.append(f"per_file_ref_limit={eff_refs_per_file}")
        if per_file_bindings_trunc:
            partial_notes.append(f"per_file_binding_limit={eff_bindings_per_file}")
        if ref_deadline and not full_snap.deadline_reached:
            partial_notes.append(f"deadline={eff_deadline}s")
        scan_label = f"partial ({', '.join(partial_notes)})" if partial_notes else "complete"

        # Prioritize confirmed references before ambiguous / heuristic / unresolved candidates
        remaining_budget = eff_max
        shown_confirmed = confirmed_refs[:remaining_budget]
        remaining_budget -= len(shown_confirmed)

        if include_ambiguous:
            candidate_pool = ambiguous_refs + heuristic_refs + unresolved_refs
            shown_candidates = candidate_pool[:remaining_budget]
        else:
            candidate_pool = []
            shown_candidates = []

        total_available = len(confirmed_refs) + (len(candidate_pool) if include_ambiguous else 0)
        total_shown = len(shown_confirmed) + len(shown_candidates)

        lines: list[str] = [
            f"Symbol References for {target_sym.symbol_id} ({target_sym.canonical_qname}, kind={target_sym.kind}, def={target_sym.rel_path}:L{target_sym.lineno}-L{target_sym.end_lineno})",
            (
                f"Caller Scope: {scope_rel} ({len(caller_paths)} module(s)) | "
                f"Scan: {scan_label} | Include Ambiguous: {include_ambiguous}"
            ),
            (
                f"Matched References: {total_available} (showing {total_shown}) | "
                f"Confirmed: {len(confirmed_refs)} | Ambiguous/Heuristic Candidates: "
                f"{len(ambiguous_refs) + len(heuristic_refs) + len(unresolved_refs) if include_ambiguous else 'omitted'}"
            ),
        ]

        parse_errors = [m for m in full_snap.modules_by_path.values() if m.parse_error]
        if full_snap.skipped_unreadable or parse_errors:
            lines.append(
                f"Diagnostics: {len(parse_errors)} syntax/parse failure(s), "
                f"{len(full_snap.skipped_unreadable)} skipped/unreadable file(s)"
            )

        def _fmt_ref_line(r: SymbolReferenceRecord) -> str:
            encl = r.enclosing_symbol_id or "<module>"
            det = f"; {r.detail}" if r.detail else ""
            return (
                f"  {r.source_path}:L{r.lineno}:C{r.col_offset} [{r.ref_kind}; {r.confidence}{det}] "
                f"in {encl} -> `{r.expr_preview}`"
            )

        if shown_confirmed:
            lines.append(f"Confirmed References ({len(shown_confirmed)} of {len(confirmed_refs)}):")
            for rec in shown_confirmed:
                lines.append(_fmt_ref_line(rec))
        else:
            lines.append("Confirmed References: (none)")

        if include_ambiguous:
            if shown_candidates:
                lines.append(
                    f"Ambiguous, Heuristic & Unresolved Candidates (Unconfirmed) ({len(shown_candidates)} of {len(candidate_pool)}):"
                )
                for rec in shown_candidates:
                    lines.append(_fmt_ref_line(rec))
            else:
                lines.append("Ambiguous, Heuristic & Unresolved Candidates (Unconfirmed): (none)")

        if total_available > total_shown:
            lines.append(
                f"  ... ({total_available - total_shown} additional reference(s) omitted; max_results={eff_max})"
            )

        return _bound_output(_apply_redaction("\n".join(lines), redact_fn), eff_output_cap)


    @tool("impact_analysis")
    def impact_analysis(
        paths: list[StrictStr] | None = None,
        depth: StrictInt = 2,
        max_results: StrictInt = 50,
    ) -> str:
        """Analyze changed files, affected modules/symbols, and recommended test targets (read-only; never runs tests)."""
        try:
            eff_depth = _validate_int_param(
                depth, "depth", min_value=1, max_value=DEFAULT_MAX_TRAVERSAL_DEPTH
            )
            eff_max = _validate_int_param(
                max_results, "max_results", min_value=1, max_value=DEFAULT_MAX_RESULTS
            )
        except ValueError as exc:
            return _safe_error(exc, "invalid_arguments")

        source_label = "explicit paths"
        raw_inputs: list[tuple[str, str | None, tuple[str, ...]]] = []
        git_truncated = False
        input_paths_truncated = False

        try:
            if paths is not None:
                if not isinstance(paths, list) or not paths:
                    return _format_error_text(
                        "Error [invalid_arguments]: paths must be a non-empty list of workspace-relative paths."
                    )
                if len(paths) > DEFAULT_MAX_RESULTS:
                    return _format_error_text(
                        f"Error [invalid_arguments]: paths cannot exceed {DEFAULT_MAX_RESULTS} entries."
                    )
                seen_inputs: set[str] = set()
                for raw_p in paths:
                    if not isinstance(raw_p, str) or not raw_p.strip():
                        return _format_error_text(
                            "Error [invalid_arguments]: each path must be a non-empty string."
                        )
                    cleaned = raw_p.strip()
                    resolved = resolve_workspace_path(resolved_workdir, cleaned, allow_root=True)
                    is_dir = resolved.is_dir() if resolved.exists() else False
                    _ensure_not_ignored_scope(resolved, cleaned, is_dir=is_dir)
                    if is_dir:
                        return _format_error_text(
                            f"Error [invalid_arguments]: '{cleaned}' is a directory; pass file paths."
                        )
                    rel = _to_rel_posix(resolved, resolved_workdir)
                    key = rel.casefold() if os.name == "nt" else rel
                    if key not in seen_inputs:
                        seen_inputs.add(key)
                        raw_inputs.append((rel, None, ("explicit",)))
            else:
                source_label = (
                    "Git working-tree status (workspace-wide; distinct from current-turn /changes)"
                )
                is_repo, git_msg, git_changes, git_truncated = collect_workspace_git_changes(
                    resolved_workdir
                )
                if not is_repo:
                    return (
                        f"Change Impact Analysis (Source: {source_label})\n"
                        f"{git_msg or 'Not a Git repository.'} Pass explicit `paths` to analyze specific files."
                    )
                if git_msg is not None:
                    return _apply_redaction(git_msg, redact_fn)
                if not git_changes:
                    return (
                        f"Change Impact Analysis (Source: {source_label})\n"
                        "No uncommitted Git changes found. Pass explicit `paths` to analyze specific files."
                    )
                if len(git_changes) > DEFAULT_MAX_RESULTS:
                    input_paths_truncated = True
                for ch in git_changes[:DEFAULT_MAX_RESULTS]:
                    resolved = resolve_workspace_path(resolved_workdir, ch.path, allow_root=False)
                    _ensure_not_ignored_scope(
                        resolved, ch.path, is_dir=(resolved.is_dir() if resolved.exists() else False)
                    )
                    rel = _to_rel_posix(resolved, resolved_workdir)
                    orig_rel: str | None = None
                    if ch.orig_path:
                        res_orig = resolve_workspace_path(resolved_workdir, ch.orig_path, allow_root=False)
                        _ensure_not_ignored_scope(res_orig, ch.orig_path, is_dir=False)
                        orig_rel = _to_rel_posix(res_orig, resolved_workdir)
                    raw_inputs.append((rel, orig_rel, ch.statuses))
        except PathSecurityError as exc:
            return _safe_error(exc, "path_security")
        except (OSError, ValueError) as exc:
            return _safe_error(exc, "invalid_arguments" if isinstance(exc, ValueError) else "command_failed")

        snap = _build_index(resolved_workdir)

        analyzed_entries: list[str] = []
        existing_indexed_py: list[str] = []
        deleted_or_missing_py: list[str] = []
        all_changed_py: list[str] = []
        non_python_paths: list[str] = []
        deleted_mod_names: set[str] = set()

        for rel, orig_rel, statuses in raw_inputs:
            full_path = resolved_workdir / rel
            exists = full_path.exists() and full_path.is_file()
            is_py = Path(rel).suffix.casefold() in _PYTHON_EXTENSIONS
            status_tag = ", ".join(statuses)

            if exists and is_py:
                all_changed_py.append(rel)
                if rel in snap.modules_by_path:
                    kind_label = "existing_python"
                    existing_indexed_py.append(rel)
                else:
                    kind_label = "untracked_or_unindexed_python"
            elif not exists and is_py:
                kind_label = "deleted_or_missing_python"
                deleted_or_missing_py.append(rel)
                all_changed_py.append(rel)
                deleted_mod_names.update(_candidate_module_names_for_rel_path(rel, snap.source_roots))
            elif not exists:
                kind_label = "deleted_or_missing_non_python"
                non_python_paths.append(rel)
            else:
                kind_label = "non_python"
                non_python_paths.append(rel)

            rename_note = ""
            if orig_rel:
                rename_note = f"; renamed from {orig_rel}"
                if Path(orig_rel).suffix.casefold() in _PYTHON_EXTENSIONS and orig_rel not in snap.modules_by_path:
                    deleted_mod_names.update(_candidate_module_names_for_rel_path(orig_rel, snap.source_roots))
            analyzed_entries.append(f"  - {rel} [{kind_label}; {status_tag}{rename_note}]")

        # Transitive reverse-import BFS for existing indexed Python modules.
        # Only "local" edges may produce confirmed dependents; "ambiguous" edges
        # are traversed separately and never promoted to confirmed.
        confirmed_dependents: list[str] = []
        dep_depth_map: dict[str, int] = {}
        start_set = set(existing_indexed_py)
        confirmed_queue: deque[tuple[str, int]] = deque((p, 0) for p in existing_indexed_py)
        confirmed_visited: set[str] = set(existing_indexed_py)
        while confirmed_queue:
            cur_path, cur_d = confirmed_queue.popleft()
            if cur_d >= eff_depth:
                continue
            for edge in snap.reverse_adj.get(cur_path, ()):
                if edge.classification != "local":
                    continue
                nxt = edge.source
                if nxt not in confirmed_visited:
                    confirmed_visited.add(nxt)
                    if nxt not in start_set:
                        confirmed_dependents.append(nxt)
                        dep_depth_map[nxt] = cur_d + 1
                    confirmed_queue.append((nxt, cur_d + 1))

        ambiguous_dependents: list[str] = []
        ambiguous_depth_map: dict[str, int] = {}
        ambiguous_visited: set[str] = set(confirmed_visited)
        ambiguous_queue: deque[tuple[str, int]] = deque(
            [(p, 0) for p in existing_indexed_py]
            + [(dep, dep_depth_map[dep]) for dep in confirmed_dependents]
        )
        while ambiguous_queue:
            cur_path, cur_d = ambiguous_queue.popleft()
            if cur_d >= eff_depth:
                continue
            for edge in snap.reverse_adj.get(cur_path, ()):
                nxt = edge.source
                if nxt in ambiguous_visited:
                    continue
                if edge.classification == "ambiguous" or cur_path not in confirmed_visited:
                    ambiguous_visited.add(nxt)
                    ambiguous_dependents.append(nxt)
                    ambiguous_depth_map[nxt] = cur_d + 1
                    ambiguous_queue.append((nxt, cur_d + 1))

        # Unresolved/ambiguous leads for deleted or renamed-from modules absent from index
        unresolved_deleted_leads: list[str] = []
        ambiguous_deleted_leads: list[str] = []
        if deleted_mod_names:
            seen_unres_leads: set[tuple[str, str]] = set()
            seen_ambig_leads: set[tuple[str, str]] = set()
            for mod_path, mod_rec in sorted(snap.modules_by_path.items()):
                for imp in mod_rec.imports:
                    if imp.classification not in {
                        "unresolved",
                        "unresolved_relative_escape",
                        "ambiguous",
                    }:
                        continue
                    targets = [t for t in (imp.module, *imp.candidate_modules) if t]
                    for tgt in targets:
                        if tgt in deleted_mod_names or any(tgt.startswith(f"{m}.") for m in deleted_mod_names):
                            pair = (mod_path, tgt)
                            if imp.classification == "ambiguous":
                                if pair not in seen_ambig_leads:
                                    seen_ambig_leads.add(pair)
                                    ambiguous_deleted_leads.append(
                                        f"  - {mod_path} [ambiguous_or_heuristic] may reference missing module '{tgt}'"
                                    )
                            else:
                                if pair not in seen_unres_leads:
                                    seen_unres_leads.add(pair)
                                    unresolved_deleted_leads.append(
                                        f"  - {mod_path} [unresolved_or_heuristic] references missing module '{tgt}'"
                                    )
                            break

        # Symbols defined in existing changed Python files
        defined_symbols: list[str] = []
        changed_set = set(existing_indexed_py)
        for sym in snap.symbols_by_id.values():
            if sym.rel_path in changed_set and sym.kind in {"class", "function", "async_function", "method", "async_method"}:
                defined_symbols.append(f"  - {sym.rel_path}:L{sym.lineno} {sym.canonical_qname} ({sym.kind})")

        changed_tests, confirmed_test_importers, heuristic_test_matches, supporting_conftest = (
            _discover_test_targets(snap, all_changed_py, confirmed_dependents)
        )

        # Non-test confirmed module dependents
        non_test_dependents = [d for d in confirmed_dependents if d not in set(confirmed_test_importers)]

        reasons = _partial_reasons(snap)
        if git_truncated:
            reasons.append("Git status stream truncated")
        if input_paths_truncated:
            reasons.append(f"Input paths capped at {DEFAULT_MAX_RESULTS}")
        scan_label = f"partial ({'; '.join(reasons)})" if reasons else "complete"

        remaining_budget = eff_max
        total_omitted = 0

        def _take_budget(items: list[str]) -> tuple[list[str], int]:
            nonlocal remaining_budget, total_omitted
            if remaining_budget <= 0:
                omitted = len(items)
                total_omitted += omitted
                return [], omitted
            taken = items[:remaining_budget]
            omitted = len(items) - len(taken)
            remaining_budget -= len(taken)
            total_omitted += omitted
            return taken, omitted

        shown_changed, omit_changed = _take_budget(analyzed_entries)
        lines: list[str] = [
            f"Change Impact Analysis (Source: {source_label})",
            f"Scan: {scan_label} | Depth: {eff_depth} | Analyzed Inputs: {len(analyzed_entries)}",
            "Changed Files:",
            *shown_changed,
        ]
        if omit_changed > 0:
            lines.append(
                f"  ... ({omit_changed} input file(s) omitted; shared max_results={eff_max} budget)"
            )

        if non_test_dependents:
            shown_deps, omit_deps = _take_budget(non_test_dependents)
            lines.append(
                f"Confirmed Dependent Modules ({len(shown_deps)} of {len(non_test_dependents)}):"
            )
            for dep in shown_deps:
                lines.append(f"  - {dep} [confirmed_import; hop={dep_depth_map[dep]}]")
            if omit_deps > 0:
                lines.append(
                    f"  ... ({omit_deps} additional dependent module(s) omitted; shared max_results={eff_max} budget)"
                )
        else:
            lines.append("Confirmed Dependent Modules: (none)")

        if ambiguous_dependents:
            shown_ambig, omit_ambig = _take_budget(ambiguous_dependents)
            lines.append(
                f"Ambiguous Dependent Modules (unconfirmed) ({len(shown_ambig)} of {len(ambiguous_dependents)}):"
            )
            for dep in shown_ambig:
                lines.append(f"  - {dep} [ambiguous_import; hop={ambiguous_depth_map[dep]}]")
            if omit_ambig > 0:
                lines.append(
                    f"  ... ({omit_ambig} additional ambiguous dependent(s) omitted; shared max_results={eff_max} budget)"
                )

        if deleted_or_missing_py or unresolved_deleted_leads or ambiguous_deleted_leads:
            lines.append(
                "Deleted/Missing Module Leads (unconfirmed; absent from current repository index):"
            )
            shown_unres_del, omit_unres_del = _take_budget(unresolved_deleted_leads)
            shown_ambig_del, omit_ambig_del = _take_budget(ambiguous_deleted_leads)
            if shown_unres_del or shown_ambig_del:
                lines.extend(shown_unres_del)
                lines.extend(shown_ambig_del)
            elif not (unresolved_deleted_leads or ambiguous_deleted_leads):
                lines.append(
                    "  - No static import edges to the missing module name(s) were found in the indexed files."
                )
            omit_del_total = omit_unres_del + omit_ambig_del
            if omit_del_total > 0:
                lines.append(
                    f"  ... ({omit_del_total} deleted-module lead(s) omitted; shared max_results={eff_max} budget)"
                )

        if defined_symbols:
            shown_syms, omit_syms = _take_budget(defined_symbols)
            lines.append(f"Affected File Symbols ({len(shown_syms)} of {len(defined_symbols)}):")
            lines.extend(shown_syms)
            if omit_syms > 0:
                lines.append(
                    f"  ... ({omit_syms} additional symbol(s) omitted; shared max_results={eff_max} budget)"
                )

        lines.append("Recommended Test Targets (advisory only; tests were not executed):")
        all_test_lines = (
            [f"  - {t} [changed_test_file]" for t in changed_tests]
            + [f"  - {t} [confirmed_test_import; hop={dep_depth_map[t]}]" for t in confirmed_test_importers]
            + [f"  - {t} [heuristic_test_match]" for t in heuristic_test_matches]
        )
        if all_test_lines:
            shown_tests, omit_tests = _take_budget(all_test_lines)
            lines.extend(shown_tests)
            if omit_tests > 0:
                lines.append(
                    f"  ... ({omit_tests} test target(s) omitted; shared max_results={eff_max} budget)"
                )
        else:
            lines.append("  - (none identified from static imports or naming conventions)")

        if supporting_conftest:
            lines.append("Supporting Test Context (fixtures/hooks; not an automatic test target):")
            shown_cf, omit_cf = _take_budget(
                [f"  - {cf} [supporting_context]" for cf in supporting_conftest]
            )
            lines.extend(shown_cf)
            if omit_cf > 0:
                lines.append(
                    f"  ... ({omit_cf} supporting context file(s) omitted; shared max_results={eff_max} budget)"
                )

        if total_omitted > 0:
            lines.append(
                f"Result Budget Notice: total results truncated ({total_omitted} item(s) omitted; shared max_results={eff_max} budget exhausted)."
            )

        if non_python_paths:
            lines.append(
                "Non-Python Changes Note: AST import analysis does not track non-Python config/data dependencies "
                f"({', '.join(non_python_paths[:10])})."
            )
        if reasons:
            lines.append(
                f"Partial Scan Warning: results may be incomplete ({'; '.join(reasons)})."
            )

        return _bound_output(_apply_redaction("\n".join(lines), redact_fn), eff_output_cap)

    return [repo_map, import_graph, symbol_search, symbol_references, impact_analysis]
