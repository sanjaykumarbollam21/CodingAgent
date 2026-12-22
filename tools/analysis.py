from __future__ import annotations

import ast
import json
import os
import re
import tomllib
from collections import Counter
from pathlib import Path

from langchain.tools import tool

from tools.filesystem import (
    DEFAULT_IGNORED_DIRS,
    DEFAULT_MAX_FILE_BYTES,
    PathSecurityError,
    _is_reparse_link,
    _read_text_safely,
    _to_rel_posix,
    resolve_workspace_path,
)

DEFAULT_OVERVIEW_MAX_DEPTH = 3
DEFAULT_OVERVIEW_MAX_ENTRIES = 80
MAX_OVERVIEW_ENTRIES = 5000
MAX_OVERVIEW_CHARS = 16000
DEFAULT_OUTLINE_MAX_ITEMS = 200
MAX_OUTLINE_CHARS = 30000
_MAX_OUTLINE_SIG_CHARS = 160
_MAX_OUTLINE_META_CHARS = 100
_MANIFEST_MAX_BYTES = 64 * 1024

_EXTENSION_LANGUAGES: dict[str, str] = {
    ".py": "Python",
    ".pyi": "Python Stubs",
    ".ipynb": "Jupyter Notebook",
    ".js": "JavaScript",
    ".jsx": "JavaScript (React)",
    ".ts": "TypeScript",
    ".tsx": "TypeScript (React)",
    ".json": "JSON",
    ".toml": "TOML",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".md": "Markdown",
    ".sql": "SQL",
    ".html": "HTML",
    ".css": "CSS",
    ".ps1": "PowerShell",
    ".sh": "Shell",
}

_KNOWN_MANIFEST_FILES: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
        "requirements.lock",
        "poetry.lock",
        "setup.py",
        "setup.cfg",
        "package.json",
        "tsconfig.json",
        "pytest.ini",
        "pyrightconfig.json",
        "ruff.toml",
        ".ruff.toml",
        "tox.ini",
        "mypy.ini",
        ".flake8",
        "dockerfile",
        "makefile",
        "claude.md",
        "readme.md",
    }
)

_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".sql", ".html", ".css", ".ps1", ".sh"}
)
_CONFIG_EXTENSIONS: frozenset[str] = frozenset({".toml", ".yaml", ".yml", ".ini", ".cfg", ".json"})
_DOC_EXTENSIONS: frozenset[str] = frozenset({".md", ".rst", ".txt"})


def _classify_overview_file_role(rel_path: str, fname: str) -> str:
    """Classify a workspace file into test, doc, config, source, or other."""
    lower_name = fname.lower()
    parts_lower = [p.lower() for p in Path(rel_path).parts[:-1]]
    ext = Path(fname).suffix.lower()

    if (
        "tests" in parts_lower
        or "test" in parts_lower
        or lower_name == "conftest.py"
        or (ext == ".py" and (lower_name.startswith("test_") or lower_name.endswith("_test.py")))
        or lower_name.endswith((".test.ts", ".spec.ts", ".test.js", ".spec.js"))
    ):
        return "test"
    if lower_name in _KNOWN_MANIFEST_FILES and ext not in {".md", ".rst"}:
        return "config"
    if (ext in _DOC_EXTENSIONS and not lower_name.startswith("requirements")) or any(
        p in {"docs", "doc"} for p in parts_lower
    ):
        return "doc"
    if ext in _CONFIG_EXTENSIONS:
        return "config"
    if ext in _SOURCE_EXTENSIONS:
        return "source"
    return "other"

_ENTRY_POINT_NAMES: frozenset[str] = frozenset(
    {
        "main.py",
        "app.py",
        "cli.py",
        "run.py",
        "server.py",
        "manage.py",
        "__main__.py",
        "index.js",
        "index.ts",
    }
)

_KNOWN_FRAMEWORKS: dict[str, str] = {
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "langchain-google-genai": "Google Gemini (LangChain)",
    "fastapi": "FastAPI",
    "flask": "Flask",
    "django": "Django",
    "pytest": "pytest",
    "pydantic": "Pydantic",
    "sqlalchemy": "SQLAlchemy",
    "rich": "Rich",
    "numpy": "NumPy",
    "pandas": "pandas",
    "react": "React",
    "next": "Next.js",
    "express": "Express",
    "typescript": "TypeScript",
    "vite": "Vite",
}


def _extract_pkg_name(spec: str) -> str:
    """Extract normalized package name from a PEP 508 / requirements line."""
    cleaned = spec.strip().split("#", 1)[0].strip()
    if not cleaned or cleaned.startswith("-"):
        return ""
    match = re.match(r"([A-Za-z0-9_.-]+)", cleaned)
    return match.group(1).lower().replace("_", "-") if match else ""


def _inspect_manifests(
    manifest_paths: list[Path],
    resolved_workdir: Path,
) -> tuple[list[str], list[str]]:
    """Inspect non-secret manifest files to detect dependencies and frameworks."""
    deps: list[str] = []
    seen_deps: set[str] = set()
    frameworks: list[str] = []
    seen_fw: set[str] = set()

    def _record_dep(pkg_name: str) -> None:
        if not pkg_name:
            return
        if pkg_name not in seen_deps:
            seen_deps.add(pkg_name)
            deps.append(pkg_name)
        fw = _KNOWN_FRAMEWORKS.get(pkg_name)
        if fw and fw not in seen_fw:
            seen_fw.add(fw)
            frameworks.append(fw)

    for mpath in manifest_paths:
        rel = _to_rel_posix(mpath, resolved_workdir)
        lower_name = mpath.name.lower()
        try:
            text = _read_text_safely(mpath, rel, resolved_workdir, _MANIFEST_MAX_BYTES)
        except (ValueError, OSError):
            continue

        if lower_name.startswith("requirements") and lower_name.endswith(".txt"):
            for line in text.splitlines():
                _record_dep(_extract_pkg_name(line))
        elif lower_name == "pyproject.toml":
            try:
                data = tomllib.loads(text)
            except tomllib.TOMLDecodeError:
                continue
            project = data.get("project")
            if isinstance(project, dict):
                for item in project.get("dependencies") or []:
                    if isinstance(item, str):
                        _record_dep(_extract_pkg_name(item))
                opt = project.get("optional-dependencies") or {}
                if isinstance(opt, dict):
                    for group_items in opt.values():
                        if isinstance(group_items, list):
                            for item in group_items:
                                if isinstance(item, str):
                                    _record_dep(_extract_pkg_name(item))
            tool_sec = data.get("tool")
            if isinstance(tool_sec, dict) and "pytest" in tool_sec and "pytest" not in seen_fw:
                seen_fw.add("pytest")
                frameworks.append("pytest")
        elif lower_name == "package.json":
            try:
                pkg = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(pkg, dict):
                for section in ("dependencies", "devDependencies"):
                    sec_data = pkg.get(section)
                    if isinstance(sec_data, dict):
                        for name in sec_data:
                            _record_dep(str(name).lower())

    return deps[:25], frameworks


def _truncate_text(text: str, max_len: int) -> str:
    """Truncate long inline text cleanly while preserving readability."""
    if len(text) <= max_len:
        return text
    if max_len <= 3:
        return text[:max_len]
    return text[: max_len - 3].rstrip() + "..."


def _bound_analysis_output(text: str, max_chars: int, notice: str) -> str:
    """Bound text to max_chars on a clean line boundary when possible."""
    if len(text) <= max_chars:
        return text
    budget = max_chars - len(notice)
    if budget <= 0:
        return text[:max_chars]
    head = text[:budget]
    nl = head.rfind("\n")
    if nl > budget // 2:
        head = head[:nl]
    return head.rstrip() + notice


def _format_arg_list(args: ast.arguments) -> str:
    """Format an AST function parameter list concisely without executing code."""
    parts: list[str] = []
    for a in args.posonlyargs:
        parts.append(a.arg)
    if args.posonlyargs:
        parts.append("/")
    for a in args.args:
        ann = f": {ast.unparse(a.annotation)}" if a.annotation is not None else ""
        parts.append(f"{a.arg}{ann}")
    if args.vararg is not None:
        parts.append(f"*{args.vararg.arg}")
    elif args.kwonlyargs:
        parts.append("*")
    for a in args.kwonlyargs:
        ann = f": {ast.unparse(a.annotation)}" if a.annotation is not None else ""
        parts.append(f"{a.arg}{ann}")
    if args.kwarg is not None:
        parts.append(f"**{args.kwarg.arg}")
    return ", ".join(parts)


def _format_ast_stmt_line(stmt: ast.stmt, indent: int) -> str | None:
    """Format a single AST import, class, or function header line."""
    pad = "  " * indent
    end_line = getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno
    if isinstance(stmt, ast.Import):
        names = _truncate_text(
            ", ".join(
                f"{alias.name} as {alias.asname}" if alias.asname else alias.name
                for alias in stmt.names
            ),
            _MAX_OUTLINE_SIG_CHARS,
        )
        return f"{pad}import {names} (L{stmt.lineno})"
    if isinstance(stmt, ast.ImportFrom):
        mod = "." * stmt.level + (stmt.module or "")
        names = _truncate_text(
            ", ".join(
                f"{alias.name} as {alias.asname}" if alias.asname else alias.name
                for alias in stmt.names
            ),
            _MAX_OUTLINE_SIG_CHARS,
        )
        return f"{pad}from {mod} import {names} (L{stmt.lineno})"
    if isinstance(stmt, ast.ClassDef):
        bases = _truncate_text(
            ", ".join(ast.unparse(b) for b in stmt.bases),
            _MAX_OUTLINE_META_CHARS,
        )
        base_str = f"({bases})" if bases else ""
        return f"{pad}class {stmt.name}{base_str} (L{stmt.lineno}-L{end_line})"
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        prefix = "async def" if isinstance(stmt, ast.AsyncFunctionDef) else "def"
        sig = _truncate_text(_format_arg_list(stmt.args), _MAX_OUTLINE_SIG_CHARS)
        ret = (
            f" -> {_truncate_text(ast.unparse(stmt.returns), _MAX_OUTLINE_META_CHARS)}"
            if stmt.returns is not None
            else ""
        )
        decs = (
            " @" + _truncate_text(", @".join(ast.unparse(d) for d in stmt.decorator_list), _MAX_OUTLINE_META_CHARS)
            if stmt.decorator_list
            else ""
        )
        return f"{pad}{prefix} {stmt.name}({sig}){ret}{decs} (L{stmt.lineno}-L{end_line})"
    return None


def _collect_ast_outline(
    body: list[ast.stmt],
    indent: int,
    out: list[str],
    max_items: int,
) -> bool:
    """Walk top-level and nested AST statements, prioritizing top-level definitions."""
    if indent > 0:
        for stmt in body:
            line = _format_ast_stmt_line(stmt, indent)
            if line is None:
                continue
            if len(out) >= max_items:
                return True
            out.append(line)
            if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and _collect_ast_outline(
                stmt.body, indent + 1, out, max_items
            ):
                return True
        return False

    # Top-level pass: prioritize ClassDef/FunctionDef/AsyncFunctionDef over imports,
    # then use remaining capacity for imports and nested definitions while preserving source order.
    top_defs: list[tuple[int, ast.stmt, str]] = []
    top_imports: list[tuple[int, ast.stmt, str]] = []
    for pos, stmt in enumerate(body):
        line = _format_ast_stmt_line(stmt, 0)
        if line is None:
            continue
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            top_defs.append((pos, stmt, line))
        else:
            top_imports.append((pos, stmt, line))

    truncated = False
    kept_defs = top_defs[:max_items]
    if len(top_defs) > max_items:
        truncated = True

    import_budget = max(0, max_items - len(kept_defs))
    kept_imports = top_imports[:import_budget]
    if len(top_imports) > import_budget:
        truncated = True

    kept_top = sorted(kept_defs + kept_imports, key=lambda item: item[0])
    nested_budget = max(0, max_items - len(kept_top))
    nested_by_idx: list[list[str]] = [[] for _ in kept_top]
    for idx, (_, stmt, _) in enumerate(kept_top):
        if not isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if nested_budget <= 0:
            probe: list[str] = []
            if _collect_ast_outline(stmt.body, 1, probe, 1) or probe:
                truncated = True
            continue
        child_lines: list[str] = []
        child_trunc = _collect_ast_outline(stmt.body, 1, child_lines, nested_budget)
        nested_by_idx[idx] = child_lines
        nested_budget -= len(child_lines)
        if child_trunc:
            truncated = True

    for (_, _, top_line), children in zip(kept_top, nested_by_idx):
        out.append(top_line)
        out.extend(children)

    return truncated


def create_analysis_tools(
    workdir: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_overview_entries: int = MAX_OVERVIEW_ENTRIES,
    max_overview_chars: int = MAX_OVERVIEW_CHARS,
    max_outline_chars: int = MAX_OUTLINE_CHARS,
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
) -> list:
    """Create read-only project discovery and Python AST outline tools rooted at workdir."""
    resolved_workdir = workdir.resolve()
    eff_overview_chars = max(200, int(max_overview_chars))

    @tool
    def project_overview(
        path: str = "/",
        max_depth: int = DEFAULT_OVERVIEW_MAX_DEPTH,
        max_entries: int = DEFAULT_OVERVIEW_MAX_ENTRIES,
    ) -> str:
        """Summarize directory structure, detected languages, manifests, and likely entry points."""
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
            return "Error: max_depth must be an integer >= 1."
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            return "Error: max_entries must be an integer >= 1."

        eff_depth = min(max_depth, 6)
        eff_entries = min(max_entries, 300)

        try:
            root = resolve_workspace_path(resolved_workdir, path, allow_root=True)
            if not root.exists():
                return f"Error: search path {path} does not exist."
            if not root.is_dir():
                return f"Error: search path {path} is not a directory."

            tree_lines: list[str] = []
            tree_truncated = False
            scan_budget_reached = False
            visited_entries = 0
            ext_counts: Counter[str] = Counter()
            role_samples: dict[str, list[str]] = {"source": [], "test": [], "config": [], "doc": []}
            role_counts: Counter[str] = Counter()
            ignored_dirs_lower = {d.casefold() for d in ignored_dirs}
            manifest_paths: list[Path] = []
            entry_candidates: list[str] = []
            total_files = 0
            total_dirs = 0

            for cur_str, dirnames, filenames in os.walk(root, followlinks=False):
                if scan_budget_reached:
                    dirnames[:] = []
                    break

                cur_path = Path(cur_str)
                rel_cur = cur_path.relative_to(root)
                depth = len(rel_cur.parts)

                safe_dirs: list[str] = []
                for dname in sorted(dirnames):
                    if dname.casefold() in ignored_dirs_lower:
                        continue
                    dpath = cur_path / dname
                    if _is_reparse_link(dpath):
                        target = dpath.resolve(strict=False)
                        if not target.is_relative_to(resolved_workdir):
                            continue
                    if visited_entries >= max_overview_entries:
                        scan_budget_reached = True
                        break
                    visited_entries += 1
                    safe_dirs.append(dname)
                    total_dirs += 1
                    if depth < eff_depth:
                        if len(tree_lines) < eff_entries:
                            tree_lines.append(f"{'  ' * depth}{dname}/")
                        else:
                            tree_truncated = True

                if scan_budget_reached:
                    dirnames[:] = []
                    break

                # Prune descent beyond eff_depth
                dirnames[:] = safe_dirs if depth + 1 < eff_depth else []

                for fname in sorted(filenames):
                    if fname.lower().startswith(".env"):
                        continue
                    fpath = cur_path / fname
                    if _is_reparse_link(fpath):
                        target = fpath.resolve(strict=False)
                        if not target.is_relative_to(resolved_workdir):
                            continue
                    if visited_entries >= max_overview_entries:
                        scan_budget_reached = True
                        dirnames[:] = []
                        break
                    visited_entries += 1
                    total_files += 1
                    rel_display = _to_rel_posix(fpath, resolved_workdir)
                    ext = fpath.suffix.lower()
                    lang = _EXTENSION_LANGUAGES.get(ext)
                    if lang:
                        ext_counts[lang] += 1
                    role = _classify_overview_file_role(rel_display, fname)
                    if role in role_samples:
                        role_counts[role] += 1
                        if len(role_samples[role]) < 4:
                            role_samples[role].append(rel_display)
                    if fname.lower() in _KNOWN_MANIFEST_FILES:
                        manifest_paths.append(fpath)

                    if fname.lower() in _ENTRY_POINT_NAMES:
                        entry_candidates.append(f"{rel_display} (filename heuristic)")
                    elif ext == ".py" and depth <= 1:
                        try:
                            src = _read_text_safely(
                                fpath, rel_display, resolved_workdir, _MANIFEST_MAX_BYTES
                            )
                            if '__name__ == "__main__"' in src or "__name__ == '__main__'" in src:
                                entry_candidates.append(f"{rel_display} (has __main__ guard)")
                        except (ValueError, OSError):
                            pass

                    if len(tree_lines) < eff_entries:
                        tree_lines.append(f"{'  ' * depth}{fname}")
                    else:
                        tree_truncated = True

            deps, frameworks = _inspect_manifests(manifest_paths, resolved_workdir)
            rel_root = _to_rel_posix(root, resolved_workdir)

            if scan_budget_reached:
                counts_line = (
                    f"Scanned Counts (partial; stopped at visit limit of {max_overview_entries} entries, "
                    f"up to depth {eff_depth}): {total_files} file(s), {total_dirs} directory(ies)"
                )
            else:
                counts_line = (
                    f"Scanned Counts (up to depth {eff_depth}): "
                    f"{total_files} file(s), {total_dirs} directory(ies)"
                )

            sections: list[str] = [
                f"Workspace Root: {rel_root}",
                counts_line,
            ]

            if ext_counts:
                lang_summary = ", ".join(f"{lang} ({cnt})" for lang, cnt in ext_counts.most_common())
                sections.append(f"Detected Languages (by extension): {lang_summary}")
            else:
                sections.append("Detected Languages (by extension): None detected")

            role_labels = (
                ("source", "Source"),
                ("test", "Tests"),
                ("config", "Config/Manifests"),
                ("doc", "Docs"),
            )
            cat_parts: list[str] = []
            for r_key, r_label in role_labels:
                cnt = role_counts.get(r_key, 0)
                if cnt > 0:
                    samples = ", ".join(role_samples[r_key])
                    more = f", +{cnt - len(role_samples[r_key])} more" if cnt > len(role_samples[r_key]) else ""
                    cat_parts.append(f"{r_label} ({cnt}: {samples}{more})")
                else:
                    cat_parts.append(f"{r_label} (0)")
            sections.append("File Categories (scanned): " + " | ".join(cat_parts))

            if manifest_paths:
                m_list = ", ".join(_to_rel_posix(p, resolved_workdir) for p in manifest_paths)
                sections.append(f"Detected Manifests & Configs: {m_list}")
            else:
                sections.append("Detected Manifests & Configs: None detected")

            if frameworks or deps:
                fw_str = ", ".join(frameworks) if frameworks else "None identified"
                dep_str = ", ".join(deps) if deps else "None"
                sections.append(f"Detected Frameworks/Tools (from manifests): {fw_str}")
                sections.append(f"Detected Dependencies (from manifests): {dep_str}")

            if entry_candidates:
                sections.append("Likely Entry Points (heuristic): " + "; ".join(entry_candidates[:10]))
            else:
                sections.append("Likely Entry Points (heuristic): None clearly identified")

            tree_block = "\n".join(tree_lines) if tree_lines else "(empty)"
            if tree_truncated:
                tree_block += f"\n... (directory listing truncated at {eff_entries} entries)"
            if scan_budget_reached:
                tree_block += (
                    f"\n... (partial scan: stopped after visiting {max_overview_entries} entries)"
                )
            sections.append(f"Directory Structure (max_depth={eff_depth}):\n{tree_block}")

            raw_overview = "\n\n".join(sections)
            return _bound_analysis_output(
                raw_overview,
                eff_overview_chars,
                f"\n... (overview truncated at {eff_overview_chars} chars)",
            )
        except (PathSecurityError, OSError) as exc:
            msg = str(exc)
            return msg if msg.startswith("Error:") else f"Error: {msg}"

    @tool
    def python_outline(
        file_path: str,
        max_items: int = DEFAULT_OUTLINE_MAX_ITEMS,
    ) -> str:
        """Parse a workspace Python file with ast (without executing it) and outline imports, classes, and functions."""
        if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1:
            return "Error: max_items must be an integer >= 1."
        eff_max = min(max_items, 500)

        try:
            resolved = resolve_workspace_path(resolved_workdir, file_path)
            source = _read_text_safely(resolved, file_path, resolved_workdir, max_file_bytes)
        except (PathSecurityError, FileNotFoundError, IsADirectoryError, ValueError, OSError) as exc:
            msg = str(exc)
            return msg if msg.startswith("Error:") else f"Error: {msg}"

        rel_display = _to_rel_posix(resolved, resolved_workdir)
        try:
            tree = ast.parse(source, filename=rel_display)
        except SyntaxError as exc:
            loc = f"line {exc.lineno}, column {exc.offset}" if exc.lineno else "unknown location"
            snippet = f" | {exc.text.strip()}" if exc.text else ""
            return f"SyntaxError in {rel_display} at {loc}: {exc.msg}{snippet}"

        items: list[str] = []
        item_truncated = _collect_ast_outline(tree.body, 0, items, eff_max)
        if not items:
            return f"{rel_display}: no top-level imports, classes, or functions found."

        header = f"Python Outline for {rel_display} ({len(source.splitlines())} lines):"
        char_notice = f"\n... (outline truncated at {max_outline_chars} chars)"
        item_notice = f"\n... (outline truncated at {eff_max} items)"
        max_notice_len = max(len(char_notice), len(item_notice))

        kept: list[str] = []
        current_len = len(header)
        char_truncated = False
        for item in items:
            if current_len + 1 + len(item) + max_notice_len > max_outline_chars:
                char_truncated = True
                break
            kept.append(item)
            current_len += 1 + len(item)

        if not kept:
            first_budget = max(20, max_outline_chars - len(header) - len(char_notice) - 1)
            kept.append(_truncate_text(items[0], first_budget))
            char_truncated = True

        result = "\n".join([header, *kept])
        if char_truncated:
            result += char_notice
        elif item_truncated:
            result += item_notice

        if len(result) > max_outline_chars:
            result = _truncate_text(result, max_outline_chars)
        return result

    return [project_overview, python_outline]
