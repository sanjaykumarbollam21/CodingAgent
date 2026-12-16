from __future__ import annotations

from pathlib import Path

STARTER_FILES: dict[str, str] = {
    "hello.py": 'print("Hello, World!")\n',
    "add.py": "a = 2\nb = 3\nprint('Sum:', a - b)\n",
    "utils/calculator.py": "def add(a, b):\n    return a + b\n",
    "CLAUDE.md": "# Project rules\n- Use Python 3.\n- Keep functions short.\n",
}


def initialize_workspace(workdir: Path) -> list[Path]:
    """Create the workspace directory and any missing starter files without overwriting."""
    resolved_workdir = workdir.resolve()
    resolved_workdir.mkdir(parents=True, exist_ok=True)

    created: list[Path] = []
    for relative_path, content in STARTER_FILES.items():
        target = resolved_workdir / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_text(content, encoding="utf-8")
            created.append(target)

    return created


if __name__ == "__main__":
    default_workdir = Path(__file__).resolve().parent / "my_project"
    created_files = initialize_workspace(default_workdir)
    if created_files:
        print(f"Initialized workspace at {default_workdir} (created {len(created_files)} file(s)).")
    else:
        print(f"Workspace ready at {default_workdir} (existing files preserved).")
