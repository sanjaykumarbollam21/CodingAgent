from __future__ import annotations

import importlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from memory.store import (
    append_memory,
    create_save_memory_tool,
    load_memory_notes,
    load_project_instructions,
)


def test_empty_and_whitespace_memory_rejected(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    for bad in ("", "   ", "\n\t  \n", "-   "):
        res = append_memory(workdir, bad)
        assert res.startswith("Error:") and "empty" in res.lower()
    assert not (workdir / "MEMORY.md").exists()

    non_str = append_memory(workdir, 123)
    assert non_str == "Error: memory note must be a string."


def test_valid_and_multiple_memory_entries(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    assert append_memory(workdir, "Always use type hints.") == "Saved 1 memory."
    assert append_memory(workdir, "Run pytest\n  after edits.") == "Saved 1 memory."

    content = (workdir / "MEMORY.md").read_text(encoding="utf-8")
    assert content == "- Always use type hints.\n- Run pytest after edits.\n"
    assert "Always use type hints." in load_memory_notes(workdir)
    assert "Run pytest after edits." in load_memory_notes(workdir)


def test_duplicate_memory_rejected_without_rewriting(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    assert append_memory(workdir, "Use Python 3.") == "Saved 1 memory."

    before = (workdir / "MEMORY.md").read_text(encoding="utf-8")
    for dup in ("Use Python 3.", "use  python 3.", "- Use Python 3."):
        res = append_memory(workdir, dup)
        assert "duplicate" in res.lower()
    assert (workdir / "MEMORY.md").read_text(encoding="utf-8") == before


def test_oversized_memory_note_and_file_rejected(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    res_note = append_memory(workdir, "x" * 60, max_note_chars=50)
    assert res_note.startswith("Error:") and "too long" in res_note.lower()
    assert not (workdir / "MEMORY.md").exists()

    assert append_memory(workdir, "First short note", max_file_bytes=40) == "Saved 1 memory."
    res_file = append_memory(workdir, "Second longer note exceeds cap", max_file_bytes=40)
    assert res_file.startswith("Error:") and "maximum allowed size" in res_file.lower()


def test_secret_containing_memory_rejected_without_logging_secret(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    # Seed an existing valid entry to ensure rejected notes leave it intact
    assert append_memory(workdir, "Use Python 3.") == "Saved 1 memory."
    before = (workdir / "MEMORY.md").read_text(encoding="utf-8")

    configured_secret = "CUSTOM_FAKE_SECRET_VALUE_98765"
    secret_samples = [
        f"My key is {configured_secret}",
        "AIzaSyFakeKeyValue1234567890abcdef",
        "tvly-fakekey1234567890",
        "sk-fakeopenaikey1234567890",
        "ghp_FakeGitHubToken1234567890abcd",
        "GOOGLE_API_KEY=fake-key-value",
        "OPENAI_API_KEY=fake-openai-value-123",
        "MY_SECRET_TOKEN=fake-secret-token-456",
        "GOOGLE_ACCESS_TOKEN=fake-access-token-789",
        "DATABASE_PASSWORD=fake-db-password-000",
        "db_pass=hunter2_fake",
        "MY_AUTH_SECRET=fake-auth-secret-abc",
        "API_KEY=your-real-credential-999",
        "password: mySecretPassword123",
    ]

    for sample in secret_samples:
        res = append_memory(workdir, sample, known_secrets=(configured_secret,))
        assert res.startswith("Error:") and "secret" in res.lower()
        assert configured_secret not in res
        assert "AIzaSyFakeKey" not in res
        assert "mySecretPassword123" not in res
        assert "hunter2_fake" not in res
        assert "fake-auth-secret-abc" not in res

    assert (workdir / "MEMORY.md").read_text(encoding="utf-8") == before

    # Ordinary technical notes and explicit placeholders remain allowed
    benign_notes = [
        "Never hardcode API keys or passwords in source files.",
        "Use password = None as the default parameter.",
        "Document GOOGLE_API_KEY=your-google-gemini-api-key in .env.example.",
        "Set API_KEY to an empty string in test configuration.",
        "The PASSWORD environment variable stores credentials.",
        'Use token="" and debug_flag=false in unit tests.',
    ]
    for note in benign_notes:
        assert (
            append_memory(workdir, note, known_secrets=(configured_secret,))
            == "Saved 1 memory."
        )

    # Duplicate check still rejects repeated benign note
    assert "duplicate" in append_memory(
        workdir, "Use password = None as the default parameter."
    ).lower()


def test_nested_memory_filename_creates_safe_parent_dir(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    assert append_memory(workdir, "Nested note.", filename="notes/MEMORY.md") == "Saved 1 memory."
    assert (workdir / "notes" / "MEMORY.md").read_text(encoding="utf-8") == "- Nested note.\n"
    assert append_memory(workdir, "Bad note.", filename="../notes/MEMORY.md").startswith("Error:")


def test_missing_and_malformed_or_unreadable_memory(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    assert load_memory_notes(workdir) == "No notes yet."
    assert load_project_instructions(workdir) == "No rules yet."

    # Malformed binary / invalid UTF-8 MEMORY.md
    mem_file = workdir / "MEMORY.md"
    raw_bad = b"\xff\xfe\x00corrupt"
    mem_file.write_bytes(raw_bad)

    loaded = load_memory_notes(workdir)
    assert loaded.startswith("[Warning:")

    # Must refuse to overwrite/truncate existing unreadable MEMORY.md
    write_res = append_memory(workdir, "Valid note")
    assert write_res.startswith("Error:")
    assert mem_file.read_bytes() == raw_bad

    # Directory named MEMORY.md
    mem_file.unlink()
    mem_file.mkdir()
    assert "directory" in load_memory_notes(workdir).lower()
    assert "directory" in append_memory(workdir, "Valid note").lower()


def test_existing_memory_preserved_and_atomic_write_on_failure(
    tmp_path: Path, monkeypatch
) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    mem_file = workdir / "MEMORY.md"
    existing = "# Custom Header\n- Existing rule one\n"
    mem_file.write_text(existing, encoding="utf-8")

    assert append_memory(workdir, "New rule two") == "Saved 1 memory."
    assert mem_file.read_text(encoding="utf-8") == (
        "# Custom Header\n- Existing rule one\n- New rule two\n"
    )

    # Simulate failure during os.replace: original file must remain intact
    import tools.filesystem as fs_mod

    def fail_replace(_src, _dst):
        raise OSError("Simulated disk error")

    monkeypatch.setattr(fs_mod.os, "replace", fail_replace)
    res = append_memory(workdir, "Rule three should fail safely")
    assert res.startswith("Error:")
    assert mem_file.read_text(encoding="utf-8") == (
        "# Custom Header\n- Existing rule one\n- New rule two\n"
    )
    # No leftover temporary files
    assert [p.name for p in workdir.iterdir()] == ["MEMORY.md"]


def test_memory_path_traversal_and_symlink_protection(
    tmp_path: Path, monkeypatch
) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    outside = (tmp_path / "outside_memory.md").resolve()
    outside.write_text("outside", encoding="utf-8")

    assert append_memory(workdir, "note", filename="../outside_memory.md").startswith("Error:")
    assert append_memory(workdir, "note", filename=str(outside)).startswith("Error:")
    assert outside.read_text(encoding="utf-8") == "outside"

    link = workdir / "MEMORY.md"
    try:
        os.symlink(outside, link)
    except OSError:
        link.write_text("placeholder", encoding="utf-8")
        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve
        orig_readlink = os.readlink

        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self.name == "MEMORY.md" else orig_is_symlink(self),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: outside if self.name == "MEMORY.md" else orig_resolve(self, strict=strict),
        )
        monkeypatch.setattr(
            os,
            "readlink",
            lambda p, *a, **kw: str(outside) if Path(p).name == "MEMORY.md" else orig_readlink(p, *a, **kw),
        )

    assert append_memory(workdir, "escape note").startswith("Error:")
    assert load_memory_notes(workdir).startswith("[Warning:")
    assert outside.read_text(encoding="utf-8") == "outside"


def test_coding_agent_memory_tool_and_dynamic_prompt_injection(
    tmp_path: Path, monkeypatch
) -> None:
    import langchain.chat_models as lcm

    import config as cfg_mod

    workdir = tmp_path / "my_project"
    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=workdir,
        google_api_key="TEST_FAKE_GOOGLE_KEY_999",
        tavily_api_key="",
        assemblyai_api_key="",
    )
    monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: fake_cfg)

    seen_system_prompts: list[str] = []
    fake_model = MagicMock()
    bound_model = MagicMock()

    responses = iter(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "save_memory",
                        "args": {"note": "Always add docstrings above functions."},
                        "id": "mem_1",
                    }
                ],
            ),
            AIMessage(content="Saved your preference."),
            AIMessage(content="Confirmed preference is active."),
        ]
    )

    def fake_invoke(messages):
        seen_system_prompts.append(str(messages[0].content))
        return next(responses)

    bound_model.invoke.side_effect = fake_invoke
    fake_model.bind_tools.return_value = bound_model
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)

    orig_cwd = Path.cwd()
    try:
        import skyre

        importlib.reload(skyre)
        assert "save_memory" in [t.name for t in skyre.TOOLS]

        cfg: RunnableConfig = {"configurable": {"thread_id": "mem-compat"}}
        r1 = skyre.claude_code.invoke(
            {"messages": [HumanMessage(content="Remember docstrings")]},
            cfg,
        )
        tool_msgs = [m for m in r1["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].content == "Saved 1 memory."

        # Next turn dynamically reads updated MEMORY.md in system_prompt()
        skyre.claude_code.invoke(
            {"messages": [HumanMessage(content="What do you remember?")]},
            cfg,
        )
        assert "Always add docstrings above functions." in seen_system_prompts[-1]

        # Configured secret cannot be saved via agent's save_memory tool
        secret_res = skyre.save_memory.invoke({"note": "key is TEST_FAKE_GOOGLE_KEY_999"})
        assert secret_res.startswith("Error:")
        assert "TEST_FAKE_GOOGLE_KEY_999" not in secret_res

        # Standalone factory tool still works independently
        standalone_tool = create_save_memory_tool(workdir)
        assert standalone_tool.invoke({"note": "Standalone memory note."}) == "Saved 1 memory."
    finally:
        os.chdir(orig_cwd)


def test_max_entries_limit_rejects_overflow_and_preserves_existing(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    assert append_memory(workdir, "First note.", max_entries=2) == "Saved 1 memory."
    assert append_memory(workdir, "Second note.", max_entries=2) == "Saved 1 memory."

    mem_file = workdir / "MEMORY.md"
    before = mem_file.read_text(encoding="utf-8")

    res = append_memory(workdir, "Third note.", max_entries=2)
    assert res.startswith("Error:") and "2 entries" in res
    assert mem_file.read_text(encoding="utf-8") == before


def test_concurrent_append_memory_preserves_all_distinct_notes(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()

    worker_count = 8
    barrier = threading.Barrier(worker_count)

    def _worker(idx: int) -> str:
        barrier.wait(timeout=5.0)
        return append_memory(workdir, f"Concurrent memory note {idx}")

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [pool.submit(_worker, i) for i in range(worker_count)]
        results = {idx: fut.result(timeout=10.0) for idx, fut in enumerate(futures)}

    assert len(results) == worker_count

    lines = (workdir / "MEMORY.md").read_text(encoding="utf-8").splitlines()
    successful_notes = [
        f"- Concurrent memory note {idx}"
        for idx, res in results.items()
        if res == "Saved 1 memory."
    ]
    assert len(successful_notes) == worker_count
    assert len(lines) == len(successful_notes)
    for note_line in successful_notes:
        assert lines.count(note_line) == 1
