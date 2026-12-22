from __future__ import annotations

import importlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from voice.audio import cleanup_temp_audio, record_voice, speech_to_text


def _setup_agent(
    tmp_path: Path,
    monkeypatch,
    side_effect,
    *,
    google_secret: str = "FAKE_GOOGLE_KEY_999",
    tavily_secret: str = "",
    aai_secret: str = "FAKE_AAI_KEY_999",
):
    import langchain.chat_models as lcm

    import config as cfg_mod

    workdir = tmp_path / "my_project"
    fake_cfg = cfg_mod.AppConfig(
        base_dir=tmp_path,
        workdir=workdir,
        google_api_key=google_secret,
        tavily_api_key=tavily_secret,
        assemblyai_api_key=aai_secret,
    )
    monkeypatch.setattr(cfg_mod, "load_config", lambda *_a, **_kw: fake_cfg)

    fake_model = MagicMock()
    bound_model = MagicMock()
    bound_model.invoke.side_effect = side_effect
    fake_model.bind_tools.return_value = bound_model
    monkeypatch.setattr(lcm, "init_chat_model", lambda *_a, **_kw: fake_model)

    import skyre

    importlib.reload(skyre)
    skyre.CURRENT_LANGUAGE = "en"
    skyre.PERMISSION_STORE.clear()
    return skyre, workdir, bound_model


def test_slash_commands_help_status_lang_tts_unknown_and_exit(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _wd, bound_model = _setup_agent(
            tmp_path,
            monkeypatch,
            [AIMessage(content="Should not be called")],
            google_secret="SECRET_GOOGLE_SHOULD_NOT_SHOW",
            aai_secret="SECRET_AAI_SHOULD_NOT_SHOW",
        )

        inputs = iter(
            [
                "/help",
                "/status",
                "/tts",
                "/tts",
                "/lang te",
                "/lang hi",
                "/lang en",
                "/lang",
                "2",
                "/unknown_cmd",
                "/exit",
            ]
        )
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))

        agent.chat(thread_id="cli-test")
        out = capsys.readouterr().out

        # None of the slash commands or unknown commands invoked the LLM
        assert bound_model.invoke.call_count == 0
        assert "/help" in out and "/status" in out and "/clear" in out
        assert "TTS: muted" in out
        assert "Text-to-speech enabled." in out
        assert "Text-to-speech muted." in out
        assert "Language set to Telugu" in out
        assert "Language set to Hindi" in out
        assert "Language set to English" in out
        assert "Unknown command: /unknown_cmd" in out
        assert "Goodbye!" in out
        assert "SECRET_GOOGLE_SHOULD_NOT_SHOW" not in out
        assert "SECRET_AAI_SHOULD_NOT_SHOW" not in out
    finally:
        os.chdir(orig_cwd)


def test_clear_command_preserves_workspace_memory_and_other_threads(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        seen_history_lengths: list[int] = []

        def fake_invoke(messages):
            seen_history_lengths.append(len(messages))
            return AIMessage(content="ok")

        agent, workdir, _ = _setup_agent(tmp_path, monkeypatch, fake_invoke)
        (workdir / "MEMORY.md").write_text("- Keep this memory\n", encoding="utf-8")
        custom_claude = "# Custom Rules\n- Keep CLAUDE.md\n"
        (workdir / "CLAUDE.md").write_text(custom_claude, encoding="utf-8")

        other_key = agent.permission_key({"name": "write_file", "args": {"file_path": "x.txt", "text": "1"}})
        this_key = agent.permission_key({"name": "write_file", "args": {"file_path": "y.txt", "text": "1"}})
        agent.PERMISSION_STORE.allow("other-thread", other_key)
        agent.PERMISSION_STORE.allow("active-thread", this_key)

        inputs = iter(["First turn", "/clear", "Fresh turn", "/exit"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))
        monkeypatch.setattr(agent, "speak", lambda *_a, **_kw: None)

        agent.chat(thread_id="active-thread")

        # Turn 1: [System, Human]; Turn 2 after /clear: [System, Human] (history reset)
        assert seen_history_lengths == [2, 2]
        assert (workdir / "MEMORY.md").read_text(encoding="utf-8") == "- Keep this memory\n"
        assert (workdir / "CLAUDE.md").read_text(encoding="utf-8") == custom_claude
        assert (workdir / "hello.py").exists()
        assert agent.PERMISSION_STORE.is_allowed("active-thread", this_key) is False
        assert agent.PERMISSION_STORE.is_allowed("other-thread", other_key) is True
    finally:
        os.chdir(orig_cwd)


def test_runtime_error_recovery_and_secret_redaction(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _wd, bound_model = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                ConnectionError("DNS failed with AIzaFakeSecretValue1234567890abcd"),
                ConnectionError("DNS failed with AIzaFakeSecretValue1234567890abcd"),
                ConnectionError("DNS failed with AIzaFakeSecretValue1234567890abcd"),
                TimeoutError("timed out after 30s"),
                TimeoutError("timed out after 30s"),
                TimeoutError("timed out after 30s"),
                RuntimeError("429 ResourceExhausted quota exceeded SECRET_G_999"),
                RuntimeError("429 ResourceExhausted quota exceeded SECRET_G_999"),
                RuntimeError("429 ResourceExhausted quota exceeded SECRET_G_999"),
                ValueError("Invalid model output"),
                AIMessage(content="Recovered cleanly!"),
            ],
            google_secret="SECRET_G_999",
        )
        monkeypatch.setattr(agent, "_llm_sleep", lambda *_a: None)

        inputs = iter(["t1", "t2", "t3", "t4", "t5", "/exit"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))
        monkeypatch.setattr(agent, "speak", lambda *_a, **_kw: None)

        agent.chat(thread_id="err-recovery")
        out = capsys.readouterr().out

        # Transient errors retry up to MAX_LLM_TRANSIENT_RETRIES (3 calls each); ValueError and success call once
        assert bound_model.invoke.call_count == 11
        assert "Network connection error" in out
        assert "Request timed out" in out
        assert "API rate limit or quota reached" in out
        assert "Invalid response or input" in out
        assert "Recovered cleanly!" in out
        assert "SECRET_G_999" not in out
        assert "AIzaFakeSecretValue1234567890abcd" not in out
    finally:
        os.chdir(orig_cwd)


def test_recursion_limit_handled_gracefully(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    try:
        counter = {"n": 0}

        def fake_invoke(messages):
            last_human = next(
                (m for m in reversed(messages) if isinstance(m, HumanMessage)),
                None,
            )
            if last_human and last_human.content == "loop forever":
                counter["n"] += 1
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "glob_search",
                            "args": {"pattern": "*.py"},
                            "id": f"id_{counter['n']}",
                        }
                    ],
                )
            return AIMessage(content="Normal reply after recursion error.")

        agent, _wd, _ = _setup_agent(tmp_path, monkeypatch, fake_invoke)

        inputs = iter(["loop forever", "normal question", "/exit"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))
        monkeypatch.setattr(agent, "speak", lambda *_a, **_kw: None)

        # Force low recursion limit so graph triggers real GraphRecursionError
        agent.chat(thread_id="rec-limit", recursion_limit=4)
        out = capsys.readouterr().out

        assert "recursion limit" in out.lower()
        assert "Normal reply after recursion error." in out
    finally:
        os.chdir(orig_cwd)


def test_keyboard_interruption_at_prompt_and_during_turn(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    try:
        def interrupt_turn(_messages):
            raise KeyboardInterrupt

        agent, _wd, _ = _setup_agent(tmp_path, monkeypatch, interrupt_turn)

        # First: KeyboardInterrupt during model turn, then KeyboardInterrupt at prompt
        prompt_calls = {"n": 0}

        def prompt_fn(*_a, **_kw):
            prompt_calls["n"] += 1
            if prompt_calls["n"] == 1:
                return "do work"
            raise KeyboardInterrupt

        monkeypatch.setattr(agent.console, "input", prompt_fn)
        agent.chat(thread_id="kbd-test")
        out = capsys.readouterr().out

        assert "Turn interrupted by user." in out
        assert "Goodbye!" in out
    finally:
        os.chdir(orig_cwd)


def test_voice_transcription_mocked_and_error_cases(
    tmp_path: Path, monkeypatch
) -> None:
    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"RIFF0000WAVE")

    # Missing API key
    import voice.audio as va

    monkeypatch.setattr(va.aai.settings, "api_key", "")
    with pytest.raises(ValueError, match="ASSEMBLYAI_API_KEY"):
        speech_to_text(str(audio_file), "en", api_key="")

    # Empty transcript
    fake_transcriber = MagicMock()
    fake_transcriber.transcribe.return_value = SimpleNamespace(
        status=va.aai.TranscriptStatus.completed,
        text="   ",
        error=None,
    )
    monkeypatch.setattr(va.aai, "Transcriber", lambda: fake_transcriber)
    assert speech_to_text(str(audio_file), "te", api_key="fake-aai") == ""

    # Error transcript
    fake_transcriber.transcribe.return_value = SimpleNamespace(
        status=va.aai.TranscriptStatus.error,
        text=None,
        error="Upstream ASR failure",
    )
    with pytest.raises(RuntimeError, match="Upstream ASR failure"):
        speech_to_text(str(audio_file), "hi", api_key="fake-aai")

    # Successful transcription passes selected language code
    captured_configs = []

    def ok_transcribe(path, config=None):
        captured_configs.append((path, config))
        return SimpleNamespace(
            status=va.aai.TranscriptStatus.completed,
            text="Fix add.py",
            error=None,
        )

    fake_transcriber.transcribe.side_effect = ok_transcribe
    assert speech_to_text(str(audio_file), "hi", api_key="fake-aai") == "Fix add.py"
    assert captured_configs[0][1].language_code == "hi"
    # User-owned audio file must never be deleted by cleanup_temp_audio
    assert cleanup_temp_audio(audio_file) is False
    assert audio_file.exists()


def test_voice_temp_file_cleanup_and_hitl_compatibility(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, workdir, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "voice_out.txt", "text": "from voice"},
                            "id": "v_write",
                        }
                    ],
                ),
                AIMessage(content="Denied voice write."),
            ],
        )

        temp_dir = tmp_path / "audio_tmp"
        temp_dir.mkdir()

        # Test record_voice temp creation + cleanup on mic error
        import voice.audio as va

        class FakeStreamSuccess:
            def __init__(self, samplerate, channels, callback):
                self._cb = callback

            def __enter__(self):
                self._cb(np.zeros((160, 1), dtype=np.float32), 160, None, None)
                return self

            def __exit__(self, *_args):
                return False

        class FakeStreamError:
            def __init__(self, **_kw):
                pass

            def __enter__(self):
                raise RuntimeError("No microphone available")

            def __exit__(self, *_args):
                return False

        monkeypatch.setattr(va.sd, "InputStream", FakeStreamError)
        with pytest.raises(RuntimeError, match="No microphone available"):
            record_voice(agent.console, temp_dir=temp_dir)
        assert list(temp_dir.iterdir()) == []

        # Test /voice -> transcription -> HITL permission (denied) -> temp cleanup
        monkeypatch.setattr(va.sd, "InputStream", FakeStreamSuccess)
        created_audio_paths: list[Path] = []

        def fake_record_voice():
            p = record_voice(agent.console, temp_dir=temp_dir)
            if p:
                created_audio_paths.append(Path(p))
            return p

        monkeypatch.setattr(agent, "record_voice", fake_record_voice)
        monkeypatch.setattr(agent, "speech_to_text", lambda p, lang: "Create voice_out.txt")
        monkeypatch.setattr(agent, "speak", lambda *_a, **_kw: None)

        # Prompt sequence: /voice, Enter to stop recording, 3 to deny HITL write_file, /exit
        inputs = iter(["/voice", "", "3", "/exit"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))

        agent.chat(thread_id="voice-hitl")
        out = capsys.readouterr().out

        assert "You said: Create voice_out.txt" in out
        assert not (workdir / "voice_out.txt").exists()
        assert len(created_audio_paths) == 1
        assert created_audio_paths[0].parent == temp_dir
        assert not created_audio_paths[0].exists()
        # No voice.wav left inside workspace
        assert not (workdir / "voice.wav").exists()

        # Also verify temp file is cleaned up when transcription fails
        monkeypatch.setattr(
            agent,
            "speech_to_text",
            lambda *_a: (_ for _ in ()).throw(RuntimeError("AssemblyAI down")),
        )
        inputs2 = iter(["/voice", "", "/exit"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs2))
        agent.chat(thread_id="voice-err-cleanup")
        assert list(temp_dir.iterdir()) == []
    finally:
        os.chdir(orig_cwd)


def test_ask_permission_interrupt_denies_safely(
    tmp_path: Path, monkeypatch
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _wd, _ = _setup_agent(tmp_path, monkeypatch, [AIMessage(content="ok")])

        def interrupt_prompt(*_a, **_kw):
            raise KeyboardInterrupt

        monkeypatch.setattr(agent.console, "input", interrupt_prompt)
        decisions = agent.ask_permission(
            [
                {"tool": "write_file", "args": {"file_path": "a.txt", "text": "1"}},
                {"tool": "terminal", "args": {"commands": "echo hi"}},
            ]
        )
        assert decisions == ["no", "no"]
    finally:
        os.chdir(orig_cwd)


def test_tts_starts_disabled_and_toggles_cleanly(tmp_path: Path, monkeypatch, capsys) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _wd, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(content="First silent reply."),
                AIMessage(content="Second spoken reply."),
                AIMessage(content="Third silent reply."),
            ],
        )
        spoken: list[tuple[str, str]] = []
        monkeypatch.setattr(agent, "speak", lambda text, lang="en": spoken.append((text, lang)))

        inputs = iter(["turn 1", "/tts", "turn 2", "/tts", "turn 3", "/exit"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))

        agent.chat(thread_id="tts-toggle")
        out = capsys.readouterr().out

        assert spoken == [("Second spoken reply.", "en")]
        assert "Text-to-speech enabled." in out
        assert "Text-to-speech muted." in out
    finally:
        os.chdir(orig_cwd)


def test_tts_runtime_exception_and_keyboard_interrupt_never_crash_cli(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from rich.console import Console

    import voice.audio as va

    # 1. Direct voice.audio.speak(): handles Exception and KeyboardInterrupt and stops engine
    stop_calls = {"n": 0}

    class FakeEngine:
        def say(self, _text: str) -> None:
            pass

        def runAndWait(self) -> None:
            raise KeyboardInterrupt

        def stop(self) -> None:
            stop_calls["n"] += 1

    buf_console = Console(record=True)
    monkeypatch.setattr(va.pyttsx3, "init", lambda: FakeEngine())
    va.speak("hello world", "en", console=buf_console)
    assert stop_calls["n"] == 1
    assert "Speech playback interrupted." in buf_console.export_text()

    buf_console2 = Console(record=True)
    monkeypatch.setattr(
        va.pyttsx3,
        "init",
        lambda: (_ for _ in ()).throw(RuntimeError("audio failure secret_tok")),
    )
    va.speak(
        "hello world",
        "en",
        console=buf_console2,
        redact_fn=lambda s: s.replace("secret_tok", "[REDACTED]"),
    )
    err_text = buf_console2.export_text()
    assert "TTS unavailable:" in err_text
    assert "secret_tok" not in err_text
    assert "[REDACTED]" in err_text

    # 2. CLI chat loop survives both RuntimeError and KeyboardInterrupt from speak()
    orig_cwd = Path.cwd()
    try:
        agent, _wd, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [
                AIMessage(content="Reply 1"),
                AIMessage(content="Reply 2"),
                AIMessage(content="Reply 3"),
            ],
            google_secret="SUPER_SECRET_TTS_KEY",
        )
        calls = {"n": 0}

        def flaky_speak(_text: str, _lang: str = "en") -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom SUPER_SECRET_TTS_KEY")
            raise KeyboardInterrupt

        monkeypatch.setattr(agent, "speak", flaky_speak)
        inputs = iter(["/tts", "q1", "q2", "/tts", "q3", "/exit"])
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))

        agent.chat(thread_id="tts-resilience")
        out = capsys.readouterr().out

        assert calls["n"] == 2
        assert "TTS unavailable:" in out
        assert "SUPER_SECRET_TTS_KEY" not in out
        assert "Speech playback interrupted." in out
        assert "Reply 3" in out
        assert "Goodbye!" in out
    finally:
        os.chdir(orig_cwd)


def test_system_prompt_encourages_concise_non_repetitive_responses(tmp_path: Path) -> None:
    from agent.prompts import build_system_prompt

    content = str(build_system_prompt(tmp_path).content)
    assert "RESPONSE STYLE:" in content
    assert "concise and direct" in content
    assert "explicitly requested" in content
    assert "Do not narrate obvious tool operations" in content
    assert "Do not repeat the same explanation before and after tool execution" in content
    assert "one final answer" in content


def test_confirm_yes_no_renders_bracket_and_validates_inputs(
    tmp_path: Path, monkeypatch
) -> None:
    import io

    from rich.console import Console

    orig_cwd = Path.cwd()
    try:
        agent, _, _ = _setup_agent(tmp_path, monkeypatch, [AIMessage(content="ok")])
        buf = io.StringIO()
        test_console = Console(file=buf, force_terminal=False, color_system=None)
        monkeypatch.setattr(agent, "console", test_console)

        # 1) Invalid input re-prompts, then 'y' confirms; rendered prompt shows '[y/N]'
        inputs = iter(["maybe", "y"])
        monkeypatch.setattr("builtins.input", lambda *_a, **_kw: next(inputs))
        assert agent._confirm_yes_no("Proceed with rollback?") is True
        rendered = buf.getvalue()
        assert "Proceed with rollback? [y/N]:" in rendered
        assert "Invalid choice. Please enter y or n (default: N)." in rendered

        # 2) 'yes' confirms; empty Enter, 'n', 'no', and KeyboardInterrupt default to False
        buf.truncate(0)
        buf.seek(0)
        monkeypatch.setattr("builtins.input", lambda *_a, **_kw: "YES")
        assert agent._confirm_yes_no("Resume pending tool execution?") is True
        assert "Resume pending tool execution? [y/N]:" in buf.getvalue()

        for val in ("", "n", "NO"):
            monkeypatch.setattr("builtins.input", lambda *_a, v=val, **_kw: v)
            assert agent._confirm_yes_no("Proceed with rollback?") is False

        def _raise_ki(*_a, **_kw):
            raise KeyboardInterrupt()

        monkeypatch.setattr("builtins.input", _raise_ki)
        assert agent._confirm_yes_no("Proceed with rollback?") is False
    finally:
        os.chdir(orig_cwd)


def test_phase14_1_grouped_help_command_topics_and_typo_suggestions(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _wd, bound_model = _setup_agent(
            tmp_path,
            monkeypatch,
            [AIMessage(content="Should not be called")],
        )
        inputs = iter(
            [
                "/help",
                "/help rollback",
                "/help /provider",
                "/help rolback",
                "/stauts",
                "/exit",
            ]
        )
        monkeypatch.setattr(agent.console, "input", lambda *_a, **_kw: next(inputs))

        agent.chat(thread_id="cli-14-1")
        out = capsys.readouterr().out

        assert bound_model.invoke.call_count == 0
        # Welcome banner includes active provider & model
        assert "Provider: gemini | Model:" in out
        # Grouped /help sections
        assert "Session & Inspection" in out
        assert "Changes & Rollback" in out
        assert "Providers & Models" in out
        assert "Voice & Language" in out
        # Focused /help <command> output
        assert "Help: /rollback" in out
        assert "Help: /provider" in out
        # Typo suggestions
        assert "No help entry for rolback" in out
        assert "Did you mean /rollback?" in out
        assert "Unknown command: /stauts" in out
        assert "Did you mean /status?" in out
    finally:
        os.chdir(orig_cwd)


def test_phase14_1_inspection_isolation_and_startup_secret_redaction(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    orig_cwd = Path.cwd()
    try:
        agent, _wd, _ = _setup_agent(
            tmp_path,
            monkeypatch,
            [AIMessage(content="ok")],
            google_secret="AIzaPhase14SecretKey1234567890",
        )
        cfg = agent.build_run_config("t-14-1-iso")

        # Actionable recovery hints in format_runtime_error without leaking secrets
        auth_msg = agent.format_runtime_error(
            RuntimeError("401 Unauthorized AIzaPhase14SecretKey1234567890")
        )
        assert "/provider" in auth_msg
        assert "AIzaPhase14SecretKey1234567890" not in auth_msg

        mnf_msg = agent.format_runtime_error(
            RuntimeError("404 model not found: bad-model AIzaPhase14SecretKey1234567890")
        )
        assert "/model" in mnf_msg
        assert "AIzaPhase14SecretKey1234567890" not in mnf_msg

        # Inspection wrappers handle WorkspaceIsolationError gracefully
        bad_cfg = {"configurable": {"thread_id": "t-14-1-iso", "workspace_id": "wrong-ws"}}
        for fn in (
            agent.show_plan,
            agent.show_changes,
            agent.show_report,
            agent.show_diagnostics,
            agent.show_trace,
        ):
            fn(bad_cfg)
        out = capsys.readouterr().out
        assert out.count("WorkspaceIsolationError") >= 5 or "Unexpected error" in out

        # main() redacts secret values from startup configuration errors on stderr
        def _fail_cfg(*_a, **_kw):
            raise ValueError("Invalid key AIzaPhase14SecretKey1234567890")

        monkeypatch.setattr(agent, "configure_workspace", _fail_cfg)
        rc = agent.main(["--workdir", str(tmp_path)])
        assert rc == 1
        err = capsys.readouterr().err
        assert "Configuration error:" in err
        assert "AIzaPhase14SecretKey1234567890" not in err

        # Cleanup active checkpointer
        assert cfg["configurable"]["thread_id"] == "t-14-1-iso"
    finally:
        os.chdir(orig_cwd)
