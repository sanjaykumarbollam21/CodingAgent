from __future__ import annotations

import ctypes
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import assemblyai as aai
import numpy as np
import pyttsx3
import sounddevice as sd
import soundfile as sf
from rich.console import Console
from rich.markup import escape

SUPPORTED_LANGUAGES: dict[str, dict[str, str]] = {
    "en": {"name": "English", "native": "English", "aai_code": "en", "tts_code": "en"},
    "te": {"name": "Telugu", "native": "తెలుగు", "aai_code": "te", "tts_code": "te"},
    "hi": {"name": "Hindi", "native": "हिन्दी", "aai_code": "hi", "tts_code": "hi"},
}

LANGUAGE_ALIASES: dict[str, str] = {
    "1": "en",
    "en": "en",
    "english": "en",
    "2": "te",
    "te": "te",
    "telugu": "te",
    "తెలుగు": "te",
    "3": "hi",
    "hi": "hi",
    "hindi": "hi",
    "हिन्दी": "hi",
    "हिंदी": "hi",
}

_TEMP_AUDIO_PREFIX = "coding_agent_voice_"


def resolve_language(value: str) -> str | None:
    """Resolve a language name, code, or menu number to a supported language key."""
    return LANGUAGE_ALIASES.get(value.strip().lower())


def cleanup_temp_audio(audio_path: str | Path | None) -> bool:
    """Delete a temporary audio recording created by record_voice().

    Never deletes arbitrary user-owned audio files outside the temp recording prefix.
    """
    if not audio_path:
        return False
    p = Path(audio_path)
    if not p.name.startswith(_TEMP_AUDIO_PREFIX):
        return False
    try:
        if p.is_file():
            p.unlink()
            return True
    except OSError:
        return False
    return False


def record_voice(
    console: Console,
    *,
    temp_dir: Path | None = None,
) -> str | None:
    """Record microphone audio until Enter is pressed into a temporary WAV file."""
    chunks: list[np.ndarray] = []

    def save_chunk(indata, frames, time, status):
        chunks.append(indata.copy())

    with tempfile.NamedTemporaryFile(
        prefix=_TEMP_AUDIO_PREFIX,
        suffix=".wav",
        dir=str(temp_dir) if temp_dir is not None else None,
        delete=False,
    ) as tmp:
        voice_path = Path(tmp.name)

    try:
        with sd.InputStream(samplerate=16000, channels=1, callback=save_chunk):
            console.input("[bold red]● Recording[/] Press Enter to stop ")
        if not chunks:
            cleanup_temp_audio(voice_path)
            return None
        sf.write(str(voice_path), np.concatenate(chunks), 16000)
        return str(voice_path)
    except (KeyboardInterrupt, EOFError):
        cleanup_temp_audio(voice_path)
        return None
    except Exception:
        cleanup_temp_audio(voice_path)
        raise


def speech_to_text(
    audio_path: str | None,
    language_code: str = "en",
    *,
    api_key: str | None = None,
) -> str:
    """Transcribe an audio file to text in the selected language using AssemblyAI."""
    if not audio_path:
        return ""
    effective_key = (api_key if api_key is not None else (aai.settings.api_key or "")).strip()
    if not effective_key:
        raise ValueError("ASSEMBLYAI_API_KEY is missing from .env.")
    aai.settings.api_key = effective_key

    audio_file = Path(audio_path)
    if not audio_file.is_file():
        raise FileNotFoundError("Recorded audio file is missing or unreadable.")

    lang_info = SUPPORTED_LANGUAGES.get(language_code, SUPPORTED_LANGUAGES["en"])
    config = aai.TranscriptionConfig(
        language_code=lang_info["aai_code"],
        speech_models=["universal-2"],
    )
    transcript = aai.Transcriber().transcribe(str(audio_file), config=config)
    if transcript.status == aai.TranscriptStatus.error:
        raise RuntimeError(transcript.error or "Transcription failed.")
    return (transcript.text or "").strip()


def _play_mp3_windows(path: str) -> None:
    """Play an MP3 file synchronously using the built-in Windows MCI API."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        raise RuntimeError("Windows MCI playback is only supported on Windows.")
    mci = windll.winmm
    buf = ctypes.create_unicode_buffer(256)
    try:
        for cmd in (
            f'open "{path}" type mpegvideo alias tts_audio',
            "play tts_audio wait",
        ):
            err = mci.mciSendStringW(cmd, buf, 256, 0)
            if err != 0:
                mci.mciGetErrorStringW(err, buf, 256)
                raise RuntimeError(f"Audio playback error {err}: {buf.value}")
    finally:
        mci.mciSendStringW("close tts_audio", None, 0, 0)


def speak(
    text: str,
    language_code: str = "en",
    *,
    console: Console | None = None,
    redact_fn: Callable[[str], str] | None = None,
) -> None:
    """Read the agent's final response out loud in the active language."""
    cleaned = text.replace("`", "").replace("*", "").replace("#", "").strip()
    if not cleaned:
        return
    engine = None
    tmp_path: str | None = None
    try:
        if language_code == "en":
            engine = pyttsx3.init()
            engine.say(cleaned)
            engine.runAndWait()
            return
        if language_code not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported TTS language: {language_code}")
        from gtts import gTTS

        tts_code = SUPPORTED_LANGUAGES[language_code]["tts_code"]
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = tmp.name
        gTTS(text=cleaned, lang=tts_code).save(tmp_path)
        _play_mp3_windows(tmp_path)
    except KeyboardInterrupt:
        if console is not None:
            console.print("\n[yellow]Speech playback interrupted.[/]")
    except Exception as exc:  # noqa: BLE001 - optional TTS backend (gTTS/pyttsx3/audio) must degrade gracefully.
        if console is not None:
            msg = redact_fn(str(exc)) if redact_fn else str(exc)
            console.print(f"[yellow]TTS unavailable:[/] {escape(msg)}")
    finally:
        if engine is not None:
            try:
                engine.stop()
            except (RuntimeError, OSError, AttributeError):
                pass
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
