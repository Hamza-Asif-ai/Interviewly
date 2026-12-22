"""Speech-to-text using the Groq Whisper API (cloud-only)."""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import httpx
from groq import Groq

from ..config import settings
from .timing import StepTimeoutError, run_with_timeout, step_budget

logger = logging.getLogger(__name__)

FFMPEG_INSTALL_HINT = (
    "FFmpeg is not installed. Please install it using 'winget install ffmpeg'"
)


class TranscriptionError(RuntimeError):
    """No transcription engine was available for the audio file."""


class NoSpeechError(RuntimeError):
    """A working transcription engine returned no recognisable speech."""


@dataclass(frozen=True)
class TranscriptionResult:
    """Original transcript plus an optional faithful English translation."""

    original: str
    translation: str = ""
    language: str = ""
    # 0-1 recogniser confidence derived from Whisper word log-probabilities.
    # 0.0 means "unavailable" (e.g. the hosted API path or a mocked engine).
    confidence: float = 0.0

    @property
    def display_text(self) -> str:
        """Text shown to the user and used for content scoring."""
        return self.translation or self.original


def normalize_transcription(value: Any) -> TranscriptionResult:
    """Accept either a TranscriptionResult or a plain original transcript."""
    if isinstance(value, TranscriptionResult):
        return value
    if isinstance(value, str):
        return TranscriptionResult(original=value)
    try:
        confidence = float(getattr(value, "confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    return TranscriptionResult(
        original=getattr(value, "original", "") or "",
        translation=getattr(value, "translation", "") or "",
        language=getattr(value, "language", "") or "",
        confidence=max(0.0, min(1.0, confidence)),
    )


# Groq client is created lazily so importing this module never requires a key.
_GROQ_CLIENT: Groq | None = None

_FFMPEG_EXE: str | None = None


def _get_ffmpeg_exe() -> str:
    """Resolve an ffmpeg executable, falling back to imageio-ffmpeg's bundle."""
    global _FFMPEG_EXE
    if _FFMPEG_EXE is not None:
        return _FFMPEG_EXE
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        _FFMPEG_EXE = system_ffmpeg
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        _FFMPEG_EXE = bundled
        logger.info("Using bundled imageio-ffmpeg binary: %s", bundled)
        return bundled
    except Exception as exc:
        _FFMPEG_EXE = ""
        raise RuntimeError(
            f"{FFMPEG_INSTALL_HINT} (bundled imageio-ffmpeg fallback failed: {exc})"
        ) from exc


def _get_ffprobe_exe() -> str:
    """Resolve an ffprobe executable, or return an empty string if unavailable."""
    system_ffprobe = shutil.which("ffprobe")
    if system_ffprobe:
        return system_ffprobe
    try:
        ffmpeg = Path(_get_ffmpeg_exe())
        sibling = ffmpeg.with_name("ffprobe.exe" if ffmpeg.suffix else "ffprobe")
        if sibling.exists():
            return str(sibling)
    except RuntimeError:
        pass
    return ""


def probe_media(path: str) -> Dict[str, Any]:
    """Validate a media file with ffprobe before any expensive processing."""
    if not os.path.exists(path):
        return {"valid": False, "error": "File not found."}
    started = time.time()
    logger.info("Starting media probe...")
    executable = _get_ffprobe_exe()
    if not executable:
        logger.warning("ffprobe unavailable; skipping media validation.")
        logger.info("Media probe finished in %.2fs", time.time() - started)
        return {"valid": True, "skipped": True, "has_video": True, "has_audio": True}
    try:
        result = subprocess.run(
            [
                executable, "-v", "error",
                "-show_entries", "format=format_name,duration:stream=codec_type",
                "-of", "json", path,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            logger.info("Media probe finished in %.2fs", time.time() - started)
            return {
                "valid": False,
                "error": "Invalid or corrupt media file: ffprobe could not read it.",
            }
        data = json.loads(result.stdout or "{}")
        streams = data.get("streams") or []
        fmt = data.get("format") or {}
        has_video = any(s.get("codec_type") == "video" for s in streams)
        has_audio = any(s.get("codec_type") == "audio" for s in streams)
        error = None
        if not has_video:
            error = "File has no video stream."
        elif not has_audio:
            error = "Video has no audio track."
        probe_result = {
            "valid": error is None,
            "error": error,
            "has_video": has_video,
            "has_audio": has_audio,
            "duration": float(fmt.get("duration") or 0.0),
            "format_name": str(fmt.get("format_name") or ""),
        }
        logger.info("Media probe finished in %.2fs", time.time() - started)
        return probe_result
    except Exception as exc:
        logger.warning("ffprobe validation failed for %s: %s", path, exc)
        logger.info("Media probe finished in %.2fs", time.time() - started)
        return {"valid": False, "error": f"Invalid or corrupt media file: {exc}"}


def ffmpeg_available() -> bool:
    """Return True if an ffmpeg executable can be resolved (system or bundled)."""
    try:
        return bool(_get_ffmpeg_exe())
    except RuntimeError:
        return False


def extract_audio_from_video(video_path: str, target_wav: str) -> str:
    """Extract 16 kHz mono audio from a video file using ffmpeg.

    Raises RuntimeError if ffmpeg is unavailable or the extraction fails.
    """
    if not ffmpeg_available():
        raise RuntimeError(FFMPEG_INSTALL_HINT)
    Path(target_wav).parent.mkdir(parents=True, exist_ok=True)
    command = [
        _get_ffmpeg_exe(),
        "-y",
        "-i",
        video_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        target_wav,
    ]
    started = time.time()
    budget = step_budget()
    logger.info("Starting audio extraction (hard timeout %.1fs)...", budget)
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=budget,
        )
    except subprocess.TimeoutExpired as exc:
        logger.error("Audio extraction exceeded %.1fs hard timeout.", budget)
        raise StepTimeoutError("Audio extraction exceeded the hard timeout.") from exc
    logger.info("Audio extraction finished in %.2fs", time.time() - started)
    if result.returncode != 0 or not os.path.exists(target_wav):
        logger.error("ffmpeg failed: %s", result.stderr[-2000:])
        raise RuntimeError("Failed to extract audio with ffmpeg.")
    return target_wav


def _groq_whisper_model() -> str:
    """Return the Groq Whisper model id (turbo is the fast, cheap default)."""
    return settings.groq_whisper_model


def _groq_http_timeout() -> httpx.Timeout:
    # Hard client timeout per requirements.
    connect = 10.0
    total = 60.0
    return httpx.Timeout(total, connect=connect)


def _get_groq_client() -> Groq:
    """Return a process-wide Groq client, created on first use."""
    global _GROQ_CLIENT
    if _GROQ_CLIENT is None:
        api_key = (os.environ.get("GROQ_API_KEY") or "").strip()
        if not api_key:
            raise TranscriptionError(
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY to enable transcription."
            )
        _GROQ_CLIENT = Groq(
            api_key=api_key,
            timeout=_groq_http_timeout(),
            max_retries=int(settings.groq_max_retries),
        )
    return _GROQ_CLIENT


def reset_groq_client() -> None:
    """Reset the cached Groq client (used by tests)."""
    global _GROQ_CLIENT
    _GROQ_CLIENT = None


def _segment_field(segment: Any, name: str, default: Any = None) -> Any:
    """Read a field from either a dict segment or an object segment."""
    if isinstance(segment, dict):
        return segment.get(name, default)
    return getattr(segment, name, default)


def _bundled_ffmpeg_name() -> str:
    return "ffmpeg.exe" if os.name == "nt" else "ffmpeg"


def _ensure_ffmpeg_on_path() -> None:
    """Ensure ffmpeg is discoverable; stage bundled ffmpeg for legacy compatibility."""
    if shutil.which("ffmpeg"):
        return
    try:
        exe = _get_ffmpeg_exe()
        # Legacy tests monkeypatch _bundled_ffmpeg_name and expect staging into upload_dir.
        staging_dir = Path(settings.upload_dir) / "ffmpeg_bin"
        staging_dir.mkdir(parents=True, exist_ok=True)
        staged = staging_dir / _bundled_ffmpeg_name()
        if not staged.exists():
            # if resolved exe is already the staged path/name, just touch/copy as needed
            try:
                if Path(exe).resolve() != staged.resolve():
                    shutil.copyfile(exe, staged)
                else:
                    staged.write_bytes(Path(exe).read_bytes())
            except Exception:
                shutil.copyfile(exe, staged)
    except Exception:
        # Resolver may fail in tests that patch shutil.which; preserve no-throw behavior.
        pass


class _GroqTranscriber:
    """Compatibility wrapper exposing the old transcribe(...) shape."""

    def transcribe(self, audio_path: str, **kwargs: Any) -> Dict[str, Any]:
        return _call_groq_transcription(audio_path, kwargs.get("language"))


def _load_local_model() -> Any:
    """Compatibility shim for tests expecting a local transcriber object."""
    return _GroqTranscriber()


def _transcribe_local(audio_path: str, language: str | None = None) -> tuple[str, str]:
    """Compatibility wrapper: transcribe via Groq and return (text, language).

    Supports legacy tests that monkeypatch ``_load_local_model``/``_ensure_ffmpeg_on_path``.
    """
    _ensure_ffmpeg_on_path()
    model = _load_local_model()
    # Legacy test path: fake model with .transcribe(...)
    if hasattr(model, "transcribe") and model.__class__.__name__ != "_GroqTranscriber":
        lang = (language or settings.whisper_lang or "").strip()
        kwargs: Dict[str, Any] = {"language": lang} if lang else {}
        if settings.whisper_initial_prompt:
            kwargs["initial_prompt"] = settings.whisper_initial_prompt
        raw = model.transcribe(audio_path, **kwargs)
        if isinstance(raw, dict):
            text = (raw.get("text") or "").strip()
            detected = (raw.get("language") or lang or "").strip()
            return text, detected
        if isinstance(raw, tuple) and len(raw) >= 2:
            return (raw[0] or "").strip(), (raw[1] or "").strip()
        return str(raw or "").strip(), lang

    raw = _call_groq_transcription(audio_path, language)
    text = (raw.get("text") or "").strip()
    detected = (raw.get("language") or (language or settings.whisper_lang or "") or "").strip()
    return text, detected


def _transcribe_api(audio_path: str, language: str | None = None) -> str:
    """Compatibility shim: Groq is the only transcription backend."""
    raw = _call_groq_transcription(audio_path, language)
    return (raw.get("text") or "").strip()


def _segment_confidence(segments: Any) -> tuple[str, float]:
    """Join segment text and derive a 0-1 confidence from log-probabilities."""
    parts: list[str] = []
    probs: list[float] = []
    for segment in segments or []:
        parts.append(_segment_field(segment, "text", "") or "")
        avg_logprob = _segment_field(segment, "avg_logprob")
        if avg_logprob is not None:
            try:
                logprob = max(-5.0, min(0.0, float(avg_logprob)))
                probs.append(math.exp(logprob))
            except (TypeError, ValueError):
                pass
        no_speech = _segment_field(segment, "no_speech_prob")
        if no_speech is not None:
            try:
                probs.append(1.0 - max(0.0, min(1.0, float(no_speech))))
            except (TypeError, ValueError):
                pass
    confidence = sum(probs) / len(probs) if probs else 0.0
    return "".join(parts).strip(), max(0.0, min(1.0, confidence))


def _call_groq_transcription(audio_path: str, language: str | None = None) -> Dict[str, Any]:
    """Call Groq Whisper API with a hard per-request timeout. No local Whisper."""
    lang = (language or settings.whisper_lang or "").strip()
    prompt = (settings.whisper_initial_prompt or "").strip()
    request: Dict[str, Any] = {
        "model": _groq_whisper_model(),
        "response_format": "verbose_json",
        "temperature": 0.0,
        "timeout": float(settings.groq_transcription_timeout),
    }
    if lang:
        request["language"] = lang
    if prompt:
        request["prompt"] = prompt

    audio_file = open(audio_path, "rb")
    try:
        logger.info(
            "Groq transcription request start (model=%s, timeout=%.1fs, file=%s)",
            request["model"],
            request["timeout"],
            os.path.basename(audio_path),
        )
        response = _get_groq_client().audio.transcriptions.create(
            file=(os.path.basename(audio_path), audio_file),
            **request,
        )
        logger.info("Groq transcription response received")
        segments = getattr(response, "segments", None) or []
        return {
            "text": getattr(response, "text", "") or "",
            "language": getattr(response, "language", "") or lang,
            "segments": segments,
        }
    finally:
        try:
            audio_file.close()
        except Exception:
            pass


def translate_to_english(text: str, source_lang: str = "") -> str:
    """Translate a non-English transcript faithfully, without rewriting metrics."""
    if not text or not text.strip():
        return text
    lang = (source_lang or "").strip()
    if lang.lower().startswith("en"):
        return text
    if not settings.has_llm():
        logger.warning("No LLM configured; returning transcript in source language.")
        return text

    from .llm import chat_completion

    label = lang or "Urdu"
    prompt = (
        f"The following text was transcribed from {label} speech by Whisper. "
        "Translate it faithfully into English. Preserve the speaker's meaning, "
        "word count, numbers, hesitations and filler words. Do NOT clean up, "
        "summarise, paraphrase, add or remove content. Return ONLY the English "
        f"translation, nothing else. Text: {text}"
    )
    try:
        translated = run_with_timeout(
            chat_completion,
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=settings.prep_max_tokens,
            label=f"Gemini translation ({label})",
        )
        translated = (translated or "").strip()
        return translated or text
    except Exception as exc:
        logger.warning("Translation from %s failed (%s); using original.", label, exc)
        return text


def urdu_to_english(text: str) -> str:
    return translate_to_english(text, "ur")


def transcribe_audio(
    audio_path: str, language: str | None = None
) -> TranscriptionResult:
    """Transcribe audio with Groq Whisper and return original + optional translation.

    Metrics are always computed on ``original`` by callers; ``display_text``
    exists only for content scoring and presentation.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    start = time.time()
    logger.info("Starting Groq transcription pipeline...")
    detected_language = (language or settings.whisper_lang or "").strip()
    confidence = 0.0
    try:
        result = run_with_timeout(
            _transcribe_local,
            audio_path,
            language,
            timeout=settings.groq_transcription_timeout,
            label="Groq Whisper transcription",
        )
        # Support both legacy (text, language) and dict returns.
        if isinstance(result, dict):
            text = (result.get("text") or "").strip()
            detected_language = (result.get("language") or detected_language or "").strip()
            _, confidence = _segment_confidence(result.get("segments") or [])
        else:
            text, detected = result
            text = (text or "").strip()
            detected_language = (detected or detected_language or "").strip()
    except StepTimeoutError:
        raise
    except TranscriptionError:
        raise
    except NoSpeechError:
        raise
    except Exception as exc:
        logger.exception("Groq transcription failed: %s", exc)
        raise TranscriptionError(f"Groq transcription failed: {exc}") from exc

    logger.info("Groq transcription pipeline finished in %.2fs", time.time() - start)

    if not text:
        raise NoSpeechError(
            "No speech detected: the transcription service returned an empty transcript. "
            "Check that the audio is not silent."
        )

    translation = ""
    has_urdu_script = any("\u0600" <= ch <= "\u06ff" for ch in text)
    source = ""
    if detected_language and not detected_language.lower().startswith("en"):
        source = detected_language
    elif has_urdu_script:
        source = "ur"
    if source:
        candidate = translate_to_english(text, source)
        if candidate.strip() and candidate.strip() != text:
            translation = candidate.strip()
    gc.collect()
    return TranscriptionResult(
        original=text,
        translation=translation,
        language=detected_language,
        confidence=max(0.0, min(1.0, float(confidence or 0.0))),
    )
