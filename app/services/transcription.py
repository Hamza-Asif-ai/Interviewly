"""Speech-to-text: Groq-hosted Whisper with fallback to the OpenAI-compatible API."""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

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


# Side-channel for ASR confidence. ``_transcribe_local`` must keep its public
# 2-tuple ``(text, language)`` contract (callers and tests patch it), so the
# confidence produced by the detailed path is published here instead of being
# returned from the wrapper.
_LOCAL_CONFIDENCE = 0.0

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
    configured = (os.environ.get("GROQ_WHISPER_MODEL") or "").strip()
    return configured or "whisper-large-v3-turbo"


def _get_groq_client() -> Groq:
    """Return a process-wide Groq client, created on first use."""
    global _GROQ_CLIENT
    if _GROQ_CLIENT is None:
        client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
        _GROQ_CLIENT = client
    return _GROQ_CLIENT


class _GroqTranscriber:
    """Drop-in ``WhisperModel`` replacement backed by the Groq Whisper API.

    ``transcribe`` mirrors the subset of the faster-whisper signature that the
    pipeline used, so callers keep the same ``(text, language, segments)``
    contract. ``response_format="verbose_json"`` is required so the API returns
    segment timestamps and the confidence fields used downstream.
    """

    def transcribe(self, audio_path: str, **kwargs: Any) -> Dict[str, Any]:
        language = str(kwargs.get("language") or "").strip()
        prompt = str(
            kwargs.get("initial_prompt") or kwargs.get("prompt") or ""
        ).strip()
        request: Dict[str, Any] = {
            "model": _groq_whisper_model(),
            "response_format": "verbose_json",
            "temperature": float(kwargs.get("temperature", 0.0) or 0.0),
        }
        if language:
            request["language"] = language
        if prompt:
            request["prompt"] = prompt
        with open(audio_path, "rb") as audio_file:
            response = _get_groq_client().audio.transcriptions.create(
                file=(os.path.basename(audio_path), audio_file),
                **request,
            )
        segments = getattr(response, "segments", None) or []
        return {
            "text": getattr(response, "text", "") or "",
            "language": getattr(response, "language", "") or language,
            "segments": segments,
        }


def _load_local_model() -> _GroqTranscriber:
    """Return the Groq-backed transcriber (name kept for API compatibility)."""
    return _GroqTranscriber()


def _bundled_ffmpeg_name() -> str:
    return "ffmpeg.exe" if os.name == "nt" else "ffmpeg"


def _ensure_ffmpeg_on_path() -> None:
    """Stage the bundled ffmpeg binary for any subprocess-based audio consumer."""
    if shutil.which("ffmpeg"):
        return
    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        staging_dir = Path(settings.upload_dir) / "ffmpeg_bin"
        staging_dir.mkdir(parents=True, exist_ok=True)
        staged = staging_dir / _bundled_ffmpeg_name()
        if not staged.exists():
            shutil.copyfile(bundled, staged)
        os.chmod(staged, 0o755)

        os.environ["AUDIO_TOOLS_FFMPEG"] = str(staged)
        bindir = str(staging_dir)
        if bindir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
    except Exception as exc:  # pragma: no cover
        logger.debug("Could not stage bundled ffmpeg: %s", exc)


def _segment_field(segment: Any, name: str, default: Any = None) -> Any:
    """Read a field from either a dict segment or an object segment."""
    if isinstance(segment, dict):
        return segment.get(name, default)
    return getattr(segment, name, default)


def _segment_confidence(segments: Any) -> tuple[str, float]:
    """Join segment text and derive a 0-1 confidence from log-probabilities.

    Groq's verbose_json response (and faster-whisper before it) exposes
    ``avg_logprob`` (log probability of the segment) and ``no_speech_prob``.
    Groq returns segments as plain dicts, so fields are read from dicts and
    objects alike. We convert both into probabilities and average them so
    clarity can reflect what the recogniser actually heard. Any engine that
    does not expose these fields yields 0.0 ("unavailable").
    """
    import math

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


def _transcribe_local_detailed(
    audio_path: str, language: str | None = None
) -> tuple[str, str, float]:
    """Transcribe with Groq and return (text, language, confidence)."""
    _ensure_ffmpeg_on_path()
    model = _load_local_model()
    lang = (language or settings.whisper_lang or "").strip()
    kwargs: Dict[str, Any] = {"language": lang} if lang else {}
    # The initial prompt biases the model toward interview vocabulary and
    # proper nouns. The legacy beam/conditioning hints are accepted (and
    # ignored) by the Groq transcriber so existing callers keep working.
    kwargs.update(
        {
            "beam_size": settings.whisper_beam_size,
            "condition_on_previous_text": False,
            "temperature": 0.0,
        }
    )
    if settings.whisper_initial_prompt:
        kwargs["initial_prompt"] = settings.whisper_initial_prompt
    raw = model.transcribe(audio_path, **kwargs)
    confidence = 0.0
    if isinstance(raw, tuple):
        # Some engines return (segment_iterator, transcription_info).
        segments, info = raw[0], raw[1]
        text, confidence = _segment_confidence(segments)
        detected = (getattr(info, "language", "") or lang or "").strip()
    else:
        data = raw or {}
        text = (data.get("text") or "").strip()
        detected = (data.get("language") or lang or "").strip()
        _, confidence = _segment_confidence(data.get("segments") or [])
    global _LOCAL_CONFIDENCE
    _LOCAL_CONFIDENCE = confidence
    return text, detected, confidence


def _transcribe_local(audio_path: str, language: str | None = None) -> tuple[str, str]:
    """Transcribe with Groq and return (text, detected language)."""
    text, detected, confidence = _transcribe_local_detailed(audio_path, language)
    global _LOCAL_CONFIDENCE
    _LOCAL_CONFIDENCE = confidence
    return text, detected


def _transcribe_api(audio_path: str, language: str | None = None) -> str:
    """Transcribe using the OpenAI Whisper API."""
    from .llm import GEMINI_REQUEST_TIMEOUT, get_client

    client = get_client()
    lang = (language or settings.whisper_lang or "").strip()
    kwargs: Dict[str, Any] = {"language": lang} if lang else {}
    if settings.whisper_initial_prompt:
        kwargs["prompt"] = settings.whisper_initial_prompt
    with open(audio_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            timeout=GEMINI_REQUEST_TIMEOUT,
            temperature=0.0,
            **kwargs,
        )
    return getattr(response, "text", "") or ""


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
    """Transcribe audio and return the original plus a faithful translation.

    Metrics are always computed on ``original`` by callers; ``display_text``
    exists only for content scoring and presentation.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    start = time.time()
    logger.info("Starting Whisper transcription pipeline...")
    text = ""
    engine_worked = False
    confidence = 0.0
    detected_language = (language or settings.whisper_lang or "").strip()
    if not settings.whisper_api_enabled:
        try:
            global _LOCAL_CONFIDENCE
            _LOCAL_CONFIDENCE = 0.0
            text, local_language = run_with_timeout(
                _transcribe_local,
                audio_path,
                language,
                label="Whisper transcription",
            )
            confidence = _LOCAL_CONFIDENCE
            engine_worked = True
            detected_language = detected_language or local_language
            if not text.strip():
                logger.warning("Local Whisper returned an empty transcript.")
        except StepTimeoutError:
            raise
        except Exception as exc:
            logger.warning("Local Whisper failed (%s).", exc)

    if not text.strip() and settings.has_llm():
        try:
            text = run_with_timeout(
                _transcribe_api,
                audio_path,
                language,
                label="Whisper API transcription",
            )
            engine_worked = True
            confidence = 0.0
        except StepTimeoutError:
            raise
        except Exception as exc:
            logger.warning("Whisper API failed (%s).", exc)

    logger.info("Whisper transcription pipeline finished in %.2fs", time.time() - start)
    if not engine_worked:
        raise TranscriptionError(
            "Transcription unavailable: no Whisper model or API could transcribe the audio."
        )
    text = text.strip()
    if not text:
        raise NoSpeechError(
            "No speech detected: the working transcription engine returned an "
            "empty transcript. Check that the audio is not silent."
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
