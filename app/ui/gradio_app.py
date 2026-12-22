"""Gradio Blocks UI: Prep tab + Practice tab, mounted inside FastAPI."""

from __future__ import annotations

import asyncio
import gc
import html
import json
import logging
import os
import time
import uuid
from functools import lru_cache, wraps
from typing import Any, Dict, List

import gradio as gr

from ..config import settings
from ..database import SessionLocal
from ..limits import analysis_slots
from ..models import AnalysisReport, PracticeVideo, Session as DBSession
from ..models import PrepGuide
from ..schemas import (
    SPEECH_LEGACY_ALIASES,
    SPEECH_METRIC_SPEC,
    TEXT_METRIC_SPEC,
    VISUAL_METRIC_SPEC,
)
from ..services import (
    analyze_audio,
    analyze_report_with_llm,
    analyze_text,
    analyze_video,
    build_scorecard,
    extract_audio_from_video,
    transcribe_audio,
)
from ..services.cv_parser import CVParseError, extract_text_from_file
from ..services.pdf_export import build_prep_guide_pdf
from ..services.transcription import NoSpeechError, normalize_transcription
from ..services.prep_engine import (
    PrepEngine,
    PrepGuideError,
    load_fallback_guide,
    validate_guide,
)

logger = logging.getLogger(__name__)

APP_TITLE = "Interviewly — AI Interview Buddy & Performance Analyzer"
MIN_TRANSCRIPT_WORDS = 3
NO_SPEECH_MESSAGE = (
    "No speech detected: the transcript had fewer than "
    f"{MIN_TRANSCRIPT_WORDS} words. Record again with clear audio and retry."
)
FOOTER = (
    "**Privacy:** Uploaded CVs and practice videos are kept for your active session "
    "so you can iterate on the job description and company overview, or re-score the "
    "same recording against a different question, without re-uploading. They are "
    "deleted when you clear or replace an upload, or when retention cleanup expires "
    "them. The text extracted from your uploaded CV, the transcript and the text you "
    "paste are sent to the configured LLM provider for scoring and guide generation. "
    "Scorecards, transcripts and guides are retained in SQLite and PDFs until the "
    "configured retention window expires."
)


def _delete_temp_file(path: str | None) -> None:
    """Best-effort removal of a staged upload."""
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError as exc:  # pragma: no cover - cleanup must never raise
        logger.warning("Could not remove temp file %s: %s", path, exc)


def _video_identity(path: str | None) -> str | None:
    """Return a stable identity for a staged video (path + size + mtime)."""
    if not path:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return f"{os.path.abspath(path)}|{stat.st_size}|{stat.st_mtime_ns}"


def _cache_matches(state: Any, video: str | None, language: str) -> bool:
    """Whether the cached extraction artifacts can be reused for this request."""
    if not isinstance(state, dict):
        return False
    identity = _video_identity(video)
    if identity is None or state.get("identity") != identity:
        return False
    if state.get("language") != language:
        return False
    return all(
        key in state
        for key in ("transcript", "speech_metrics", "visual_metrics", "duration")
    )


def _discard_staged_video(state: Any) -> None:
    """Delete the staged video referenced by a State payload, if any."""
    if isinstance(state, dict):
        _delete_temp_file(state.get("video_path"))


def _normalize_video_value(value: Any) -> str | None:
    """Extract a local file path from a Gradio Video value (str/dict/None)."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        # Gradio 5 may return {"video": "...", "subtitles": None} or similar.
        for key in ("video", "path", "name"):
            v = value.get(key)
            if isinstance(v, str) and v:
                return v
        return None
    # Fallback: some Gradio versions return FileData-like objects.
    path = getattr(value, "path", None)
    if isinstance(path, str) and path:
        return path
    name = getattr(value, "name", None)
    if isinstance(name, str) and name:
        return name
    return None


def _on_video_change(new_video: Any, state: Any) -> Dict[str, Any] | None:
    """Invalidate the cache and remove the previous staged video on replacement.

    Lightweight state-only handler: MUST NOT run analysis. Always returns a
    JSON-serializable value so Gradio never sees an empty/non-JSON response.
    """
    started = time.time()
    try:
        video_path = _normalize_video_value(new_video)
        logger.info("Video upload change handler started (has_video=%s)", bool(video_path))
        previous = state.get("video_path") if isinstance(state, dict) else None
        new_abs = os.path.abspath(video_path) if video_path else None
        if previous and os.path.abspath(previous) != new_abs:
            _delete_temp_file(previous)
        if video_path and os.path.exists(video_path):
            result = {
                "video_path": os.path.abspath(video_path),
                "identity": _video_identity(video_path),
                "language": None,
            }
            logger.info("Video upload change handler finished in %.2fs (staged)", time.time() - started)
            return result
        logger.info("Video upload change handler finished in %.2fs (cleared)", time.time() - started)
        return None
    except Exception:
        logger.exception("Video upload change handler failed")
        # Return a safe JSON-serializable default; never crash the Gradio event.
        return None


def _on_video_clear(state: Any) -> None:
    """Drop the cache and delete the staged video when the user clears it."""
    started = time.time()
    logger.info("Video clear handler started")
    try:
        _discard_staged_video(state)
    except Exception:
        logger.exception("Video clear handler failed")
    finally:
        logger.info("Video clear handler finished in %.2fs", time.time() - started)
    return None


def _cv_identity(path: str | None) -> str | None:
    """Return a stable identity for a staged CV (path + size + mtime)."""
    if not path:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return f"{os.path.abspath(path)}|{stat.st_size}|{stat.st_mtime_ns}"


def _cv_cache_matches(state: Any, cv_file: str | None) -> bool:
    """Whether the cached CV text can be reused for this request."""
    if not isinstance(state, dict) or not state.get("cv_text"):
        return False
    identity = _cv_identity(cv_file)
    if identity is not None:
        return state.get("identity") == identity
    # The staged file may have been expired by retention cleanup while the
    # session cache still holds the extracted text for the same upload path.
    return bool(cv_file) and os.path.abspath(cv_file) == state.get("cv_path")


def _discard_staged_cv(state: Any) -> None:
    """Delete the staged CV referenced by a State payload, if any."""
    if isinstance(state, dict):
        _delete_temp_file(state.get("cv_path"))


def _on_cv_change(new_cv: str | None, state: Any) -> Dict[str, Any] | None:
    """Invalidate the cache and remove the previous staged CV on replacement.

    Lightweight state-only handler: MUST NOT run analysis. Always returns a
    JSON-serializable value so Gradio never sees an empty/non-JSON response.
    """
    started = time.time()
    logger.info("CV upload change handler started (new_cv=%s)", bool(new_cv))
    try:
        previous = state.get("cv_path") if isinstance(state, dict) else None
        new_abs = os.path.abspath(new_cv) if new_cv else None
        if previous and os.path.abspath(previous) != new_abs:
            _delete_temp_file(previous)
            state = None
        if new_cv and os.path.exists(new_cv):
            identity = _cv_identity(new_cv)
            if (
                isinstance(state, dict)
                and state.get("identity") == identity
                and state.get("cv_text")
            ):
                logger.info("CV upload change handler finished in %.2fs (cache hit)", time.time() - started)
                return state
            result = {"cv_path": new_abs, "identity": identity}
            logger.info("CV upload change handler finished in %.2fs (staged)", time.time() - started)
            return result
        logger.info("CV upload change handler finished in %.2fs (cleared)", time.time() - started)
        return None
    except Exception:
        logger.exception("CV upload change handler failed")
        return None


def _on_cv_clear(state: Any) -> None:
    """Drop the cache and delete the staged CV when the user clears it."""
    started = time.time()
    logger.info("CV clear handler started")
    try:
        _discard_staged_cv(state)
    except Exception:
        logger.exception("CV clear handler failed")
    finally:
        logger.info("CV clear handler finished in %.2fs", time.time() - started)
    return None


def _run(coro) -> Any:
    """Run an async coroutine to completion from a sync Gradio handler."""
    return asyncio.run(coro)


def _bounded_handler(fn):
    """Apply the same non-blocking analysis cap used by the REST endpoints."""
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if not analysis_slots.try_acquire():
            raise gr.Error("Server busy. Please retry shortly.")
        try:
            return fn(*args, **kwargs)
        finally:
            analysis_slots.release()

    return wrapped


# --------------------------------------------------------------------------- #
#  PREP TAB
# --------------------------------------------------------------------------- #
def _item_to_qa(item: Any) -> tuple:
    """Normalize a question item (dict or bare string) into (question, answer)."""
    if isinstance(item, dict):
        return item.get("question", ""), item.get("answer", "")
    if isinstance(item, str):
        return item, ""
    return "", ""


def _guide_to_markdown(guide: Dict[str, Any]) -> str:
    """Render a prep guide dict as Markdown."""
    if not isinstance(guide, dict):
        return (
            "# Interview Preparation Guide\n\n"
            "**Error:** the model did not return a guide. Please try again.\n"
        )

    tech_count = len(guide.get("technical_questions", []))
    beh_count = len(guide.get("behavioral_questions", []))
    tips_count = len(guide.get("positioning_tips", []))
    gaps_count = len(guide.get("skill_gaps", []))
    if tech_count + beh_count + tips_count + gaps_count == 0:
        return (
            "# Interview Preparation Guide\n\n"
            "**Error:** the model returned an empty guide (no questions, answers, tips "
            "or skill gaps). Please try generating again.\n"
        )

    lines = ["# Interview Preparation Guide", ""]
    if guide.get("_fallback"):
        lines.extend(
            [
                "> **DEMO DATA - not based on your CV or the job description.**",
                "",
            ]
        )
        note = guide.get("_fallback_note")
        if note:
            lines.extend([f"> {note}", ""])

    lines.append("## Technical Questions")
    for i, item in enumerate(guide.get("technical_questions", []), start=1):
        question, answer = _item_to_qa(item)
        lines.append(f"### {i}. {question or '_No question text._'}")
        lines.append(f"**STAR model answer:**\n\n{answer or '_No answer text._'}")
        lines.append("")

    lines.append("## Behavioral Questions")
    for i, item in enumerate(guide.get("behavioral_questions", []), start=1):
        question, answer = _item_to_qa(item)
        lines.append(f"### {i}. {question or '_No question text._'}")
        lines.append(f"**STAR model answer:**\n\n{answer or '_No answer text._'}")
        lines.append("")

    lines.append("## Company-Specific Positioning Tips")
    tips = [
        t for t in guide.get("positioning_tips", [])
        if isinstance(t, str) and t.strip()
    ]
    if tips:
        for i, tip in enumerate(tips, start=1):
            lines.append(f"{i}. {tip}")
    else:
        lines.append("_No positioning tips returned._")
    lines.append("")

    lines.append("## Skill-Gap Analysis")
    gaps = [
        g for g in guide.get("skill_gaps", [])
        if isinstance(g, str) and g.strip()
    ]
    if gaps:
        for gap in gaps:
            lines.append(f"- {gap}")
    else:
        lines.append("_No skill gaps returned._")

    return "\n".join(lines)


@_bounded_handler
def _generate_prep_handler(
    cv_file: str | None,
    job_description: str,
    company_overview: str,
    fast_mode: bool = False,
    state: Any = None,
):
    """Generate a prep guide and return markdown, a PDF path and the CV cache."""
    import traceback
    from ..services.timing import StepTimeoutError, run_with_timeout

    cv_state = state if isinstance(state, dict) else None
    started = time.time()
    total_timeout = settings.pipeline_total_timeout
    logger.info("Prep UI: starting generation (total timeout %.1fs)", total_timeout)
    try:
        if fast_mode:
            logger.info("Prep Engine: Fast Mode ON - serving cached fallback guide.")
            guide = load_fallback_guide()
            pdf_path = None
            try:
                pdf_path = build_prep_guide_pdf(guide, settings.pdf_dir, demo=True)
            except Exception as exc:  # pragma: no cover - never fail the guide over PDF
                logger.warning("PDF export failed in Fast Mode: %s", exc)
            if cv_file and os.path.exists(cv_file) and cv_state is None:
                cv_state = {
                    "cv_path": os.path.abspath(cv_file),
                    "identity": _cv_identity(cv_file),
                }
            return _guide_to_markdown(guide), pdf_path, cv_state

        def _pipeline():
            nonlocal cv_state
            if cv_file is None:
                raise gr.Error("Please upload a CV file (PDF, DOCX or TXT).")
            if isinstance(cv_state, dict):
                previous = cv_state.get("cv_path")
                if previous and os.path.abspath(previous) != os.path.abspath(cv_file):
                    _delete_temp_file(previous)
            cached = _cv_cache_matches(state, cv_file)
            if not cached and not os.path.exists(cv_file):
                raise gr.Error("Please upload a CV file (PDF, DOCX or TXT).")
            if not job_description.strip():
                raise gr.Error("Please paste the target job description.")

            if cached:
                logger.info("Prep Engine: reusing cached CV text for this upload.")
                cv_text = state["cv_text"]
                cv_state = state
            else:
                try:
                    cv_text = extract_text_from_file(cv_file)
                except CVParseError as exc:
                    raise gr.Error(f"Could not parse CV: {exc}") from exc
                except Exception as exc:
                    logger.error("Unexpected CV parse failure: %s", traceback.format_exc())
                    raise gr.Error(
                        "Could not parse CV. Please check the file is a valid PDF, DOCX "
                        "or TXT document and try again."
                    ) from exc
                cv_state = {
                    "cv_path": os.path.abspath(cv_file),
                    "identity": _cv_identity(cv_file),
                    "cv_text": cv_text,
                }

            if len(cv_text) > settings.max_input_chars:
                raise gr.Error(f"Extracted CV text exceeds {settings.max_input_chars} characters.")
            if len(job_description) > settings.max_input_chars:
                raise gr.Error(f"Job description exceeds {settings.max_input_chars} characters.")
            if len(company_overview) > settings.max_input_chars:
                raise gr.Error(f"Company overview exceeds {settings.max_input_chars} characters.")

            engine_session_id = uuid.uuid4().hex
            engine = PrepEngine(engine_session_id)
            try:
                engine.index_documents(cv_text, job_description, company_overview)
                guide = _run(engine.generate())
            finally:
                engine.cleanup()

            if not isinstance(guide, dict):
                raise PrepGuideError("Prep guide was not a dict.")
            try:
                validate_guide(guide)
            except ValueError as exc:
                raise PrepGuideError(f"Generated guide failed validation: {exc}") from exc

            logger.info(
                "Prep guide generated and validated: %d technical, %d behavioral, %d tips, %d skill gaps.",
                len(guide.get("technical_questions", [])),
                len(guide.get("behavioral_questions", [])),
                len(guide.get("positioning_tips", [])),
                len(guide.get("skill_gaps", [])),
            )

            db = SessionLocal()
            try:
                session = DBSession(title="Prep session")
                db.add(session)
                db.flush()
                db.add(
                    PrepGuide(
                        session_id=session.id,
                        cv_filename=os.path.basename(cv_file),
                        job_description=job_description,
                        company_overview=company_overview,
                        guide_json=json.dumps(guide),
                    )
                )
                db.commit()
            finally:
                db.close()

            pdf_path = None
            try:
                pdf_path = build_prep_guide_pdf(guide, settings.pdf_dir, demo=bool(guide.get("_fallback")))
                logger.info("Prep guide PDF saved to: %s", pdf_path)
            except Exception as exc:  # pragma: no cover
                logger.warning("PDF export failed; continuing without download: %s", exc)
            return _guide_to_markdown(guide), pdf_path, cv_state

        return run_with_timeout(_pipeline, timeout=total_timeout, label="Prep UI pipeline")
    except gr.Error:
        raise
    except StepTimeoutError as exc:
        logger.warning("Prep UI pipeline timed out: %s", exc)
        # Raise gr.Error so Gradio surfaces the timeout and stops the spinner.
        raise gr.Error(
            f"Processing timed out after {int(total_timeout)}s. "
            "Try Fast Mode, or retry shortly."
        ) from None
    except PrepGuideError as exc:
        logger.warning("Prep generation unavailable: %s", exc)
        user_message = getattr(exc, "user_message", None)
        if user_message:
            # Safe, user-facing message only (no internal details).
            return f"Error: {user_message}", None, cv_state
        raise gr.Error(
            "Prep guide generation is unavailable. Retry later, or enable Fast Mode "
            "for a clearly labelled demo."
        ) from None
    except Exception:  # pragma: no cover
        logger.exception("Prep generation failed")
        # Do not expose raw exception text to the UI.
        raise gr.Error("Prep guide generation failed. Please retry shortly.") from None
    finally:
        logger.info("Prep UI: finished in %.2fs", time.time() - started)

# --------------------------------------------------------------------------- #
#  PRACTICE TAB
# --------------------------------------------------------------------------- #
_FILLER_METRIC_KEYS = {
    "filler_word_count",
    "filler_word_counts",
    "filler_words_per_minute",
}
# Legacy columns that must never be rendered as their own rows (their values
# are shown under the canonical Effective/Articulation WPM labels). The
# canonical ``effective_wpm`` is emitted solely by the Speech spec, so it must
# never leak through the Text forward-compatibility pass as a duplicate.
_GLOBAL_SKIP_KEYS = {"words_per_minute", "speaking_rate_wpm", "effective_wpm"}
# Canonical -> legacy fallback so old reports still populate the canonical row.
_CANONICAL_FALLBACKS = {
    canonical: alias for alias, canonical in SPEECH_LEGACY_ALIASES.items()
}


def _cast_metric(kind: str, value: Any) -> Any:
    """Cast a metric to its declared type; never raises on bad data."""
    if kind == "int":
        try:
            return int(round(float(value)))
        except (TypeError, ValueError):
            return value
    if kind == "float":
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    if kind == "bool":
        return bool(value)
    if kind == "str":
        return str(value)
    return value


def _append_metric_group(
    rows: List[List[Any]],
    category: str,
    metrics: Dict[str, Any],
    spec: List[tuple],
) -> None:
    """Render one metric category from an ordered, typed spec.

    The category is fixed by the caller, so a metric can never drift under the
    wrong heading, and each key is emitted at most once.
    """
    rendered: set[str] = set()
    for key, label, kind in spec:
        value = metrics.get(key)
        source_key = key
        if value is None and category == "Speech":
            fallback = _CANONICAL_FALLBACKS.get(key)
            if fallback is not None and metrics.get(fallback) is not None:
                value = metrics.get(fallback)
                source_key = fallback
        if value is None:
            continue
        rendered.add(key)
        rendered.add(source_key)
        if kind == "dict" and isinstance(value, dict):
            for subkey, subvalue in value.items():
                if subvalue is None:
                    continue
                sublabel = f"{label}: {subkey.replace('_', ' ').title()}"
                rows.append([category, sublabel, _cast_metric("int", subvalue)])
            continue
        rows.append([category, label, _cast_metric(kind, value)])

    # Forward-compatibility: render any extra metrics not covered by the spec,
    # still under their true category and still only once.
    for key, value in metrics.items():
        if key in rendered or key in _GLOBAL_SKIP_KEYS or value is None:
            continue
        if category != "Text" and key in _FILLER_METRIC_KEYS:
            continue
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                if subvalue is None:
                    continue
                sublabel = f"{key.replace('_', ' ').title()}: {subkey.replace('_', ' ').title()}"
                rows.append([category, sublabel, _cast_metric("int", subvalue)])
        else:
            rows.append(
                [category, key.replace("_", " ").title(), value]
            )


def _metrics_table(scorecard: Dict[str, Any]) -> List[List[Any]]:
    """Flatten metrics into a schema-typed rows table for display."""
    rows: List[List[Any]] = []
    _append_metric_group(
        rows, "Text", scorecard.get("text_metrics") or {}, TEXT_METRIC_SPEC
    )
    _append_metric_group(
        rows, "Speech", scorecard.get("speech_metrics") or {}, SPEECH_METRIC_SPEC
    )
    _append_metric_group(
        rows, "Visual", scorecard.get("visual_metrics") or {}, VISUAL_METRIC_SPEC
    )

    scoring_mode = scorecard.get("scoring_mode") or (
        scorecard.get("text_metrics") or {}
    ).get("scoring_mode")
    if scoring_mode:
        rows.append(["Score", "Scoring Mode", scoring_mode])

    weights = scorecard.get("weights") or {}
    if weights:
        parts = [
            f"{name.title()} {round(float(weight) * 100)}%"
            for name, weight in weights.items()
            if float(weight) > 0
        ]
        if parts:
            rows.append(["Score", "Modality Weights", " / ".join(parts)])

    for label, key in (
        ("Content", "content_score"),
        ("Speech", "speech_score"),
        ("Visual", "visual_score"),
        ("Overall", "overall_score"),
    ):
        value = scorecard.get(key)
        rows.append(
            ["Score", label, value if value is not None else "Not available"]
        )
    return rows


@lru_cache(maxsize=1)
def _load_practice_fallback() -> Dict[str, Any]:
    """Load the cached demo scorecard used in Practice Fast Mode."""
    logger.info("Loading practice demo scorecard from %s", settings.practice_fallback_path)
    with open(settings.practice_fallback_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _render_practice(
    scorecard: Dict[str, Any],
    review: Dict[str, Any],
    transcript: str,
    demo: bool = False,
) -> tuple:
    """Render a scorecard into the Practice tab's output widgets."""
    content_score = scorecard.get("content_score", 0)
    speech_score = scorecard.get("speech_score", 0)
    visual_score = scorecard.get("visual_score", 0)
    overall_score = scorecard.get("overall_score", 0)

    banner = (
        "> **DEMO DATA - not based on your video or transcript.**\n\n"
        if demo else ""
    )
    review_md = banner + "## Strengths\n" + "\n".join(
        f"- {s}" for s in review.get("strengths", [])
    )
    review_md += "\n\n## Weaknesses\n" + "\n".join(
        f"- {w}" for w in review.get("weaknesses", [])
    )
    review_md += "\n\n## Improvement Tips\n" + "\n".join(
        f"- {t}" for t in review.get("improvement_tips", [])
    )

    if visual_score is None:
        weights = scorecard.get("weights") or {"content": 0.55, "speech": 0.45}
        content_pct = round(float(weights.get("content", 0.55)) * 100)
        speech_pct = round(float(weights.get("speech", 0.45)) * 100)
        review_md += (
            "\n\n> **Visual analysis unavailable** (no usable face frames): the "
            f"Overall Score was re-normalised to {content_pct}% Content / "
            f"{speech_pct}% Speech instead of penalising a missing Visual score."
        )

    direction = (
        "rtl" if any("\u0600" <= ch <= "\u06ff" for ch in transcript) else "ltr"
    )
    alignment = "right" if direction == "rtl" else "left"
    transcript_md = (
        f"## Transcript\n\n<div dir='{direction}' style='text-align:{alignment}'>"
        f"{html.escape(transcript)}</div>"
        if transcript.strip() else
        "## Transcript\n\n_No transcript detected — is audio present in the video?_"
    )
    if visual_score is None:
        transcript_md += (
            "\n\n_Visual analysis unavailable: face detection had too little data._"
        )

    return (
        content_score,
        speech_score,
        visual_score,
        overall_score,
        _metrics_table(scorecard),
        review_md,
        transcript_md,
    )


@_bounded_handler
def _analyze_practice_handler(
    video: str | None,
    question_prompt: str,
    language: str = "Auto",
    fast_mode: bool = False,
    state: Any = None,
) -> tuple:
    """Analyze a practice video end to end and return display outputs."""
    import traceback
    from ..services.timing import StepTimeoutError, run_with_timeout

    audio_path = ""
    started = time.time()
    total_timeout = settings.pipeline_total_timeout
    logger.info("Practice UI: starting analysis (total timeout %.1fs)", total_timeout)
    try:
        if fast_mode:
            logger.info("Practice Engine: Fast Mode ON - serving cached scorecard.")
            data = _load_practice_fallback()
            return (
                *_render_practice(
                    data["scorecard"], data["review"], data["transcript"], demo=True
                ),
                state,
            )

        def _pipeline():
            nonlocal audio_path
            video_path = _normalize_video_value(video)
            if video_path is None or not os.path.exists(video_path):
                raise gr.Error("Please upload or record a practice video.")
            video_local = os.path.abspath(video_path)

            os.makedirs(settings.upload_dir, exist_ok=True)

            reuse = _cache_matches(state, video_local, language)
            if reuse:
                logger.info("Practice Engine: reusing cached extraction artifacts for %s", video_local)
                transcript = state["transcript"]
                transcription_display = state.get("transcript_display") or transcript
                speech_metrics = state["speech_metrics"]
                visual_metrics = state["visual_metrics"]
                duration = state["duration"]
                asr_confidence = state.get("asr_confidence", 0.0)
            else:
                base = os.path.splitext(video_local)[0]
                audio_path = base + ".wav"
                logger.info("Practice Engine: extracting audio for %s", video_local)
                extract_audio_from_video(video_local, audio_path)
                duration = _probe_duration(audio_path)
                language_code = {"English": "en", "Urdu": "ur"}.get(language, "")
                logger.info("Practice Engine: starting Groq transcription (lang=%s)", language_code or "auto")
                transcription = normalize_transcription(
                    transcribe_audio(audio_path, language_code)
                )
                transcript = transcription.original
                if len(transcript.split()) < MIN_TRANSCRIPT_WORDS:
                    raise gr.Error(NO_SPEECH_MESSAGE)

                transcription_display = transcription.display_text
                word_count = len(transcript.split())
                speech_metrics = analyze_audio(
                    audio_path,
                    word_count,
                    duration_seconds=duration,
                    asr_confidence=transcription.confidence,
                )
                visual_metrics = analyze_video(video_local)
                asr_confidence = transcription.confidence

            text_metrics = _run(
                analyze_text(
                    transcript, duration, question_prompt,
                    scoring_text=transcription_display,
                )
            )
            scorecard = build_scorecard(text_metrics, speech_metrics, visual_metrics)
            review = _run(analyze_report_with_llm(scorecard))
            gc.collect()

            _persist_practice_report(
                video_local,
                audio_path,
                duration,
                question_prompt,
                transcript,
                transcription_display,
                scorecard,
                review,
            )

            new_state = {
                "identity": _video_identity(video_local),
                "video_path": os.path.abspath(video_local),
                "language": language,
                "duration": duration,
                "transcript": transcript,
                "transcript_display": transcription_display,
                "speech_metrics": speech_metrics,
                "visual_metrics": visual_metrics,
                "asr_confidence": asr_confidence,
            }
            return (
                *_render_practice(scorecard, review, transcription_display),
                new_state,
            )

        return run_with_timeout(
            _pipeline,
            timeout=total_timeout,
            label="Practice UI pipeline",
        )
    except gr.Error:
        raise
    except NoSpeechError:
        raise gr.Error(NO_SPEECH_MESSAGE) from None
    except StepTimeoutError as exc:
        logger.warning("Practice UI pipeline timed out: %s", exc)
        raise gr.Error(
            f"Processing timed out after {int(total_timeout)}s. Try a shorter video or Fast Mode."
        ) from None
    except Exception as e:  # pragma: no cover
        logger.exception("Practice analysis failed")
        msg = str(e) or "Analysis failed. Please retry shortly."
        # Surface a clear, user-visible error instead of a stuck spinner.
        raise gr.Error(f"Analysis failed: {msg}") from None
    finally:
        logger.info("Practice UI: finished in %.2fs", time.time() - started)
        _delete_temp_file(audio_path)


def _persist_practice_report(
    video: str,
    audio_path: str,
    duration: float,
    question_prompt: str,
    transcript: str,
    transcription_display: str,
    scorecard: Dict[str, Any],
    review: Dict[str, Any],
) -> None:
    """Store the current analysis in SQLite."""
    db = SessionLocal()
    try:
        session = DBSession(title="Practice session")
        db.add(session)
        db.flush()
        video_row = PracticeVideo(
            session_id=session.id,
            filename=os.path.basename(video),
            stored_path=video,
            audio_path=audio_path,
            duration_seconds=duration,
            question_prompt=question_prompt,
            trash=True,
        )
        db.add(video_row)
        db.flush()
        db.add(
            AnalysisReport(
                video_id=video_row.id,
                transcript=transcript,
                report_json=json.dumps(
                    {
                        **scorecard,
                        **review,
                        "transcript_display": transcription_display,
                    }
                ),
            )
        )
        db.commit()
    finally:
        db.close()


def _probe_duration(wav_path: str) -> float:
    """Return audio duration in seconds via librosa."""
    import librosa

    return float(librosa.get_duration(path=wav_path, sr=16000))


# --------------------------------------------------------------------------- #
#  APP
# --------------------------------------------------------------------------- #
def build_gradio_app() -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    with gr.Blocks(
        title=APP_TITLE,
        theme=gr.themes.Soft(),
        delete_cache=(300, 300),
    ) as demo:
        gr.Markdown(f"# {APP_TITLE}")
        gr.Markdown(
            "Prepare for interviews with tailored questions and STAR answers, then "
            "practice by recording a video and get a performance scorecard."
        )

        with gr.Tab("Prep Engine"):
            cv_state = gr.State(value=None)
            with gr.Row():
                with gr.Column(scale=1):
                    cv_file = gr.File(
                        label="Upload CV (PDF / DOCX / TXT)",
                        file_types=[".pdf", ".docx", ".txt"],
                    )
                    job_desc = gr.Textbox(
                        label="Target Job Description",
                        lines=6,
                        placeholder="Paste the job description here...",
                    )
                    company_overview = gr.Textbox(
                        label="Company Overview",
                        lines=4,
                        placeholder="Paste the company overview / about page (optional)...",
                    )
                    generate_btn = gr.Button(
                        "Generate Guide", variant="primary"
                    )
                    fast_mode_prep = gr.Checkbox(
                        label="Fast Mode (instant demo)",
                        value=False,
                        info="Skip the LLM and serve the cached demo guide in ~0.5s.",
                    )
                with gr.Column(scale=2):
                    guide_output = gr.Markdown(
                        label="Preparation Guide", value=""
                    )
                    download_pdf = gr.File(
                        label="Download as PDF", interactive=False
                    )

            generate_btn.click(
                _generate_prep_handler,
                inputs=[cv_file, job_desc, company_overview, fast_mode_prep, cv_state],
                outputs=[guide_output, download_pdf, cv_state],
            )

            # Keep the staged CV alive after generation so the user can iterate on
            # the job description and company overview without re-uploading. The
            # cache is invalidated and the previous file removed only on replace,
            # while an explicit clear drops both the cache and the staged file.
            cv_file.change(
                _on_cv_change,
                inputs=[cv_file, cv_state],
                outputs=[cv_state],
                queue=False,
            )
            cv_file.clear(
                _on_cv_clear,
                inputs=[cv_state],
                outputs=[cv_state],
                queue=False,
            )

        with gr.Tab("Practice Engine"):
            analysis_state = gr.State(value=None)
            with gr.Row():
                with gr.Column(scale=1):
                    video_input = gr.Video(
                        label="Record or upload a practice video",
                        sources=["upload", "webcam"],
                    )
                    question_input = gr.Textbox(
                        label="Question you were answering (optional)",
                        lines=3,
                        placeholder="e.g. Tell me about a time you led a project...",
                    )
                    language_input = gr.Dropdown(
                        label="Spoken language",
                        choices=["Auto", "English", "Urdu"],
                        value="Auto",
                        info="Urdu answers are translated to English before scoring.",
                    )
                    analyze_btn = gr.Button("Analyze Performance", variant="primary")
                    fast_mode_practice = gr.Checkbox(
                        label="Fast Mode (instant demo)",
                        value=False,
                        info="Skip Whisper/MediaPipe and show the cached demo scorecard instantly.",
                    )
                with gr.Column(scale=2):
                    gr.Markdown("### Scorecard")
                    content_gauge = gr.Slider(
                        label="Content Score (40% weight)",
                        minimum=0, maximum=10, value=0, interactive=False,
                    )
                    speech_gauge = gr.Slider(
                        label="Speech Score (30% weight)",
                        minimum=0, maximum=10, value=0, interactive=False,
                    )
                    visual_gauge = gr.Slider(
                        label="Visual Score (30% weight)",
                        minimum=0, maximum=10, value=0, interactive=False,
                    )
                    overall_gauge = gr.Slider(
                        label="Overall Score",
                        minimum=0, maximum=10, value=0, interactive=False,
                    )
                    metrics_table = gr.Dataframe(
                        headers=["Category", "Metric", "Value"],
                        label="Metrics Breakdown",
                        interactive=False,
                    )
                    review_output = gr.Markdown(label="Review")
                    transcript_output = gr.Markdown(label="Transcript")

            analyze_btn.click(
                _analyze_practice_handler,
                inputs=[
                    video_input,
                    question_input,
                    language_input,
                    fast_mode_practice,
                    analysis_state,
                ],
                outputs=[
                    content_gauge,
                    speech_gauge,
                    visual_gauge,
                    overall_gauge,
                    metrics_table,
                    review_output,
                    transcript_output,
                    analysis_state,
                ],
                concurrency_limit=1,
            )

            # Keep the staged video alive after analysis so the same recording
            # can be re-scored against a new question. Invalidate the extraction
            # cache and drop the previous file only when the video changes.
            video_input.change(
                _on_video_change,
                inputs=[video_input, analysis_state],
                outputs=[analysis_state],
                queue=False,
            )
            video_input.clear(
                _on_video_clear,
                inputs=[analysis_state],
                outputs=[analysis_state],
                queue=False,
            )

        gr.Markdown(FOOTER)

    return demo
