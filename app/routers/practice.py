"""Practice Engine API: upload a practice video and get a diagnostic scorecard."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import secrets
import time
import uuid

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..models import AnalysisReport, PracticeVideo, Session as DBSession
import gc

from ..services import (
    analyze_audio,
    analyze_report_with_llm,
    analyze_text,
    analyze_video,
    build_scorecard,
    transcribe_audio,
    extract_audio_from_video,
)
from ..services.timing import StepTimeoutError, await_with_timeout
from ..services.transcription import (
    NoSpeechError,
    TranscriptionError,
    normalize_transcription,
    probe_media,
)
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/practice", tags=["practice"])

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm")
MIN_TRANSCRIPT_WORDS = 3
SUPPORTED_LANGUAGES = {"", "en", "ur"}

_FORMAT_HINTS = {
    ".mp4": ("mp4", "mov"),
    ".mov": ("mov", "mp4"),
    ".mkv": ("matroska",),
    ".webm": ("webm",),
    ".avi": ("avi",),
}


def _extension_matches_format(extension: str, format_name: str) -> bool:
    """Detect files whose extension lies about the actual container format."""
    hints = _FORMAT_HINTS.get(extension)
    if not hints or not format_name:
        return True
    return any(hint in format_name.lower() for hint in hints)


async def _save_video(file: UploadFile, extension: str) -> str:
    """Save an uploaded video to the uploads directory with size enforcement."""
    filename = f"{uuid.uuid4().hex}{extension}"
    target = os.path.join(settings.upload_dir, filename)
    size = 0
    with open(target, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > settings.max_upload_bytes:
                out.close()
                os.remove(target)
                raise HTTPException(
                    status_code=413,
                    detail=f"Video exceeds maximum size of {settings.max_upload_mb} MB.",
                )
            out.write(chunk)
    return target


def _cleanup(paths) -> None:
    """Best-effort removal of temporary files."""
    for path in paths:
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except OSError as exc:  # pragma: no cover
            logger.warning("Could not remove %s: %s", path, exc)


async def _run_practice_pipeline(
    *,
    video_path: str,
    audio_path: str,
    filename: str,
    extension: str,
    question_prompt: str,
    language: str,
    db: Session,
) -> dict:
    probe = await await_with_timeout(
        run_in_threadpool(probe_media, video_path), label="Media probe"
    )
    if not probe.get("valid"):
        raise HTTPException(
            status_code=422,
            detail=probe.get("error") or "Invalid or corrupt video file.",
        )
    if not probe.get("skipped"):
        if not probe.get("has_video"):
            raise HTTPException(status_code=422, detail="File has no video stream.")
        if not probe.get("has_audio"):
            raise HTTPException(status_code=422, detail="Video has no audio track.")
        if not _extension_matches_format(extension, str(probe.get("format_name") or "")):
            raise HTTPException(
                status_code=422,
                detail="File extension does not match its contents.",
            )

    await await_with_timeout(
        run_in_threadpool(extract_audio_from_video, video_path, audio_path),
        label="Audio extraction",
    )
    duration = await await_with_timeout(_probe_duration(audio_path), label="Audio duration probe")

    transcription = normalize_transcription(
        await await_with_timeout(
            run_in_threadpool(transcribe_audio, audio_path, language),
            timeout=settings.groq_transcription_timeout,
            label="Groq Whisper transcription",
        )
    )
    transcript = transcription.original
    display_text = transcription.display_text
    if len(transcript.split()) < MIN_TRANSCRIPT_WORDS:
        raise HTTPException(
            status_code=422,
            detail=(
                "No speech detected: the transcript had fewer than "
                f"{MIN_TRANSCRIPT_WORDS} words."
            ),
        )

    analysis_kwargs = {}
    if transcription.confidence:
        analysis_kwargs["asr_confidence"] = transcription.confidence
    text_metrics, speech_metrics, visual_metrics = await _run_analysis(
        display_text,
        transcript,
        audio_path,
        video_path,
        duration,
        question_prompt,
        **analysis_kwargs,
    )
    scorecard = build_scorecard(text_metrics, speech_metrics, visual_metrics)
    review = await await_with_timeout(
        analyze_report_with_llm(scorecard), label="LLM scorecard review"
    )
    gc.collect()

    access_token = secrets.token_urlsafe(24)
    report = AnalysisReport(
        video_id=0,
        transcript=transcript,
        report_json=json.dumps({**scorecard, **review, "transcript_display": display_text}),
        access_token=access_token,
    )

    saved_session = DBSession(title="Practice session")
    db.add(saved_session)
    db.flush()

    video = PracticeVideo(
        session_id=saved_session.id,
        filename=filename,
        stored_path=video_path,
        audio_path=audio_path,
        duration_seconds=duration,
        question_prompt=question_prompt,
        trash=False,
    )
    db.add(video)
    db.flush()
    report.video_id = video.id
    db.add(report)
    db.commit()
    db.refresh(report)
    db.refresh(video)

    result = json.loads(report.report_json)
    return {
        "report_id": report.id,
        "video_id": video.id,
        "duration_seconds": video.duration_seconds,
        "transcript": transcript,
        "transcript_display": display_text,
        "scorecard": result,
        "access_token": access_token,
    }


@router.post("/upload")
async def upload_practice_video(
    video_file: UploadFile = File(...),
    question_prompt: str = Form(default="", max_length=settings.max_input_chars),
    language: str = Form(default=""),
    db: Session = Depends(get_db),
) -> dict:
    """Analyze a practice video and return a full diagnostic scorecard."""
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=422, detail="language must be empty, 'en' or 'ur'.")
    extension = os.path.splitext(video_file.filename or "")[1].lower()
    if extension not in VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Video must be MP4, MOV, AVI, MKV or WEBM.",
        )

    video_path = await _save_video(video_file, extension)
    audio_path = os.path.join(
        settings.upload_dir, f"{os.path.splitext(os.path.basename(video_path))[0]}.wav"
    )

    started = time.time()
    total_timeout = settings.pipeline_total_timeout
    logger.info("Starting practice video analysis pipeline (total timeout %.1fs)...", total_timeout)
    try:
        return await await_with_timeout(
            _run_practice_pipeline(
                video_path=video_path,
                audio_path=audio_path,
                filename=video_file.filename or "practice.mp4",
                extension=extension,
                question_prompt=question_prompt,
                language=language,
                db=db,
            ),
            timeout=total_timeout,
            label="Practice pipeline",
        )
    except HTTPException:
        _cleanup([video_path, audio_path])
        raise
    except NoSpeechError as exc:
        logger.warning("No speech detected: %s", exc)
        _cleanup([video_path, audio_path])
        raise HTTPException(
            status_code=422,
            detail="No speech detected. Record again with clear audio and retry.",
        ) from exc
    except TranscriptionError as exc:
        logger.warning("Transcription unavailable: %s", exc)
        _cleanup([video_path, audio_path])
        raise HTTPException(
            status_code=503,
            detail="Transcription unavailable. Check GROQ_API_KEY and try again.",
        ) from exc
    except (StepTimeoutError, asyncio.TimeoutError) as exc:
        logger.warning("Pipeline step timed out: %s", exc)
        _cleanup([video_path, audio_path])
        raise HTTPException(
            status_code=504,
            detail=f"Processing timed out after {int(total_timeout)}s. Try a shorter video or Fast Mode.",
        ) from exc
    except Exception:
        logger.exception("Practice analysis failed.")
        _cleanup([video_path, audio_path])
        raise HTTPException(status_code=500, detail="Analysis failed. Please retry shortly.")
    finally:
        logger.info("Practice video analysis pipeline finished in %.2fs", time.time() - started)


async def _probe_duration(wav_path: str) -> float:
    """Return audio duration in seconds without blocking the event loop."""
    import librosa

    duration = await run_in_threadpool(
        librosa.get_duration, path=wav_path, sr=16000
    )
    return float(duration)


async def _run_analysis(
    scoring_text: str,
    transcript: str,
    audio_path: str,
    video_path: str,
    duration: float,
    question_prompt: str,
    asr_confidence: float = 0.0,
):
    """Run text, audio and video analysis concurrently, each strictly bounded."""
    text_task = await_with_timeout(
        asyncio.create_task(
            analyze_text(
                transcript, duration, question_prompt, scoring_text=scoring_text
            )
        ),
        label="Gemini text scoring",
    )
    word_count = len(transcript.split())
    audio_task = await_with_timeout(
        run_in_threadpool(
            analyze_audio,
            audio_path,
            word_count,
            duration_seconds=duration,
            asr_confidence=asr_confidence,
        ),
        label="Audio analysis",
    )
    video_task = await_with_timeout(
        run_in_threadpool(analyze_video, video_path),
        label="MediaPipe video analysis",
    )
    text_metrics, speech_metrics, visual_metrics = await asyncio.gather(
        text_task, audio_task, video_task
    )
    return text_metrics, speech_metrics, visual_metrics


@router.get("/{video_id}/report")
def get_practice_report(
    video_id: int,
    x_access_token: str | None = Header(default=None, alias="X-Access-Token"),
    db: Session = Depends(get_db),
) -> dict:
    """Return the saved analysis report for a practice video, if the token matches."""
    video = db.get(PracticeVideo, video_id)
    if video is None or video.report is None or not video.report.access_token:
        raise HTTPException(status_code=404, detail="Practice report not found.")
    report = video.report
    if not x_access_token or not hmac.compare_digest(
        report.access_token, x_access_token
    ):
        raise HTTPException(status_code=404, detail="Practice report not found.")
    data = json.loads(report.report_json)
    return {
        "id": report.id,
        "video_id": video.id,
        "duration_seconds": video.duration_seconds,
        "transcript": report.transcript,
        "transcript_display": data.get("transcript_display", report.transcript),
        "question_prompt": video.question_prompt,
        "created_at": str(report.created_at.isoformat()) if report.created_at else None,
        "scorecard": data,
    }