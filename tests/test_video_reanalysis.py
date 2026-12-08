"""Regression tests for re-scoring a staged video against a new question."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import gradio as gr
import pytest

sys.path.insert(0, ".")

from app.ui import gradio_app  # noqa: E402


class _FakeDB:
    def add(self, _obj):
        pass

    def flush(self):
        pass

    def commit(self):
        pass

    def close(self):
        pass


@pytest.fixture
def fake_pipeline(monkeypatch):
    calls = {
        "extract": 0,
        "transcribe": 0,
        "audio": 0,
        "video": 0,
        "questions": [],
        "reviews": 0,
    }

    def fake_extract(_video, _audio):
        calls["extract"] += 1

    def fake_transcribe(_path, _language=None):
        calls["transcribe"] += 1
        return SimpleNamespace(
            original="I led a project and improved the result",
            translation="",
            language="en",
            confidence=0.9,
        )

    def fake_audio(_path, _word_count=0, asr_confidence=0.0, duration_seconds=None):
        calls["audio"] += 1
        return {
            "clarity_score": 8.0,
            "speaking_rate_wpm": 140.0,
            "pause_ratio": 0.1,
            "pause_count": 2,
            "duration_seconds": duration_seconds or 30.0,
        }

    def fake_video(_path):
        calls["video"] += 1
        return {
            "face_detection_percent": 90.0,
            "eye_contact_percent": 80.0,
            "posture_stability_score": 8.0,
            "head_movement_score": 8.0,
            "frames_analyzed": 50,
            "face_frames": 50,
        }

    async def fake_analyze_text(transcript, duration, question_prompt=None, scoring_text=None):
        calls["questions"].append(question_prompt or "")
        return {
            "star_score": 8.0,
            "relevance_score": 8.0,
            "conciseness_score": 8.0,
            "filler_words_per_minute": 0.0,
            "word_count": len(transcript.split()),
            "words_per_minute": 100.0,
        }

    async def fake_review(scorecard):
        calls["reviews"] += 1
        return {"strengths": ["clear"], "weaknesses": ["slow"], "improvement_tips": ["pace"]}

    monkeypatch.setattr(gradio_app, "extract_audio_from_video", fake_extract)
    monkeypatch.setattr(gradio_app, "_probe_duration", lambda _path: 30.0)
    monkeypatch.setattr(gradio_app, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(gradio_app, "analyze_audio", fake_audio)
    monkeypatch.setattr(gradio_app, "analyze_video", fake_video)
    monkeypatch.setattr(gradio_app, "analyze_text", fake_analyze_text)
    monkeypatch.setattr(gradio_app, "analyze_report_with_llm", fake_review)
    monkeypatch.setattr(gradio_app, "SessionLocal", _FakeDB)
    return calls


def test_question_only_change_reuses_extraction_cache(fake_pipeline, tmp_path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video-bytes")

    first = gradio_app._analyze_practice_handler(
        str(video), "Question A", "Auto", False, None
    )
    assert len(first) == 8
    state = first[7]
    assert video.exists()
    assert fake_pipeline["extract"] == 1
    assert fake_pipeline["transcribe"] == 1
    assert fake_pipeline["audio"] == 1
    assert fake_pipeline["video"] == 1

    second = gradio_app._analyze_practice_handler(
        str(video), "Question B", "Auto", False, state
    )
    new_state = second[7]
    assert video.exists()
    assert fake_pipeline["extract"] == 1
    assert fake_pipeline["transcribe"] == 1
    assert fake_pipeline["audio"] == 1
    assert fake_pipeline["video"] == 1
    assert fake_pipeline["questions"] == ["Question A", "Question B"]
    assert fake_pipeline["reviews"] == 2
    assert new_state["identity"] == state["identity"]

    third = gradio_app._analyze_practice_handler(
        str(video), "", "Auto", False, new_state
    )
    assert fake_pipeline["extract"] == 1
    assert fake_pipeline["questions"][-1] == ""

    fourth = gradio_app._analyze_practice_handler(
        str(video), "Question C", "English", False, third[7]
    )
    # Changing the spoken language invalidates the cache and re-runs extraction.
    assert fake_pipeline["extract"] == 2
    assert fake_pipeline["transcribe"] == 2
    assert fake_pipeline["audio"] == 2
    assert fake_pipeline["video"] == 2

    cleared = gradio_app._on_video_clear(fourth[7])
    assert cleared is None
    assert not video.exists()

    with pytest.raises(gr.Error, match="Please upload or record a practice video."):
        gradio_app._analyze_practice_handler(None, "Question D", "Auto", False, cleared)


def test_new_video_deletes_previous_staged_file(tmp_path) -> None:
    first = tmp_path / "first.mp4"
    second = tmp_path / "second.mp4"
    first.write_bytes(b"one")
    second.write_bytes(b"two")

    state = gradio_app._on_video_change(str(first), None)
    assert isinstance(state, dict)
    assert first.exists()

    state = gradio_app._on_video_change(str(second), state)
    assert not first.exists()
    assert second.exists()
    assert state["video_path"] == os.path.abspath(str(second))


def test_changed_video_content_invalidates_cache(fake_pipeline, tmp_path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video-bytes")
    first = gradio_app._analyze_practice_handler(str(video), "Q1", "Auto", False, None)
    state = first[7]

    video.write_bytes(b"replacement-with-a-different-size")
    second = gradio_app._analyze_practice_handler(str(video), "Q2", "Auto", False, state)
    assert fake_pipeline["extract"] == 2
    assert second[7]["identity"] != state["identity"]
