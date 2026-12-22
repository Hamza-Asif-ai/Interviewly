"""Regression tests for Gradio event binding / timeout propagation fixes."""

from __future__ import annotations

import json
import sys
import time

import gradio as gr
import pytest

sys.path.insert(0, ".")

from app.ui import gradio_app  # noqa: E402


def test_video_change_returns_json_serializable_state_and_does_not_analyze(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video")

    def boom(*args, **kwargs):
        raise AssertionError("analysis must not run on video change")

    monkeypatch.setattr(gradio_app, "_analyze_practice_handler", boom)
    monkeypatch.setattr(gradio_app, "_run_practice_analysis", boom, raising=False)

    state = gradio_app._on_video_change(str(video), None)

    assert isinstance(state, dict)
    assert state["video_path"] == str(video.resolve())
    assert state["identity"]
    assert state["language"] is None
    json.dumps(state)  # must be JSON-serializable for Gradio frontend


def test_video_change_handles_none_and_bad_input_safely():
    assert gradio_app._on_video_change(None, None) is None
    assert gradio_app._on_video_change({"unexpected": "shape"}, None) is None


def test_practice_pipeline_timeout_surfaces_gr_error(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video")
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"fake-audio")

    # Make the pipeline fast-timeout for the test.
    monkeypatch.setattr(gradio_app.settings, "pipeline_total_timeout", 0.2)
    monkeypatch.setattr(gradio_app.settings, "pipeline_step_timeout", 0.2)

    monkeypatch.setattr(gradio_app, "extract_audio_from_video", lambda *a, **k: str(audio))
    monkeypatch.setattr(gradio_app, "_probe_duration", lambda *a, **k: 2.0)

    def hang(*args, **kwargs):
        time.sleep(5)
        return ("hello world this is enough words", "en")

    # Patch the transcription call used by the handler.
    monkeypatch.setattr(gradio_app, "transcribe_audio", hang)

    started = time.time()
    with pytest.raises(gr.Error) as exc:
        gradio_app._analyze_practice_handler.__wrapped__(
            str(video), "Tell me about yourself", "English", False, None
        )
    elapsed = time.time() - started

    assert elapsed < 3.0
    msg = str(exc.value).lower()
    assert "timed out" in msg or "timeout" in msg
