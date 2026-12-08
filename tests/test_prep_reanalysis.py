"""Regression tests for iterating on a prep guide without re-uploading the CV."""

from __future__ import annotations

import os
import sys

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


def _guide() -> dict:
    return {
        "technical_questions": [
            {"question": f"Technical question {i}", "answer": f"STAR answer {i}"}
            for i in range(5)
        ],
        "behavioral_questions": [
            {"question": f"Behavioral question {i}", "answer": f"STAR answer {i}"}
            for i in range(3)
        ],
        "positioning_tips": [f"Positioning tip {i}" for i in range(5)],
        "skill_gaps": [f"Skill gap {i}" for i in range(5)],
    }


@pytest.fixture
def fake_prep_pipeline(monkeypatch):
    calls = {"extract": 0, "indexed": [], "generate": 0}

    def fake_extract(_path):
        calls["extract"] += 1
        return "Experienced Python engineer with FastAPI skills."

    class FakeEngine:
        def __init__(self, _session_id):
            pass

        def index_documents(self, cv_text, job_description, company_overview):
            calls["indexed"].append((cv_text, job_description, company_overview))

        async def generate(self):
            calls["generate"] += 1
            return _guide()

        def cleanup(self):
            pass

    monkeypatch.setattr(gradio_app, "extract_text_from_file", fake_extract)
    monkeypatch.setattr(gradio_app, "PrepEngine", FakeEngine)
    monkeypatch.setattr(gradio_app, "SessionLocal", _FakeDB)
    monkeypatch.setattr(gradio_app, "build_prep_guide_pdf", lambda *a, **k: None)
    return calls


def test_editing_job_and_company_reuses_cached_cv(fake_prep_pipeline, tmp_path) -> None:
    cv = tmp_path / "cv.txt"
    cv.write_text("Experienced Python engineer.", encoding="utf-8")

    first = gradio_app._generate_prep_handler(str(cv), "Job A", "Company A", False)
    assert len(first) == 3
    state = first[2]
    assert cv.exists()
    assert state["cv_text"].startswith("Experienced")
    assert fake_prep_pipeline["extract"] == 1

    second = gradio_app._generate_prep_handler(str(cv), "Job B", "Company B", False, state)
    new_state = second[2]
    assert cv.exists()
    assert fake_prep_pipeline["extract"] == 1
    assert fake_prep_pipeline["indexed"][-1] == (
        "Experienced Python engineer with FastAPI skills.",
        "Job B",
        "Company B",
    )
    assert new_state["identity"] == state["identity"]

    cleared = gradio_app._on_cv_clear(new_state)
    assert cleared is None
    assert not cv.exists()

    with pytest.raises(gr.Error, match="Please upload a CV"):
        gradio_app._generate_prep_handler(None, "Job C", "Company C", False, cleared)


def test_replacing_cv_deletes_previous_file_and_invalidates_cache(tmp_path) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("first", encoding="utf-8")
    second.write_text("second", encoding="utf-8")

    state = gradio_app._on_cv_change(str(first), None)
    assert isinstance(state, dict) and first.exists()

    state = gradio_app._on_cv_change(str(second), state)
    assert not first.exists()
    assert second.exists()
    assert state["cv_path"] == os.path.abspath(str(second))
    assert "cv_text" not in state


def test_changed_cv_content_invalidates_cache(fake_prep_pipeline, tmp_path) -> None:
    cv = tmp_path / "cv.txt"
    cv.write_text("first version", encoding="utf-8")
    first = gradio_app._generate_prep_handler(str(cv), "Job A", "", False)
    state = first[2]

    cv.write_text("a completely different replacement version", encoding="utf-8")
    second = gradio_app._generate_prep_handler(str(cv), "Job B", "", False, state)
    assert fake_prep_pipeline["extract"] == 2
    assert second[2]["identity"] != state["identity"]
