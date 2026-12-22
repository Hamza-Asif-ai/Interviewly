"""Regression tests for the evaluation-pipeline fixes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import config
from app.services import scoring, transcription
from app.ui import gradio_app


def _good_card(**text_overrides):
    text = {
        "word_count": 136,
        "words_per_minute": 136.0,
        "filler_word_count": 2,
        "filler_word_counts": {"um": 1, "like": 1},
        "filler_words_per_minute": 2.0,
        "star_score": 7.5,
        "relevance_score": 7.2,
        "conciseness_score": 7.7,
    }
    text.update(text_overrides)
    speech = {
        "speaking_rate_wpm": 136.0,
        "words_per_minute": 136.0,
        "pause_count": 12,
        "pause_ratio": 0.22,
        "pitch_std_hz": 52.0,
        "clarity_score": 8.1,
    }
    visual = {
        "face_detection_percent": 92.0,
        "eye_contact_percent": 81.0,
        "posture_stability_score": 8.0,
        "head_movement_score": 8.4,
        "face_frames": 452,
    }
    return scoring.build_scorecard(text, speech, visual)


class TestFillerMetricSanitization:
    def test_filler_counts_are_integers_and_only_in_text_metrics(self) -> None:
        card = scoring.build_scorecard(
            {
                "word_count": 10,
                "filler_word_counts": {"um": 0.000946, "like": 1.6},
                "filler_words_per_minute": 0.000946,
            },
            {
                "filler_word_count": 0.000946,
                "filler_word_counts": {"um": 0.000946},
                "filler_words_per_minute": 0.000946,
                "speaking_rate_wpm": 140.0,
            },
            {},
        )
        text = card["text_metrics"]
        speech = card["speech_metrics"]

        assert text["filler_word_counts"] == {"um": 0, "like": 2}
        assert text["filler_word_count"] == 2
        assert isinstance(text["filler_word_count"], int)
        assert all(isinstance(value, int) for value in text["filler_word_counts"].values())
        assert not any(key in speech for key in scoring._FILLER_KEYS)

    def test_filler_counts_are_promoted_from_legacy_speech_metrics(self) -> None:
        card = scoring.build_scorecard(
            {"word_count": 10},
            {
                "filler_word_count": 4.7,
                "filler_word_counts": {"um": 3.2, "uh": 1.5},
                "speaking_rate_wpm": 140.0,
            },
            {},
        )
        assert card["text_metrics"]["filler_word_counts"] == {"um": 3, "uh": 2}
        assert card["text_metrics"]["filler_word_count"] == 5
        assert not any(key in card["speech_metrics"] for key in scoring._FILLER_KEYS)

    def test_ui_renders_filler_counts_as_integers_and_only_under_text(self) -> None:
        card = scoring.build_scorecard(
            {
                "word_count": 10,
                "filler_word_counts": {"um": 4.0, "uh": None},
            },
            {"filler_word_count": 4.0, "filler_word_counts": {"um": 4.0}},
            {},
        )
        rows = gradio_app._metrics_table(card)
        filler_rows = [row for row in rows if "Filler" in str(row[1])]

        assert filler_rows
        assert all(row[0] == "Text" for row in filler_rows)
        assert ["Text", "Filler Word Counts: Um", 4] in [
            [row[0], row[1], row[2]] for row in filler_rows
        ]


class TestSpeechScoreRecalibration:
    def test_comfortable_delivery_scores_high(self) -> None:
        card = _good_card()
        assert 8.0 <= card["speech_score"] <= 10.0

    def test_filler_penalty_applies_once_in_speech(self) -> None:
        clean = _good_card(filler_word_count=0, filler_word_counts={},
                           filler_words_per_minute=0.0)
        noisy = _good_card(filler_word_count=20,
                           filler_word_counts={"um": 20},
                           filler_words_per_minute=20.0)
        assert clean["speech_score"] > noisy["speech_score"]
        assert clean["content_score"] > noisy["content_score"]

    def test_problematic_delivery_scores_low(self) -> None:
        card = scoring.build_scorecard(
            {"word_count": 150, "filler_word_count": 20,
             "filler_word_counts": {"um": 20}, "filler_words_per_minute": 15.0},
            {"speaking_rate_wpm": 230.0, "pause_ratio": 0.65,
             "pause_count": 40, "clarity_score": 4.0},
            {},
        )
        assert card["speech_score"] < 6.0

    def test_effective_wpm_is_preferred_over_silence_inflated_wpm(self) -> None:
        voiced = scoring.build_scorecard(
            {"word_count": 136},
            {"speaking_rate_wpm": 136.0, "words_per_minute": 300.0,
             "pause_ratio": 0.2, "clarity_score": 8.0},
            {},
        )
        slurred = scoring.build_scorecard(
            {"word_count": 136},
            {"speaking_rate_wpm": 0.0, "words_per_minute": 300.0,
             "pause_ratio": 0.2, "clarity_score": 8.0},
            {},
        )
        assert voiced["speech_score"] > slurred["speech_score"]


class TestContextAwareContentScoring:
    def test_weights_change_with_question_type(self) -> None:
        metrics = {
            "word_count": 100,
            "star_score": 9.0,
            "relevance_score": 3.0,
            "conciseness_score": 5.0,
        }
        behavioral = scoring.build_scorecard(
            {**metrics, "question_type": "behavioral"}, {}, {}
        )["content_score"]
        introduction = scoring.build_scorecard(
            {**metrics, "question_type": "introduction"}, {}, {}
        )["content_score"]
        general = scoring.build_scorecard(
            {**metrics, "question_type": "general"}, {}, {}
        )["content_score"]
        legacy = scoring.build_scorecard(metrics, {}, {})["content_score"]

        assert general < introduction < behavioral
        assert general < legacy < behavioral

    def test_introduction_feedback_avoids_star_jargon(self) -> None:
        card = scoring.build_scorecard(
            {
                "word_count": 90,
                "question_type": "introduction",
                "star_score": 5.0,
                "relevance_score": 7.5,
                "conciseness_score": 7.0,
                "filler_word_count": 1,
                "filler_words_per_minute": 1.0,
            },
            {"speaking_rate_wpm": 140.0, "pause_ratio": 0.2,
             "clarity_score": 8.0},
            {},
        )
        review = scoring._fallback_review(card)
        weakness_text = " ".join(
            review["weaknesses"] + review["improvement_tips"]
        ).lower()

        assert "star" not in weakness_text
        assert "background" in weakness_text


class TestNonContradictoryFeedback:
    def test_strengths_weaknesses_and_tips_are_partitioned(self) -> None:
        card = scoring.build_scorecard(
            {
                "word_count": 180,
                "question_type": "behavioral",
                "filler_word_count": 20,
                "filler_word_counts": {"um": 20},
                "filler_words_per_minute": 12.0,
                "star_score": 7.5,
                "relevance_score": 7.0,
                "conciseness_score": 5.0,
            },
            {
                "speaking_rate_wpm": 140.0,
                "pause_ratio": 0.2,
                "pause_count": 8,
                "pitch_std_hz": 40.0,
                "clarity_score": 8.5,
            },
            {
                "face_detection_percent": 92.0,
                "eye_contact_percent": 85.0,
                "posture_stability_score": 8.0,
                "head_movement_score": 8.0,
                "face_frames": 300,
            },
        )
        review = scoring._fallback_review(card)
        strengths = " ".join(review["strengths"]).lower()
        weaknesses = " ".join(review["weaknesses"]).lower()
        tips = " ".join(review["improvement_tips"]).lower()

        assert "filler" not in strengths
        assert "eye contact" not in weaknesses
        assert "wpm" not in weaknesses and "speaking rate" not in weaknesses
        assert "wpm" not in tips and "speaking rate" not in tips

        strength_ids = set().union(
            *(scoring._metric_ids_in_text(item) for item in review["strengths"])
        )
        weakness_ids = set().union(
            *(scoring._metric_ids_in_text(item) for item in review["weaknesses"])
        )
        tip_ids = set().union(
            *(scoring._metric_ids_in_text(item) for item in review["improvement_tips"])
        )
        assert not (strength_ids & weakness_ids)
        assert not (strength_ids & tip_ids)

    def test_llm_items_crossing_the_partition_are_dropped(self) -> None:
        filtered = scoring._filter_partitioned_items(
            [
                "Your pace was steady at 140 WPM.",
                "Filler words were high at 12 per minute.",
                "Keep up the good work.",
            ],
            allowed={"speaking_rate"},
            forbidden={"filler"},
        )
        assert filtered == ["Your pace was steady at 140 WPM.", "Keep up the good work."]


class TestWhisperVocabularySettings:
    def test_groq_transcription_receives_domain_prompt_and_language(self, monkeypatch, tmp_path) -> None:
        captured = {}
        audio = tmp_path / "audio.wav"
        audio.write_bytes(b"RIFF")

        class FakeTranscriptions:
            def create(self, **kwargs):
                captured.update(kwargs)
                return SimpleNamespace(text="Interview answer", language="en", segments=[])

        class FakeClient:
            audio = SimpleNamespace(transcriptions=FakeTranscriptions())

        monkeypatch.setattr(transcription, "_get_groq_client", lambda: FakeClient())
        monkeypatch.setattr(config.settings, "whisper_initial_prompt", "interview vocabulary")
        monkeypatch.setattr(config.settings, "whisper_lang", "en")
        monkeypatch.setattr(config.settings, "groq_whisper_model", "whisper-large-v3-turbo")
        monkeypatch.setattr(config.settings, "groq_transcription_timeout", 30.0)

        text, language = transcription._transcribe_local(str(audio))

        assert text == "Interview answer"
        assert language == "en"
        assert captured["prompt"] == "interview vocabulary"
        assert captured["language"] == "en"
        assert captured["model"] == "whisper-large-v3-turbo"
