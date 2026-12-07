"""Generalised-evaluation regressions.

Each archetype below represents a *different kind* of real interview answer, so
the scoring pipeline is verified to adapt (weights, rubrics, guards) rather than
reproduce one sample transcript. No LLM or video file is required: metrics are
synthetic but shaped exactly like the service output.
"""

from __future__ import annotations

import pytest

from app.schemas import validate_scorecard
from app.services import scoring
from app.services.text_analysis import classify_question


def _card(text, speech, visual) -> dict:
    return scoring.build_scorecard(text, speech, visual)


def _ids(items) -> set:
    found: set = set()
    for item in items:
        found |= scoring._metric_ids_in_text(item)
    return found


# --------------------------------------------------------------------------- #
#  Dynamic question routing
# --------------------------------------------------------------------------- #
class TestDynamicRouting:
    @pytest.mark.parametrize(
        "question,expected",
        [
            ("Tell me about yourself.", "introduction"),
            ("Tell me about a time you handled conflict.", "behavioral"),
            ("How would you design a scalable API?", "technical"),
            ("What would you do if a colleague missed a deadline?", "situational"),
            ("What is your favourite colour?", "general_unstructured"),
        ],
    )
    def test_classifies_five_types(self, question, expected):
        assert classify_question(question) == expected

    def test_missing_question_uses_transcript(self):
        assert (
            classify_question(
                "", "At my last role I led a migration and as a result we "
                "reduced latency by 40%."
            )
            == "behavioral"
        )

    def test_legacy_general_alias_stays_lower_than_star_types(self):
        text = {
            "word_count": 140,
            "star_score": 8.0,
            "relevance_score": 7.0,
            "conciseness_score": 6.0,
        }
        behavioral = _card({**text, "question_type": "behavioral"}, {}, {})[
            "content_score"
        ]
        general = _card({**text, "question_type": "general"}, {}, {})[
            "content_score"
        ]
        assert general < behavioral


# --------------------------------------------------------------------------- #
#  Archetypes
# --------------------------------------------------------------------------- #
class TestArchetypes:
    def test_strong_star_answer_is_scored_high_with_all_modalities(self):
        card = _card(
            {
                "word_count": 180,
                "question_type": "behavioral",
                "filler_word_count": 1,
                "filler_word_counts": {"um": 1},
                "filler_words_per_minute": 1.0,
                "star_score": 8.5,
                "relevance_score": 8.0,
                "conciseness_score": 8.0,
            },
            {
                "speaking_rate_wpm": 145.0,
                "words_per_minute": 140.0,
                "pause_ratio": 0.15,
                "pause_count": 4,
                "duration_seconds": 90.0,
                "clarity_score": 8.5,
            },
            {
                "face_detection_percent": 92.0,
                "eye_contact_percent": 85.0,
                "posture_stability_score": 8.0,
                "head_movement_score": 8.0,
                "face_frames": 300,
                "analysis_available": True,
            },
        )
        assert card["visual_analysis_available"] is True
        assert card["visual_score"] is not None
        assert card["weights"] == {"content": 0.4, "speech": 0.3, "visual": 0.3}
        assert card["overall_score"] >= 7.0
        assert sum(card["weights"].values()) == pytest.approx(1.0)

    def test_nervous_filler_heavy_answer_lands_in_weaknesses(self):
        card = _card(
            {
                "word_count": 150,
                "question_type": "behavioral",
                "filler_word_count": 22,
                "filler_word_counts": {"um": 12, "like": 10},
                "filler_words_per_minute": 14.0,
                "star_score": 5.5,
                "relevance_score": 5.0,
                "conciseness_score": 4.0,
            },
            {
                "speaking_rate_wpm": 90.0,
                "pause_ratio": 0.5,
                "pause_count": 20,
                "duration_seconds": 60.0,
                "clarity_score": 5.5,
            },
            {
                "face_detection_percent": 80.0,
                "eye_contact_percent": 40.0,
                "posture_stability_score": 5.0,
                "head_movement_score": 5.0,
                "face_frames": 240,
            },
        )
        facts = {fact["id"]: fact for fact in scoring._metric_facts(card)}
        assert facts["filler"]["status"] == "weakness"
        assert facts["speaking_rate"]["status"] == "weakness"

        review = scoring._fallback_review(card)
        strengths = " ".join(review["strengths"]).lower()
        assert "filler" not in strengths
        assert not (_ids(review["strengths"]) & _ids(review["improvement_tips"]))

    def test_fast_technical_pitch_uses_technical_rubric_and_rate_tip(self):
        card = _card(
            {
                "word_count": 120,
                "question_type": "technical",
                "filler_word_count": 0,
                "filler_word_counts": {},
                "filler_words_per_minute": 0.0,
                "star_score": 7.0,
                "relevance_score": 7.0,
                "conciseness_score": 6.0,
            },
            {
                "speaking_rate_wpm": 230.0,
                "pause_ratio": 0.2,
                "pause_count": 3,
                "duration_seconds": 40.0,
                "clarity_score": 7.5,
            },
            {
                "face_detection_percent": 88.0,
                "eye_contact_percent": 70.0,
                "posture_stability_score": 7.0,
                "head_movement_score": 7.0,
                "face_frames": 200,
            },
        )
        facts = {fact["id"]: fact for fact in scoring._metric_facts(card)}
        assert facts["star"]["label"] == "Technical reasoning"

        review = scoring._fallback_review(card)
        tips = " ".join(review["improvement_tips"]).lower()
        assert "slow down" in tips

    def test_technical_answer_without_star_avoids_star_jargon(self):
        card = _card(
            {
                "word_count": 160,
                "question_type": "technical",
                "star_score": 4.0,
                "relevance_score": 6.0,
                "conciseness_score": 6.0,
                "filler_word_count": 2,
                "filler_words_per_minute": 1.2,
            },
            {"speaking_rate_wpm": 140.0, "pause_ratio": 0.2, "clarity_score": 7.0},
            {},
        )
        review = scoring._fallback_review(card)
        text = " ".join(
            review["weaknesses"] + review["improvement_tips"]
        ).lower()
        assert "star" not in text
        assert "trade-off" in text

    def test_short_answer_without_face_reweights_and_guards(self):
        card = _card(
            {
                "word_count": 8,
                "question_type": "behavioral",
                "star_score": 6.0,
                "relevance_score": 8.0,
                "conciseness_score": 8.0,
                "filler_word_count": 0,
                "filler_words_per_minute": 0.0,
            },
            {
                "speaking_rate_wpm": 90.0,
                "words_per_minute": 40.0,
                "pause_ratio": 0.4,
                "pause_count": 3,
                "duration_seconds": 12.0,
                "clarity_score": 5.0,
            },
            {
                "face_detection_percent": 0.0,
                "eye_contact_percent": 0.0,
                "posture_stability_score": 0.0,
                "head_movement_score": 0.0,
                "face_frames": 2,
                "analysis_available": False,
            },
        )
        assert card["visual_score"] is None
        assert card["visual_analysis_available"] is False
        assert card["weights"]["content"] == 0.55
        assert card["weights"]["speech"] == 0.45
        assert card["weights"]["visual"] == 0.0
        expected = round(
            0.55 * card["content_score"] + 0.45 * card["speech_score"], 2
        )
        assert card["overall_score"] == expected

    def test_short_transcript_guard_clamps_but_preserves_unknown(self):
        from app.services.text_analysis import _apply_length_and_quality_guards

        star, relevance, conciseness = _apply_length_and_quality_guards(
            8.5, 8.0, 8.0, word_count=8, repetition_ratio=0.0
        )
        assert star == 2.5
        assert relevance == 2.5
        assert conciseness == 2.5

        _star, relevance, conciseness = _apply_length_and_quality_guards(
            6.0, None, None, word_count=8, repetition_ratio=0.0
        )
        assert relevance is None
        assert conciseness is None


# --------------------------------------------------------------------------- #
#  Contracts: schema + UI serialisation
# --------------------------------------------------------------------------- #
class TestContracts:
    def test_scorecard_validates_against_strict_schema(self):
        card = _card(
            {
                "word_count": 120,
                "question_type": "behavioral",
                "star_score": 7.0,
                "relevance_score": 7.0,
                "conciseness_score": 7.0,
                "filler_word_count": 3,
                "filler_word_counts": {"um": 3},
                "filler_words_per_minute": 1.5,
            },
            {"speaking_rate_wpm": 140.0, "clarity_score": 7.5},
            {},
        )
        parsed = validate_scorecard(card)
        assert parsed.text_metrics.filler_word_counts.um == 3
        assert parsed.visual_score is None

    def test_metrics_table_uses_canonical_wpm_once(self):
        from app.ui.gradio_app import _metrics_table

        card = _card(
            {
                "word_count": 120,
                "question_type": "behavioral",
                "star_score": 7.0,
                "filler_word_counts": {"um": 2},
            },
            {
                "speaking_rate_wpm": 140.0,
                "words_per_minute": 130.0,
                "clarity_score": 7.5,
            },
            {},
        )
        rows = _metrics_table(card)
        labels = [row[1] for row in rows]
        assert labels.count("Effective WPM") == 1
        assert labels.count("Articulation WPM") == 1
        assert "Speaking Rate Wpm" not in labels
        assert "Words Per Minute" not in labels
        assert all(row[0] in {"Text", "Speech", "Visual", "Score"} for row in rows)
