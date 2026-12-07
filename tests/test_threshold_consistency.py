"""Threshold <-> feedback consistency for every evaluated metric.

These tests are intentionally video-agnostic: they synthesise metrics like the
analysis services emit them and assert that the single source of truth in
``scoring.OPTIMAL_RANGES`` drives both the strength/weakness decision and the
range text shown to the candidate. No transcript or media file is required.
"""

from __future__ import annotations

import pytest

from app.services import scoring

# metric_id -> (metrics bucket, fact id produced by _metric_facts)
METRIC_CASES = [
    ("effective_wpm", "speech", "speaking_rate"),
    ("articulation_wpm", "speech", "articulation_wpm"),
    ("filler_words_per_minute", "text", "filler"),
    ("pause_ratio", "speech", "pause"),
    ("pauses_per_minute", "speech", "pause"),
    ("clarity_score", "speech", "clarity"),
    ("pitch_std_hz", "speech", "pitch"),
    ("star_score", "text", "star"),
    ("relevance_score", "text", "relevance"),
    ("conciseness_score", "text", "conciseness"),
    ("eye_contact_percent", "visual", "eye_contact"),
    ("posture_stability_score", "visual", "posture"),
    ("head_movement_score", "visual", "head_movement"),
    ("face_detection_percent", "visual", "face_detection"),
]


def _base_metrics():
    """A fully-populated scorecard where every metric is inside its range."""
    text = {
        "word_count": 200,
        "question_type": "behavioral",
        "filler_word_count": 2,
        "filler_word_counts": {"um": 2},
        "filler_words_per_minute": 2.0,
        "star_score": 8.0,
        "relevance_score": 8.0,
        "conciseness_score": 8.0,
    }
    speech = {
        "effective_wpm": 145.0,
        "words_per_minute": 145.0,
        "articulation_wpm": 185.0,
        "speaking_rate_wpm": 185.0,
        "pause_ratio": 0.20,
        "pause_count": 8,
        "pauses_per_minute": 5.0,
        "duration_seconds": 120.0,
        "pitch_std_hz": 50.0,
        "clarity_score": 8.0,
    }
    visual = {
        "face_detection_percent": 95.0,
        "eye_contact_percent": 80.0,
        "posture_stability_score": 8.0,
        "head_movement_score": 8.0,
        "face_frames": 300,
        "analysis_available": True,
    }
    return text, speech, visual


def _facts_for(metric_id: str, value: float):
    text, speech, visual = _base_metrics()
    {"text": text, "speech": speech, "visual": visual}[
        next(bucket for mid, bucket, _ in METRIC_CASES if mid == metric_id)
    ][metric_id] = value
    card = scoring.build_scorecard(text, speech, visual)
    return {fact["id"]: fact for fact in scoring._metric_facts(card)}


def _boundaries(metric_id: str) -> tuple[float, float, float, float]:
    """Return (below, low, mid, high, above) for a metric."""
    low, high = scoring.OPTIMAL_RANGES[metric_id]
    span = max(high - low, 1.0)
    step = max(span * 0.01, 1e-3)
    return low - step, low, (low + high) / 2.0, high, high + step


@pytest.mark.parametrize("metric_id,bucket,fact_id", METRIC_CASES)
def test_status_and_phrase_partition_match_config(metric_id, bucket, fact_id):
    """Below-min and above-max are weaknesses; in-range values are strengths."""
    below, low, mid, high, above = _boundaries(metric_id)

    for value, expected in (
        (below, "weakness"),
        (low, "strength"),
        (mid, "strength"),
        (high, "strength"),
        (above, "weakness"),
    ):
        fact = _facts_for(metric_id, value)[fact_id]
        assert fact["status"] == expected, (metric_id, value)

        # An in-range metric may never carry an "outside the range" message,
        # and an out-of-range metric may never carry a strength message.
        if expected == "strength":
            assert fact["strength_phrase"]
            assert not fact["weakness_phrase"]
        else:
            assert fact["weakness_phrase"]
            assert not fact["strength_phrase"]


@pytest.mark.parametrize("metric_id,bucket,fact_id", METRIC_CASES)
def test_metric_status_is_the_config_status(metric_id, bucket, fact_id):
    """_metric_status and the fact partition must come from the same bounds."""
    below, low, mid, high, above = _boundaries(metric_id)
    assert scoring._metric_status(metric_id, low) == "strength"
    assert scoring._metric_status(metric_id, mid) == "strength"
    assert scoring._metric_status(metric_id, high) == "strength"
    assert scoring._metric_status(metric_id, below) == "weakness"
    assert scoring._metric_status(metric_id, above) == "weakness"


class TestUnitConsistency:
    def test_pause_ratio_config_is_decimal_not_percent(self):
        low, high = scoring.OPTIMAL_RANGES["pause_ratio"]
        assert 0.0 <= low < high <= 1.0
        assert scoring._range_text("pause_ratio") == "8-35%"

    def test_decimal_pause_ratio_is_not_compared_to_percent_numbers(self):
        # 0.20 is a decimal ratio and sits inside the 8-35% comfort zone.
        fact = _facts_for("pause_ratio", 0.20)["pause"]
        assert fact["status"] == "strength"
        assert "20%" in fact["value_text"]

    def test_percentage_scale_pause_ratio_is_flagged_not_silently_accepted(self):
        # 20 is a percent-scale value; in decimal space it is far above the max.
        fact = _facts_for("pause_ratio", 20.0)["pause"]
        assert fact["status"] == "weakness"

    def test_pause_ratio_boundary_values_use_decimal_bounds(self):
        assert _facts_for("pause_ratio", 0.08)["pause"]["status"] == "strength"
        assert _facts_for("pause_ratio", 0.35)["pause"]["status"] == "strength"
        assert _facts_for("pause_ratio", 0.079)["pause"]["status"] == "weakness"
        assert _facts_for("pause_ratio", 0.351)["pause"]["status"] == "weakness"


class TestPauseFeedbackHasNoContradiction:
    def test_ratio_inside_range_but_ppr_too_high_never_claims_ratio_is_outside(self):
        text, speech, visual = _base_metrics()
        speech["pause_ratio"] = 0.20  # inside 8-35%
        speech["pauses_per_minute"] = 20.0  # above 15/min
        card = scoring.build_scorecard(text, speech, visual)
        fact = {f["id"]: f for f in scoring._metric_facts(card)}["pause"]

        assert fact["status"] == "weakness"
        weakness = fact["weakness_phrase"].lower()
        # The ratio is fine; the weakness must be attributed to pauses/minute.
        assert "8-35" not in weakness
        assert "pauses per minute" in weakness
        assert "15" in weakness

    def test_ratio_outside_range_names_the_ratio_range(self):
        text, speech, visual = _base_metrics()
        speech["pause_ratio"] = 0.50
        speech["pauses_per_minute"] = 5.0
        card = scoring.build_scorecard(text, speech, visual)
        fact = {f["id"]: f for f in scoring._metric_facts(card)}["pause"]

        assert fact["status"] == "weakness"
        assert "8-35%" in fact["weakness_phrase"]

    def test_both_pause_signals_inside_is_a_strength(self):
        text, speech, visual = _base_metrics()
        speech["pause_ratio"] = 0.20
        speech["pauses_per_minute"] = 5.0
        card = scoring.build_scorecard(text, speech, visual)
        fact = {f["id"]: f for f in scoring._metric_facts(card)}["pause"]
        assert fact["status"] == "strength"
        assert "8-35%" in fact["strength_phrase"]


class TestSingleSourceOfTruth:
    def test_editing_config_updates_both_threshold_and_message(self, monkeypatch):
        monkeypatch.setitem(scoring.OPTIMAL_RANGES, "effective_wpm", (140.0, 150.0))
        text, speech, visual = _base_metrics()
        speech["effective_wpm"] = 155.0  # inside old 130-160, outside new range
        card = scoring.build_scorecard(text, speech, visual)
        fact = {f["id"]: f for f in scoring._metric_facts(card)}["speaking_rate"]

        assert fact["status"] == "weakness"
        assert "140-150 WPM" in fact["weakness_phrase"]
        assert "155" in fact["value_text"]

    def test_editing_pause_config_updates_status_and_percentage_text(self, monkeypatch):
        monkeypatch.setitem(scoring.OPTIMAL_RANGES, "pause_ratio", (0.10, 0.20))
        text, speech, visual = _base_metrics()
        speech["pause_ratio"] = 0.25
        speech["pauses_per_minute"] = 5.0
        card = scoring.build_scorecard(text, speech, visual)
        fact = {f["id"]: f for f in scoring._metric_facts(card)}["pause"]

        assert fact["status"] == "weakness"
        assert "10-20%" in fact["weakness_phrase"]

    def test_llm_prompt_ranges_are_injected_from_config(self, monkeypatch):
        monkeypatch.setitem(scoring.OPTIMAL_RANGES, "effective_wpm", (140.0, 150.0))
        monkeypatch.setitem(
            scoring.OPTIMAL_RANGES, "articulation_wpm", (170.0, 200.0)
        )
        values = scoring._prompt_range_values()
        assert values["effective_wpm_range"] == "140-150 WPM"
        assert values["articulation_wpm_range"] == "170-200 WPM"

        review = scoring.SCORE_REVIEW_PROMPT.format(
            question_type="behavioral",
            strength_metrics="- x",
            weakness_metrics="- y",
            **values,
        )
        tips = scoring.SCORE_TIPS_PROMPT.format(
            question_type="behavioral",
            strength_metrics="- x",
            weakness_metrics="- y",
            **values,
        )
        assert "140-150 WPM" in review
        assert "170-200 WPM" in review
        assert "140-150 WPM" in tips
        assert "170-200 WPM" in tips
