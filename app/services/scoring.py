"""Score combining + LLM strengths/weaknesses/tips generation."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .llm import extract_faithful_json, parallel_chat_completions
from ..config import settings

logger = logging.getLogger(__name__)

SCORE_REVIEW_PROMPT = """You are an elite interview coach reviewing a candidate's performance metrics.
QUESTION TYPE: {question_type}

STRENGTH METRICS (INSIDE the optimal range — you may ONLY praise these):
{strength_metrics}

WEAKNESS METRICS (OUTSIDE the optimal range — you may ONLY criticise these):
{weakness_metrics}

Return ONLY valid JSON with exactly these keys (no other text):
{{
  "strengths": ["...", "...", "..."],
  "weaknesses": ["...", "...", "..."]
}}
RULES:
- Use exactly 3 strengths and exactly 3 weaknesses.
- A strength must reference ONLY a STRENGTH METRIC.
- A weakness must reference ONLY a WEAKNESS METRIC.
- NEVER praise and criticise the same metric. A metric listed under STRENGTH
  METRICS must never appear in weaknesses, and a metric listed under WEAKNESS
  METRICS must never appear in strengths.
- Compare Effective WPM against the {effective_wpm_range} conversational target
  and Articulation WPM against its own {articulation_wpm_range} active-speech range.
- Tie every weakness to at least one concrete metric value. Be kind but honest."""

SCORE_TIPS_PROMPT = """You are an elite interview coach. A candidate practised an
interview answer and the system measured these metrics.
QUESTION TYPE: {question_type}

WEAKNESS METRICS (OUTSIDE the optimal range — these are the ONLY metrics you may improve):
{weakness_metrics}

STRENGTH METRICS (INSIDE the optimal range — do NOT tell the candidate to change these):
{strength_metrics}

Return ONLY valid JSON with exactly this key (no other text):
{{
  "improvement_tips": ["...", "...", "..."]
}}
RULES:
- Give exactly 3 specific, actionable improvement tips, each tied to a WEAKNESS METRIC.
- NEVER tell the candidate to change a STRENGTH METRIC, and never mention the
  same metric as both a strength and an improvement area.
- Apply the correct WPM target to each metric: compare Effective WPM against the
  {effective_wpm_range} conversational target, but compare Articulation WPM
  against its own {articulation_wpm_range} active-speech range. Never ask a
  candidate to lower Articulation WPM into the {effective_wpm_range}
  conversational target.
- Do not invent metrics that are not listed above. Be kind but honest."""


MIN_FACE_FRAMES = 5
MIN_FACE_DETECTION_PERCENT = 10.0

# Dynamic modality weights. When visual analysis is unavailable the overall
# score re-normalises across Content and Speech instead of being dragged down
# by a meaningless zero.
_MODALITY_WEIGHTS_WITH_VISUAL = {"content": 0.40, "speech": 0.30, "visual": 0.30}
_MODALITY_WEIGHTS_NO_VISUAL = {"content": 0.55, "speech": 0.45, "visual": 0.0}

_FILLER_KEYS = ("filler_word_count", "filler_word_counts", "filler_words_per_minute")

_FACT_STRENGTH_ORDER = [
    "speaking_rate", "articulation_wpm", "filler", "eye_contact", "pause",
    "clarity", "pitch", "star", "relevance", "conciseness", "posture",
    "head_movement", "face_detection", "word_count",
]
_FACT_WEAKNESS_ORDER = [
    "face_detection", "clarity", "star", "relevance", "conciseness",
    "articulation_wpm", "speaking_rate", "pause", "filler", "pitch",
    "eye_contact", "posture", "head_movement",
]

# --------------------------------------------------------------------------- #
#  Single source of truth for every optimal metric range.
# --------------------------------------------------------------------------- #
# Both the threshold checks (_metric_status) and every user-facing feedback
# string MUST read these bounds. Ratio metrics stay in their native decimal
# scale here (e.g. pause_ratio 0.08-0.35, never 8-35); conversion to a display
# unit happens only in _range_text / the value formatter.
OPTIMAL_RANGES: Dict[str, Tuple[float, float]] = {
    "effective_wpm": (130.0, 160.0),
    "articulation_wpm": (160.0, 210.0),
    "filler_words_per_minute": (0.0, 4.0),
    "pause_ratio": (0.08, 0.35),
    "pauses_per_minute": (1.0, 15.0),
    "clarity_score": (6.5, 10.0),
    "pitch_std_hz": (15.0, 100.0),
    "star_score": (6.5, 10.0),
    "relevance_score": (6.5, 10.0),
    "conciseness_score": (6.0, 10.0),
    "eye_contact_percent": (60.0, 100.0),
    "posture_stability_score": (6.5, 10.0),
    "head_movement_score": (6.5, 10.0),
    "face_detection_percent": (80.0, 100.0),
}

# Display scaling per metric: (multiplier, decimal places, unit suffix).
_RANGE_FORMATS: Dict[str, Tuple[float, int, str]] = {
    "effective_wpm": (1.0, 0, " WPM"),
    "articulation_wpm": (1.0, 0, " WPM"),
    "filler_words_per_minute": (1.0, 0, " per minute"),
    "pause_ratio": (100.0, 0, "%"),
    "pauses_per_minute": (1.0, 0, " per minute"),
    "clarity_score": (1.0, 1, "/10"),
    "pitch_std_hz": (1.0, 0, " Hz"),
    "star_score": (1.0, 1, "/10"),
    "relevance_score": (1.0, 1, "/10"),
    "conciseness_score": (1.0, 1, "/10"),
    "eye_contact_percent": (1.0, 0, "%"),
    "posture_stability_score": (1.0, 1, "/10"),
    "head_movement_score": (1.0, 1, "/10"),
    "face_detection_percent": (1.0, 0, "%"),
}

# Backwards-compatible aliases; the code below always reads OPTIMAL_RANGES so a
# single edit to the dictionary updates every check and message together.
EFFECTIVE_WPM_RANGE = OPTIMAL_RANGES["effective_wpm"]
ARTICULATION_WPM_RANGE = OPTIMAL_RANGES["articulation_wpm"]


def _range_text(metric_id: str) -> str:
    """Render a metric's optimal range in its display unit from OPTIMAL_RANGES."""
    low, high = OPTIMAL_RANGES[metric_id]
    scale, digits, unit = _RANGE_FORMATS[metric_id]
    return f"{low * scale:.{digits}f}-{high * scale:.{digits}f}{unit}"


def _metric_status(metric_id: str, value: float) -> str:
    """Classify a metric against its configured optimal range."""
    low, high = OPTIMAL_RANGES[metric_id]
    return _status(value, low, high)


def _prompt_range_values() -> Dict[str, str]:
    """Ranges injected into the LLM prompts so they match the threshold checks."""
    return {
        "effective_wpm_range": _range_text("effective_wpm"),
        "articulation_wpm_range": _range_text("articulation_wpm"),
    }

_CONTENT_WEIGHTS = {
    "behavioral": {"star": 0.40, "relevance": 0.35, "conciseness": 0.25},
    "situational": {"star": 0.40, "relevance": 0.35, "conciseness": 0.25},
    "technical": {"star": 0.35, "relevance": 0.40, "conciseness": 0.25},
    "introduction": {"star": 0.30, "relevance": 0.40, "conciseness": 0.30},
    "general_unstructured": {"star": 0.20, "relevance": 0.50, "conciseness": 0.30},
    "general": {"star": 0.20, "relevance": 0.50, "conciseness": 0.30},
}

_METRIC_PATTERNS = {
    "speaking_rate": re.compile(
        r"\b(?:wpm|words?\s+per\s+minute|speaking\s+rate|speaking\s+pace|"
        r"effective\s+wpm|conversational\s+(?:pace|rate|wpm)|pacing|brisk|"
        r"slow\s+down|speed\s+up)\b",
        re.IGNORECASE,
    ),
    "articulation_wpm": re.compile(r"\barticulation\b", re.IGNORECASE),
    "filler": re.compile(
        r"\bfiller|\bum\b|\buh\b|\byou know\b|\bmatlab\b|\byaani\b|\bbasically\b",
        re.IGNORECASE,
    ),
    "pause": re.compile(
        r"\bpaus(?:e|es|ing)\b|\bsilence\b|\bpauses?\s+per\s+minute\b",
        re.IGNORECASE,
    ),
    "clarity": re.compile(
        r"\bclarity\b|\bunclear\b|\bmumbl|\benunciat|\bhard\s+to\s+follow\b",
        re.IGNORECASE,
    ),
    "pitch": re.compile(
        r"\bpitch\b|\bmonoton|\bintonation\b|\bvocal variety\b", re.IGNORECASE
    ),
    "star": re.compile(
        r"\bstar\b|\bsituation\b.*\btask\b|\baction\b.*\bresult\b|\bstructur|"
        r"\breasoning\b|\bcoheren|\blogical flow\b",
        re.IGNORECASE,
    ),
    "relevance": re.compile(
        r"\brelevan|\bon[- ]topic\b|\boff[- ]topic\b|\bquestion\b|\btopic\b",
        re.IGNORECASE,
    ),
    "conciseness": re.compile(
        r"\bconcis|\brambl|\bverbos|\brepetit|\btoo long\b|\btoo short\b|"
        r"\btime limit\b",
        re.IGNORECASE,
    ),
    "eye_contact": re.compile(r"\beye contact\b", re.IGNORECASE),
    "posture": re.compile(r"\bpostur|\bslou?ch", re.IGNORECASE),
    "head_movement": re.compile(
        r"\bhead (?:movement|stability|motion)|\bfidget", re.IGNORECASE
    ),
    "face_detection": re.compile(
        r"\bface (?:detection|tracking)|\bframes?\b", re.IGNORECASE
    ),
}


def _clamp(value: float, low: float = 0.0, high: float = 10.0) -> float:
    """Clamp a value into the inclusive [low, high] range."""
    return max(low, min(high, value))


def _number(value: Any, default: float = 0.0) -> float:
    """Convert a metric to float, treating missing/unknown values as default."""
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_count(value: Any) -> int:
    """Coerce any metric into a non-negative integer count.

    Filler counts must never be ratios or probabilities; e.g. 0.000946 from a
    leaked float becomes 0, not a fractional count.
    """
    try:
        return max(0, int(round(float(value))))
    except (TypeError, ValueError):
        return 0


def _normalize_filler_metrics(
    text_metrics: Dict[str, Any], speech_metrics: Dict[str, Any]
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Keep integer filler counts in the Text bucket only.

    Text analysis owns filler counts because they are derived from the
    transcript. If a legacy report put them under Speech, promote/sanitize them
    instead of rendering a second, conflicting copy.
    """
    text = dict(text_metrics or {})
    speech = dict(speech_metrics or {})

    text_counts = text.get("filler_word_counts")
    speech_counts = speech.get("filler_word_counts")
    if not isinstance(text_counts, dict) and isinstance(speech_counts, dict):
        text_counts = speech_counts

    counts: Dict[str, int] = {}
    if isinstance(text_counts, dict):
        counts = {
            str(key): _as_count(value) for key, value in text_counts.items()
        }

    total = _as_count(text.get("filler_word_count"))
    if counts:
        total = int(sum(counts.values()))

    text["filler_word_count"] = int(total)
    text["filler_word_counts"] = counts
    text["filler_words_per_minute"] = round(
        _number(text.get("filler_words_per_minute")), 2
    )

    for key in _FILLER_KEYS:
        speech.pop(key, None)

    if "word_count" in text:
        text["word_count"] = _as_count(text.get("word_count"))
    if "pause_count" in speech:
        speech["pause_count"] = _as_count(speech.get("pause_count"))

    return text, speech


def _content_base(
    star: Optional[float],
    relevance: Optional[float],
    conciseness: Optional[float],
    question_type: Optional[str],
) -> float:
    """Average the available content signals, weighted by question type."""
    weights = _CONTENT_WEIGHTS.get((question_type or "").strip().lower())
    values = {"star": star, "relevance": relevance, "conciseness": conciseness}
    if not weights:
        available = [value for value in values.values() if value is not None]
        return sum(float(value) for value in available) / len(available) if available else 0.0

    weighted_total = 0.0
    weight_sum = 0.0
    for key, weight in weights.items():
        value = values[key]
        if value is not None:
            weighted_total += float(value) * weight
            weight_sum += weight
    return weighted_total / weight_sum if weight_sum else 0.0


def _rate_score(wpm: float) -> float:
    """Score speaking rate with a tolerant comfort zone (120-180 WPM)."""
    if wpm <= 0:
        return 5.0
    if 120.0 <= wpm <= 155.0:
        return 10.0
    if 155.0 < wpm <= 185.0:
        return _clamp(10.0 - ((wpm - 155.0) / 30.0) * 2.5)
    if wpm > 185.0:
        return _clamp(7.5 - (wpm - 185.0) / 12.0)
    return _clamp(10.0 - (120.0 - wpm) / 8.0)


def _pause_score(
    pause_ratio: float,
    pause_count: int = 0,
    pauses_per_minute: float | None = None,
) -> float:
    """Score pauses by ratio, normalised by duration when possible.

    Raw ``pause_count`` is only a fallback for legacy reports; the primary
    signals are ``pause_ratio`` and ``pauses_per_minute`` so a 30-second answer
    and a 3-minute answer are not penalised differently for the same pacing.
    """
    pause_low, pause_high = OPTIMAL_RANGES["pause_ratio"]
    if pause_low <= pause_ratio <= pause_high:
        score = 10.0
    elif pause_ratio < pause_low:
        score = _clamp(10.0 - ((pause_low - pause_ratio) / pause_low) * 5.0)
    else:
        score = _clamp(10.0 - ((pause_ratio - pause_high) / 0.20) * 8.0)

    if pauses_per_minute is not None:
        ppr_low, ppr_high = OPTIMAL_RANGES["pauses_per_minute"]
        # Too many pauses per minute reads as choppy; too few combined with a
        # high silence ratio means unnaturally long gaps.
        if pauses_per_minute > ppr_high:
            score -= min((pauses_per_minute - ppr_high) * 0.15, 3.0)
        elif pauses_per_minute < ppr_low and pause_ratio > pause_high:
            score -= 0.5
    elif pause_count > 30:
        score -= min((pause_count - 30) * 0.1, 2.0)
    return _clamp(score)


def _compute_visual_score(
    face_detection_percent: float,
    eye_contact_percent: float,
    posture_stability_score: float,
    head_movement_score: float,
    face_frames: int = 0,
) -> Optional[float]:
    """Return a 0-10 visual score, or None when face data is too sparse."""
    if face_frames < MIN_FACE_FRAMES or face_detection_percent < MIN_FACE_DETECTION_PERCENT:
        return None
    eye_contact = _clamp(eye_contact_percent / 10.0)
    posture = _clamp(posture_stability_score)
    movement = _clamp(head_movement_score)
    base = 0.40 * eye_contact + 0.30 * posture + 0.30 * movement
    presence = _clamp(face_detection_percent / 100.0, 0.0, 1.0)
    return round(_clamp(base * presence), 2)


def _enrich_rate_metrics(
    text_metrics: Dict[str, Any], speech_metrics: Dict[str, Any]
) -> None:
    """Expose canonical effective/articulation WPM aliases exactly once.

    ``words_per_minute`` and ``speaking_rate_wpm`` are retained as legacy
    names, but the canonical fields make the distinction explicit for both the
    UI and the LLM so silence is never confused with slow articulation.
    """
    text_wpm = text_metrics.get("effective_wpm")
    if text_wpm is None:
        text_wpm = text_metrics.get("words_per_minute")
    if text_wpm is not None:
        text_metrics["effective_wpm"] = _number(text_wpm)

    if speech_metrics.get("effective_wpm") is None:
        speech_metrics["effective_wpm"] = _number(
            speech_metrics.get("words_per_minute")
        )
    if speech_metrics.get("articulation_wpm") is None:
        speech_metrics["articulation_wpm"] = _number(
            speech_metrics.get("speaking_rate_wpm")
        )

    if "pauses_per_minute" not in speech_metrics:
        duration = _number(speech_metrics.get("duration_seconds"))
        pause_count = _as_count(speech_metrics.get("pause_count"))
        if duration > 0:
            speech_metrics["pauses_per_minute"] = round(
                pause_count / max(duration / 60.0, 0.01), 2
            )


def build_scorecard(
    text_metrics: Dict[str, Any],
    speech_metrics: Dict[str, Any],
    visual_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """Combine text/speech/visual metrics into a weighted scorecard.

    Weights are Content 40% / Speech 30% / Visual 30% when visual analysis is
    available. If visual analysis is unavailable (no usable face frames or
    face_detection_percent < 10%) the weights dynamically re-normalise to
    Content 55% / Speech 45% so a meaningless zero never tanks the result.
    """
    text_metrics, speech_metrics = _normalize_filler_metrics(
        text_metrics, speech_metrics
    )
    visual_metrics = dict(visual_metrics or {})
    _enrich_rate_metrics(text_metrics, speech_metrics)

    # ---- Content (0-10); renormalise when a signal is genuinely unknown ----
    star = _number(text_metrics.get("star_score")) if text_metrics.get("star_score") is not None else None
    relevance = text_metrics.get("relevance_score")
    conciseness = text_metrics.get("conciseness_score")
    question_type = text_metrics.get("question_type") or text_metrics.get("answer_type")
    content_base = _content_base(
        star,
        _number(relevance) if relevance is not None else None,
        _number(conciseness) if conciseness is not None else None,
        str(question_type) if question_type else None,
    )
    filler_fpm = _number(text_metrics.get("filler_words_per_minute"))
    filler_penalty = min(filler_fpm / 12.0, 2.5)
    content_score = round(_clamp(content_base - filler_penalty), 2)

    # ---- Speech (0-10) ----
    # Clarity is the dominant signal; rate and pauses are secondary. Pacing is
    # judged on articulation WPM (active speaking time), never on effective WPM
    # (which includes silence) so long pauses are penalised only once, by the
    # pause score.
    clarity = (
        _number(speech_metrics.get("clarity_score"))
        if "clarity_score" in speech_metrics
        else 5.0
    )
    articulation_wpm = _number(
        speech_metrics.get("articulation_wpm")
        if speech_metrics.get("articulation_wpm") is not None
        else speech_metrics.get("speaking_rate_wpm")
    )
    effective_wpm = _number(
        speech_metrics.get("effective_wpm")
        if speech_metrics.get("effective_wpm") is not None
        else speech_metrics.get("words_per_minute")
    )
    rate_wpm = articulation_wpm if articulation_wpm > 0 else effective_wpm
    pause_ratio = _number(speech_metrics.get("pause_ratio"), 0.25)
    pause_count = _as_count(speech_metrics.get("pause_count"))
    pauses_per_minute = speech_metrics.get("pauses_per_minute")
    pauses_per_minute = (
        _number(pauses_per_minute) if pauses_per_minute is not None else None
    )
    rate_score = _rate_score(rate_wpm)
    pause_score = _pause_score(pause_ratio, pause_count, pauses_per_minute)
    speech_filler_penalty = min(filler_fpm / 15.0, 1.0)
    speech_score = round(
        _clamp(
            0.55 * clarity
            + 0.25 * rate_score
            + 0.20 * pause_score
            - speech_filler_penalty
        ),
        2,
    )

    # ---- Visual (0-10); unavailable when face tracking had too little data ----
    face_detection_percent = _number(visual_metrics.get("face_detection_percent"))
    face_frames = int(
        _number(visual_metrics.get("face_frames", visual_metrics.get("frames_analyzed", 0)))
    )
    visual_score = _compute_visual_score(
        face_detection_percent,
        _number(visual_metrics.get("eye_contact_percent")),
        _number(visual_metrics.get("posture_stability_score")),
        _number(visual_metrics.get("head_movement_score")),
        face_frames,
    )
    analysis_available = bool(visual_metrics.get("analysis_available", True))
    visual_available = (
        visual_score is not None
        and analysis_available
        and face_detection_percent >= MIN_FACE_DETECTION_PERCENT
    )

    if visual_available:
        weights = dict(_MODALITY_WEIGHTS_WITH_VISUAL)
        overall_raw = (
            weights["content"] * content_score
            + weights["speech"] * speech_score
            + weights["visual"] * float(visual_score)
        )
    else:
        weights = dict(_MODALITY_WEIGHTS_NO_VISUAL)
        visual_score = None
        overall_raw = (
            weights["content"] * content_score + weights["speech"] * speech_score
        )
    overall_score = round(_clamp(overall_raw), 2)

    return {
        "content_score": content_score,
        "speech_score": speech_score,
        "visual_score": visual_score,
        "overall_score": overall_score,
        "weights": weights,
        "visual_analysis_available": visual_available,
        "text_metrics": text_metrics,
        "speech_metrics": speech_metrics,
        "visual_metrics": visual_metrics,
    }


def _status(value: float, low: float, high: float) -> str:
    """Classify a metric as a strength or a weakness by its optimal range."""
    return "strength" if low <= value <= high else "weakness"


def _fmt(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}"


def _metric_facts(scorecard: Dict[str, Any]) -> List[Dict[str, str]]:
    """Build threshold-partitioned facts from the measured metrics.

    Each fact belongs to exactly one bucket. The feedback layer can therefore
    never praise and criticise the same metric.
    """
    text = scorecard.get("text_metrics") or {}
    speech = scorecard.get("speech_metrics") or {}
    visual = scorecard.get("visual_metrics") or {}
    question_type = str(
        text.get("question_type") or text.get("answer_type") or "general"
    ).lower()
    has_visual = scorecard.get("visual_score") is not None
    facts: List[Dict[str, str]] = []

    def add(
        fact_id: str,
        label: str,
        value_text: str,
        state: str,
        strength: str = "",
        weakness: str = "",
        tip: str = "",
    ) -> None:
        facts.append(
            {
                "id": fact_id,
                "label": label,
                "value_text": value_text,
                "status": state,
                "strength_phrase": strength,
                "weakness_phrase": weakness,
                "tip": tip,
            }
        )

    word_count = _as_count(text.get("word_count"))

    text_effective = _number(text.get("effective_wpm"))
    if text_effective <= 0:
        text_effective = _number(text.get("words_per_minute"))

    effective_wpm = _number(speech.get("effective_wpm"))
    if effective_wpm <= 0:
        effective_wpm = _number(speech.get("words_per_minute"))
    if effective_wpm <= 0:
        effective_wpm = text_effective

    articulation_wpm = _number(speech.get("articulation_wpm"))
    if articulation_wpm <= 0:
        articulation_wpm = _number(speech.get("speaking_rate_wpm"))

    has_effective = effective_wpm > 0
    has_articulation = articulation_wpm > 0
    # Legacy scorecards expose a single rate. Treat it as the conversational
    # (effective) pace and never judge the same number against two different
    # targets.
    if not has_effective and has_articulation:
        effective_wpm = articulation_wpm
        has_effective = True
        has_articulation = False

    if has_effective:
        high = OPTIMAL_RANGES["effective_wpm"][1]
        effective_range = _range_text("effective_wpm")
        state = _metric_status("effective_wpm", effective_wpm)
        value_text = f"{_fmt(effective_wpm)} WPM (target {effective_range})"
        if state == "strength":
            add(
                "speaking_rate",
                "Effective WPM",
                value_text,
                state,
                strength=(
                    f"You delivered {word_count} words at an effective pace of "
                    f"{_fmt(effective_wpm)} WPM, within the {effective_range} "
                    "conversational target."
                ),
            )
        else:
            if effective_wpm > high:
                tip = (
                    "Slow down the overall pace and add brief pauses so your "
                    f"effective rate stays within {effective_range}."
                )
                weakness = (
                    f"Your effective pace was {_fmt(effective_wpm)} WPM, above "
                    f"the {effective_range} conversational target."
                )
            else:
                tip = (
                    f"Aim for the {effective_range} conversational target by "
                    "grouping ideas into short, complete sentences."
                )
                weakness = (
                    f"Your effective pace was {_fmt(effective_wpm)} WPM, below "
                    f"the {effective_range} conversational target."
                )
            add(
                "speaking_rate",
                "Effective WPM",
                value_text,
                state,
                weakness=weakness,
                tip=tip,
            )

    if has_articulation:
        high = OPTIMAL_RANGES["articulation_wpm"][1]
        articulation_range = _range_text("articulation_wpm")
        state = _metric_status("articulation_wpm", articulation_wpm)
        value_text = (
            f"{_fmt(articulation_wpm)} WPM (target {articulation_range})"
        )
        if state == "strength":
            add(
                "articulation_wpm",
                "Articulation WPM",
                value_text,
                state,
                strength=(
                    f"Your articulation rate of {_fmt(articulation_wpm)} WPM "
                    f"fits the {articulation_range} active-speech range."
                ),
            )
        else:
            if articulation_wpm > high:
                tip = (
                    "Slow down your active speech toward the "
                    f"{articulation_range} range by pausing at phrase "
                    "boundaries instead of rushing."
                )
                weakness = (
                    f"Your articulation rate was {_fmt(articulation_wpm)} WPM, "
                    f"above the {articulation_range} active-speech target."
                )
            else:
                tip = (
                    f"Aim for {articulation_range} during active speech by "
                    "linking words smoothly and reducing long hesitations."
                )
                weakness = (
                    f"Your articulation rate was {_fmt(articulation_wpm)} WPM, "
                    f"below the {articulation_range} active-speech target."
                )
            add(
                "articulation_wpm",
                "Articulation WPM",
                value_text,
                state,
                weakness=weakness,
                tip=tip,
            )

    if not has_effective and word_count > 0:
        add(
            "word_count",
            "Word count",
            f"{word_count} words",
            "strength",
            strength=f"You delivered {word_count} words in your answer.",
        )

    filler_count = _as_count(text.get("filler_word_count"))
    filler_fpm = _number(text.get("filler_words_per_minute"))
    filler_range = _range_text("filler_words_per_minute")
    filler_state = _metric_status("filler_words_per_minute", filler_fpm)
    if filler_state == "strength":
        add(
            "filler",
            "Filler words",
            f"{filler_count} total ({_fmt(filler_fpm)}/min)",
            filler_state,
            strength=(
                f"Only {filler_count} filler words were detected "
                f"({_fmt(filler_fpm)} per minute), within the {filler_range} target."
            ),
        )
    else:
        add(
            "filler",
            "Filler words",
            f"{filler_count} total ({_fmt(filler_fpm)}/min)",
            filler_state,
            weakness=(
                f"{filler_count} filler words were detected "
                f"({_fmt(filler_fpm)} per minute), outside the {filler_range} "
                "target."
            ),
            tip=(
                "Replace fillers with a brief silent beat, then re-check the "
                "filler count on your next run."
            ),
        )

    if "pause_ratio" in speech:
        pause_ratio = _number(speech.get("pause_ratio"))
        pause_count = _as_count(speech.get("pause_count"))
        raw_ppr = speech.get("pauses_per_minute")
        ppr = _number(raw_ppr) if raw_ppr is not None else None
        ratio_state = _metric_status("pause_ratio", pause_ratio)
        ppr_state = (
            _metric_status("pauses_per_minute", ppr)
            if ppr is not None
            else "strength"
        )
        pause_state = (
            "strength"
            if ratio_state == "strength" and ppr_state == "strength"
            else "weakness"
        )
        pause_range = _range_text("pause_ratio")
        ppr_range = _range_text("pauses_per_minute")
        pause_pct = _fmt(pause_ratio * 100, 0)
        value_text = f"{pause_pct}% ({pause_count})"
        if ppr is not None:
            value_text = f"{pause_pct}% ({pause_count}, {_fmt(ppr)}/min)"
        if pause_state == "strength":
            add(
                "pause",
                "Pauses",
                value_text,
                pause_state,
                strength=(
                    f"Pauses were well controlled: {pause_count} deliberate "
                    f"pauses covering {pause_pct}% of the answer, within the "
                    f"{pause_range} comfort zone."
                ),
            )
        else:
            reasons: List[str] = []
            if ratio_state == "weakness":
                ratio_low = OPTIMAL_RANGES["pause_ratio"][0]
                if pause_ratio < ratio_low:
                    reasons.append(
                        f"pauses covered only {pause_pct}% of the answer, below "
                        f"the {pause_range} comfort zone"
                    )
                else:
                    reasons.append(
                        f"pauses covered {pause_pct}% of the answer, above the "
                        f"{pause_range} comfort zone"
                    )
            if ppr_state == "weakness" and ppr is not None:
                ppr_low = OPTIMAL_RANGES["pauses_per_minute"][0]
                if ppr < ppr_low:
                    reasons.append(
                        f"only {_fmt(ppr)} pauses per minute, below the "
                        f"{ppr_range} range"
                    )
                else:
                    reasons.append(
                        f"{_fmt(ppr)} pauses per minute, above the {ppr_range} "
                        "range (choppy pacing)"
                    )
            add(
                "pause",
                "Pauses",
                value_text,
                pause_state,
                weakness=(
                    "Pauses were not optimally paced: "
                    + "; ".join(reasons)
                    + "."
                ),
                tip=(
                    "Use short, deliberate pauses at sentence boundaries so "
                    f"pauses cover {pause_range} of the answer at roughly "
                    f"{ppr_range}, instead of long gaps or rushed clusters."
                ),
            )

    if "clarity_score" in speech:
        clarity = _number(speech.get("clarity_score"))
        clarity_range = _range_text("clarity_score")
        clarity_state = _metric_status("clarity_score", clarity)
        if clarity_state == "strength":
            add(
                "clarity",
                "Clarity",
                f"{_fmt(clarity)}/10",
                clarity_state,
                strength=(
                    f"Your delivery was clear and easy to follow "
                    f"(clarity {_fmt(clarity)}/10, within the {clarity_range} "
                    "target)."
                ),
            )
        else:
            add(
                "clarity",
                "Clarity",
                f"{_fmt(clarity)}/10",
                clarity_state,
                weakness=(
                    f"Clarity scored {_fmt(clarity)}/10, outside the "
                    f"{clarity_range} target; some words and sentence endings "
                    "were hard to follow."
                ),
                tip=(
                    "Finish each sentence fully and practise the answer aloud to "
                    "raise clarity."
                ),
            )

    if "pitch_std_hz" in speech:
        pitch_std = _number(speech.get("pitch_std_hz"))
        pitch_range = _range_text("pitch_std_hz")
        pitch_state = _metric_status("pitch_std_hz", pitch_std)
        if pitch_state == "strength":
            add(
                "pitch",
                "Pitch variation",
                f"{_fmt(pitch_std)} Hz",
                pitch_state,
                strength=(
                    f"Good vocal variety (pitch variation {_fmt(pitch_std)} Hz, "
                    f"within the {pitch_range} range)."
                ),
            )
        else:
            add(
                "pitch",
                "Pitch variation",
                f"{_fmt(pitch_std)} Hz",
                pitch_state,
                weakness=(
                    f"Pitch variation was {_fmt(pitch_std)} Hz, outside the "
                    f"{pitch_range} range that keeps speech expressive."
                ),
                tip=(
                    "Vary your intonation on key words so the answer does not "
                    "sound monotone."
                ),
            )

    star = text.get("star_score")
    if star is not None:
        star_value = _number(star)
        star_state = _metric_status("star_score", star_value)
        if question_type == "introduction":
            label = "Pitch structure"
            strength = (
                "The pitch covered your background, skills and value proposition "
                f"clearly (structure {_fmt(star_value)}/10)."
            )
            weakness = (
                f"The pitch structure scored {_fmt(star_value)}/10; add a clear "
                "background, skills, value and closing."
            )
            tip = (
                "Structure the pitch as background -> key skills -> value to the "
                "role -> a short closing."
            )
        elif question_type in {"behavioral", "situational"}:
            label = "STAR structure"
            strength = f"Clear STAR structure ({_fmt(star_value)}/10)."
            weakness = (
                f"STAR structure scored {_fmt(star_value)}/10; make the Situation, "
                "Task, Action and Result explicit."
            )
            tip = (
                "Rebuild the answer as Situation -> Task -> Action -> Result, "
                "ending with a quantified result."
            )
        elif question_type == "technical":
            label = "Technical reasoning"
            strength = (
                f"The explanation was logically structured and accurate "
                f"({_fmt(star_value)}/10)."
            )
            weakness = (
                f"Technical reasoning scored {_fmt(star_value)}/10; state the "
                "problem, walk through the approach and name the trade-offs."
            )
            tip = (
                "State the concept, walk through your approach step by step, "
                "name one trade-off, then conclude."
            )
        else:
            label = "Answer structure"
            strength = f"The answer was logically structured ({_fmt(star_value)}/10)."
            weakness = (
                f"Answer structure scored {_fmt(star_value)}/10; add a clear "
                "opening, supporting points and a conclusion."
            )
            tip = (
                "Signpost the answer with a short opening, two supporting points "
                "and a conclusion."
            )
        add(
            "star",
            label,
            f"{_fmt(star_value)}/10",
            star_state,
            strength=strength if star_state == "strength" else "",
            weakness=weakness if star_state == "weakness" else "",
            tip=tip if star_state == "weakness" else "",
        )

    relevance = text.get("relevance_score")
    if relevance is not None:
        relevance_value = _number(relevance)
        relevance_state = _metric_status("relevance_score", relevance_value)
        if question_type == "introduction":
            strength = (
                "The pitch was well targeted to the role and your background "
                f"(relevance {_fmt(relevance_value)}/10)."
            )
            weakness = (
                f"Relevance to the role scored {_fmt(relevance_value)}/10; connect "
                "your examples more directly to the target job."
            )
            tip = "Tie each skill or story to a requirement in the target role."
        else:
            strength = (
                f"The answer directly addressed the question "
                f"(relevance {_fmt(relevance_value)}/10)."
            )
            weakness = (
                f"Relevance scored {_fmt(relevance_value)}/10; answer the actual "
                "question more directly."
            )
            tip = "Restate the question in one line, then answer it directly."
        add(
            "relevance",
            "Relevance",
            f"{_fmt(relevance_value)}/10",
            relevance_state,
            strength=strength if relevance_state == "strength" else "",
            weakness=weakness if relevance_state == "weakness" else "",
            tip=tip if relevance_state == "weakness" else "",
        )

    conciseness = text.get("conciseness_score")
    if conciseness is not None:
        conciseness_value = _number(conciseness)
        conciseness_state = _metric_status("conciseness_score", conciseness_value)
        if conciseness_state == "strength":
            add(
                "conciseness",
                "Conciseness",
                f"{_fmt(conciseness_value)}/10",
                conciseness_state,
                strength=(
                    f"The answer was focused and concise "
                    f"({_fmt(conciseness_value)}/10)."
                ),
            )
        else:
            add(
                "conciseness",
                "Conciseness",
                f"{_fmt(conciseness_value)}/10",
                conciseness_state,
                weakness=(
                    f"Conciseness scored {_fmt(conciseness_value)}/10; trim "
                    "background detail and keep only what answers the question."
                ),
                tip=(
                    "Cut the answer to one clear opening, two supporting points "
                    "and one result."
                ),
            )

    if has_visual and "eye_contact_percent" in visual:
        eye_contact = _number(visual.get("eye_contact_percent"))
        eye_state = _metric_status("eye_contact_percent", eye_contact)
        if eye_state == "strength":
            add(
                "eye_contact",
                "Eye contact",
                f"{eye_contact:.0f}%",
                eye_state,
                strength=(
                    f"Eye contact was detected for {eye_contact:.0f}% of "
                    "analysed frames."
                ),
            )
        else:
            add(
                "eye_contact",
                "Eye contact",
                f"{eye_contact:.0f}%",
                eye_state,
                weakness=(
                    f"Eye contact was detected for only {eye_contact:.0f}% of "
                    "analysed frames."
                ),
                tip=(
                    "Place the camera at eye level and practise holding your gaze "
                    "on the lens."
                ),
            )

    if has_visual and "posture_stability_score" in visual:
        posture = _number(visual.get("posture_stability_score"))
        posture_state = _metric_status("posture_stability_score", posture)
        if posture_state == "strength":
            add(
                "posture",
                "Posture stability",
                f"{_fmt(posture)}/10",
                posture_state,
                strength=f"Posture was stable ({_fmt(posture)}/10).",
            )
        else:
            add(
                "posture",
                "Posture stability",
                f"{_fmt(posture)}/10",
                posture_state,
                weakness=f"Posture stability scored {_fmt(posture)}/10.",
                tip="Keep your shoulders relaxed and your torso stable.",
            )

    if has_visual and "head_movement_score" in visual:
        head = _number(visual.get("head_movement_score"))
        head_state = _metric_status("head_movement_score", head)
        if head_state == "strength":
            add(
                "head_movement",
                "Head movement",
                f"{_fmt(head)}/10",
                head_state,
                strength=f"Head movement was stable ({_fmt(head)}/10).",
            )
        else:
            add(
                "head_movement",
                "Head movement",
                f"{_fmt(head)}/10",
                head_state,
                weakness=f"Head movement stability scored {_fmt(head)}/10.",
                tip="Reduce fidgeting and keep your head level toward the camera.",
            )

    if has_visual and "face_detection_percent" in visual:
        face = _number(visual.get("face_detection_percent"))
        face_state = _metric_status("face_detection_percent", face)
        if face_state == "strength":
            add(
                "face_detection",
                "Face visibility",
                f"{face:.0f}%",
                face_state,
                strength=f"Your face was consistently visible ({face:.0f}% of frames).",
            )
        else:
            add(
                "face_detection",
                "Face visibility",
                f"{face:.0f}%",
                face_state,
                weakness=(
                    f"Your face was visible in only {face:.0f}% of frames; keep "
                    "the camera framing steady."
                ),
                tip="Record in even lighting with your face fully in frame.",
            )

    if not has_visual:
        add(
            "face_detection",
            "Visual analysis",
            "unavailable",
            "weakness",
            weakness=(
                "Face tracking had too little data, so no visual score was "
                "calculated."
            ),
            tip=(
                "Record in even lighting with your face fully in frame to enable "
                "visual feedback."
            ),
        )

    return facts


def _sorted_facts(
    facts: List[Dict[str, str]], status: str, order: List[str]
) -> List[Dict[str, str]]:
    items = [fact for fact in facts if fact["status"] == status]
    items.sort(
        key=lambda fact: order.index(fact["id"]) if fact["id"] in order else len(order)
    )
    return items


def _metric_ids_in_text(text: str) -> Set[str]:
    text = text or ""
    ids = {
        metric_id
        for metric_id, pattern in _METRIC_PATTERNS.items()
        if pattern.search(text)
    }
    # The generic rate pattern also matches "WPM", so disambiguate the two rate
    # metrics by which wording the sentence explicitly uses.
    explicit_articulation = bool(
        re.search(r"\barticulation\b", text, re.IGNORECASE)
    )
    explicit_effective = bool(
        re.search(r"\beffective\b|\bconversational\b", text, re.IGNORECASE)
    )
    if explicit_articulation and not explicit_effective:
        ids.discard("speaking_rate")
        ids.add("articulation_wpm")
    elif explicit_effective and not explicit_articulation:
        ids.discard("articulation_wpm")
        ids.add("speaking_rate")
    return ids


def _filter_partitioned_items(
    value: Any, allowed: Set[str], forbidden: Set[str]
) -> List[str]:
    """Drop any LLM sentence that crosses the strength/weakness partition."""
    if not isinstance(value, list):
        return []
    cleaned: List[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            continue
        ids = _metric_ids_in_text(item)
        if ids & forbidden:
            continue
        if ids and not (ids & allowed):
            continue
        cleaned.append(item.strip())
    return cleaned


def _top_up(items: List[str], fallback: List[str], limit: int = 3) -> List[str]:
    result = list(items)
    for item in fallback:
        if len(result) >= limit:
            break
        if item not in result:
            result.append(item)
    return result[:limit] or fallback[:limit]


def _fallback_review(scorecard: Dict[str, Any]) -> Dict[str, List[str]]:
    """Deterministic review derived from the measured, partitioned metrics."""
    facts = _metric_facts(scorecard)
    strength_facts = _sorted_facts(facts, "strength", _FACT_STRENGTH_ORDER)
    weakness_facts = _sorted_facts(facts, "weakness", _FACT_WEAKNESS_ORDER)

    strengths = [fact["strength_phrase"] for fact in strength_facts if fact["strength_phrase"]][:3]
    weaknesses = [fact["weakness_phrase"] for fact in weakness_facts if fact["weakness_phrase"]][:3]
    tips = [fact["tip"] for fact in weakness_facts if fact["tip"]][:3]

    if not strengths:
        strengths = [
            "You completed a full practice answer; the measured signals are ready "
            "to review."
        ]
    if not weaknesses:
        weaknesses = ["No major metric-level weaknesses were detected in this run."]
    if not tips:
        tips = [
            "Re-run with a different interview question to check whether these "
            "strengths hold."
        ]
    return {"strengths": strengths, "weaknesses": weaknesses, "improvement_tips": tips}


async def analyze_report_with_llm(scorecard: Dict[str, Any]) -> Dict[str, Any]:
    """Generate strengths, weaknesses, and improvement tips from partitioned metrics."""
    facts = _metric_facts(scorecard)
    strength_facts = _sorted_facts(facts, "strength", _FACT_STRENGTH_ORDER)
    weakness_facts = _sorted_facts(facts, "weakness", _FACT_WEAKNESS_ORDER)
    strength_ids = {fact["id"] for fact in strength_facts}
    weakness_ids = {fact["id"] for fact in weakness_facts}

    text_metrics = scorecard.get("text_metrics") or {}
    question_type = str(
        text_metrics.get("question_type")
        or text_metrics.get("answer_type")
        or "general"
    ).lower()

    strength_metrics = (
        "\n".join(
            f"- {fact['label']}: {fact['value_text']} (optimal)"
            for fact in strength_facts
        )
        or "(none measured)"
    )
    weakness_metrics = (
        "\n".join(
            f"- {fact['label']}: {fact['value_text']} (outside optimal)"
            for fact in weakness_facts
        )
        or "(none measured)"
    )

    if not settings.has_llm():
        return {**_fallback_review(scorecard), "scoring_mode": "heuristic"}

    try:
        review_messages = [
            {"role": "system", "content": "You return only valid JSON."},
            {
                "role": "user",
                "content": SCORE_REVIEW_PROMPT.format(
                    question_type=question_type,
                    strength_metrics=strength_metrics,
                    weakness_metrics=weakness_metrics,
                    **_prompt_range_values(),
                ),
            },
        ]
        tips_messages = [
            {"role": "system", "content": "You return only valid JSON."},
            {
                "role": "user",
                "content": SCORE_TIPS_PROMPT.format(
                    question_type=question_type,
                    strength_metrics=strength_metrics,
                    weakness_metrics=weakness_metrics,
                    **_prompt_range_values(),
                ),
            },
        ]
        contents = await parallel_chat_completions(
            [review_messages, tips_messages], temperature=0.3
        )
        data, tips_data = await asyncio.gather(
            extract_faithful_json(contents[0]),
            extract_faithful_json(contents[1]),
        )
        data = data if isinstance(data, dict) else {}
        tips_data = tips_data if isinstance(tips_data, dict) else {}
        fallback = _fallback_review(scorecard)

        strengths = _filter_partitioned_items(
            data.get("strengths"), strength_ids, weakness_ids
        )
        weaknesses = _filter_partitioned_items(
            data.get("weaknesses"), weakness_ids, strength_ids
        )
        tips = _filter_partitioned_items(
            tips_data.get("improvement_tips"), weakness_ids, strength_ids
        )
        return {
            "strengths": _top_up(strengths, fallback["strengths"]),
            "weaknesses": _top_up(weaknesses, fallback["weaknesses"]),
            "improvement_tips": _top_up(tips, fallback["improvement_tips"]),
            "scoring_mode": "llm",
        }
    except Exception as exc:  # pragma: no cover
        logger.warning("LLM review failed (%s); using metric-based fallback.", exc)
        return {**_fallback_review(scorecard), "scoring_mode": "heuristic"}
