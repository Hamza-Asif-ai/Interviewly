"""Pydantic schemas for request/response validation and strict scorecards."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


class PrepGenerateRequest(BaseModel):
    """Request body for generating a prep guide."""

    job_description: str = Field(..., min_length=1)
    company_overview: str = Field(default="")


class Question(BaseModel):
    """A single interview question with its STAR-format model answer."""

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class PrepGuide(BaseModel):
    """Generated preparation guide."""

    technical_questions: List[Question]
    behavioral_questions: List[Question]
    positioning_tips: List[str]
    skill_gaps: List[str]


class GeneratedPrepGuide(BaseModel):
    """Strict shape enforced on LLM-generated guides."""

    technical_questions: List[Question] = Field(min_length=5, max_length=5)
    behavioral_questions: List[Question] = Field(min_length=3, max_length=3)
    positioning_tips: List[str] = Field(min_length=5, max_length=5)
    skill_gaps: List[str] = Field(min_length=5, max_length=5)


class PrepGuideResponse(BaseModel):
    """Response payload for a prep guide."""

    id: int
    cv_filename: str
    job_description: str
    company_overview: str
    guide: PrepGuide
    created_at: Optional[str] = None
    access_token: Optional[str] = None


class PracticeUploadResponse(BaseModel):
    """Response after a practice video is analyzed."""

    report_id: int
    video_id: int
    duration_seconds: float
    transcript: str
    scorecard: Dict[str, Any]
    access_token: Optional[str] = None


class FillerWordCounts(BaseModel):
    """Counts of detected filler words."""

    model_config = ConfigDict(extra="forbid")

    um: int = 0
    uh: int = 0
    erm: int = 0
    hmm: int = 0
    like: int = 0
    basically: int = 0
    literally: int = 0
    actually: int = 0
    you_know: int = 0
    matlab: int = 0
    yaani: int = 0


class TextMetrics(BaseModel):
    """Metrics from transcript text analysis.

    ``star_score`` is a generic structure score. Its meaning changes with
    ``question_type``: STAR for behavioural/situational answers, pitch
    structure for introductions, conceptual reasoning for technical answers and
    logical flow for general answers.
    """

    model_config = ConfigDict(extra="ignore")

    word_count: int = Field(default=0, ge=0)
    words_per_minute: float = Field(default=0.0, ge=0)
    effective_wpm: float = Field(default=0.0, ge=0)
    filler_word_count: int = Field(default=0, ge=0)
    filler_word_counts: FillerWordCounts = Field(default_factory=FillerWordCounts)
    filler_words_per_minute: float = Field(default=0.0, ge=0)
    conciseness_score: Optional[float] = Field(default=None, ge=0, le=10)
    star_score: float = Field(default=0.0, ge=0, le=10)
    relevance_score: Optional[float] = Field(default=None, ge=0, le=10)
    question_type: str = "general_unstructured"
    scoring_mode: str = "heuristic"
    repetition_ratio: float = Field(default=0.0, ge=0, le=1)
    unique_word_ratio: float = Field(default=1.0, ge=0, le=1)


class SpeechMetrics(BaseModel):
    """Metrics from audio signal analysis.

    ``effective_wpm`` = total words / total duration. ``articulation_wpm`` =
    total words / active speaking time. They are deliberately separate so
    silence is never confused with slow articulation.
    """

    model_config = ConfigDict(extra="ignore")

    speaking_rate_wpm: float = Field(default=0.0, ge=0)
    articulation_wpm: float = Field(default=0.0, ge=0)
    effective_wpm: float = Field(default=0.0, ge=0)
    words_per_minute: float = Field(default=0.0, ge=0)
    pause_ratio: float = Field(default=0.0, ge=0, le=1)
    pause_count: int = Field(default=0, ge=0)
    pauses_per_minute: float = Field(default=0.0, ge=0)
    pitch_mean_hz: float = Field(default=0.0, ge=0)
    pitch_std_hz: float = Field(default=0.0, ge=0)
    energy_variance: float = Field(default=0.0, ge=0)
    clarity_score: float = Field(default=0.0, ge=0, le=10)
    asr_confidence: float = Field(default=0.0, ge=0, le=1)
    duration_seconds: float = Field(default=0.0, ge=0)


class VisualMetrics(BaseModel):
    """Metrics from video frame analysis."""

    model_config = ConfigDict(extra="ignore")

    face_detection_percent: float = Field(default=0.0, ge=0, le=100)
    eye_contact_percent: float = Field(default=0.0, ge=0, le=100)
    posture_stability_score: float = Field(default=0.0, ge=0, le=10)
    head_movement_score: float = Field(default=0.0, ge=0, le=10)
    frames_analyzed: int = Field(default=0, ge=0)
    face_frames: int = Field(default=0, ge=0)
    sampled_fps: float = Field(default=0.0, ge=0)
    duration_seconds: float = Field(default=0.0, ge=0)
    analysis_available: bool = False


class Feedback(BaseModel):
    """Deterministic, non-contradictory qualitative feedback."""

    model_config = ConfigDict(extra="ignore")

    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    improvement_tips: List[str] = Field(default_factory=list)
    scoring_mode: str = "heuristic"


class ScoreBreakdown(BaseModel):
    """Strict typed scorecard returned by the practice evaluation pipeline."""

    model_config = ConfigDict(extra="ignore")

    content_score: float = Field(default=0.0, ge=0, le=10)
    speech_score: float = Field(default=0.0, ge=0, le=10)
    visual_score: Optional[float] = Field(default=None, ge=0, le=10)
    overall_score: float = Field(default=0.0, ge=0, le=10)
    weights: Dict[str, float] = Field(default_factory=dict)
    visual_analysis_available: bool = False
    text_metrics: TextMetrics = Field(default_factory=TextMetrics)
    speech_metrics: SpeechMetrics = Field(default_factory=SpeechMetrics)
    visual_metrics: VisualMetrics = Field(default_factory=VisualMetrics)


class AnalysisReportResponse(BaseModel):
    """Full diagnostic scorecard for a practice session."""

    id: int
    video_id: int
    transcript: str
    content_score: float
    speech_score: float
    visual_score: Optional[float]
    overall_score: float
    text_metrics: TextMetrics
    speech_metrics: SpeechMetrics
    visual_metrics: VisualMetrics
    strengths: List[str]
    weaknesses: List[str]
    improvement_tips: List[str]


# --------------------------------------------------------------------------- #
#  Metric display specification (single source of truth for the UI table)
# --------------------------------------------------------------------------- #
# Each entry is (data_key, display_label, kind). ``kind`` controls how the value
# is cast/serialized: int, float, bool or str. The category is implied by the
# list a key belongs to, so a metric can never be rendered under the wrong
# heading and each key appears at most once per category.
MetricField = Tuple[str, str, str]

TEXT_METRIC_SPEC: List[MetricField] = [
    ("word_count", "Word Count", "int"),
    ("filler_word_count", "Filler Word Count", "int"),
    ("filler_word_counts", "Filler Word Counts", "dict"),
    ("filler_words_per_minute", "Filler Words Per Minute", "float"),
    ("star_score", "Structure Score", "float"),
    ("relevance_score", "Relevance Score", "float"),
    ("conciseness_score", "Conciseness Score", "float"),
    ("question_type", "Question Type", "str"),
    ("repetition_ratio", "Repetition Ratio", "float"),
    ("unique_word_ratio", "Unique Word Ratio", "float"),
    ("scoring_mode", "Scoring Mode", "str"),
]

SPEECH_METRIC_SPEC: List[MetricField] = [
    ("effective_wpm", "Effective WPM", "float"),
    ("articulation_wpm", "Articulation WPM", "float"),
    ("pause_count", "Pause Count", "int"),
    ("pauses_per_minute", "Pauses Per Minute", "float"),
    ("pause_ratio", "Pause Ratio", "float"),
    ("pitch_mean_hz", "Pitch Mean (Hz)", "float"),
    ("pitch_std_hz", "Pitch Variation (Hz)", "float"),
    ("energy_variance", "Energy Variance", "float"),
    ("clarity_score", "Clarity Score", "float"),
    ("asr_confidence", "ASR Confidence", "float"),
    ("duration_seconds", "Duration (s)", "float"),
]

VISUAL_METRIC_SPEC: List[MetricField] = [
    ("face_detection_percent", "Face Detection Percent", "float"),
    ("eye_contact_percent", "Eye Contact Percent", "float"),
    ("posture_stability_score", "Posture Stability Score", "float"),
    ("head_movement_score", "Head Movement Score", "float"),
    ("face_frames", "Face Frames", "int"),
    ("frames_analyzed", "Frames Analyzed", "int"),
    ("sampled_fps", "Sampled FPS", "float"),
    ("duration_seconds", "Duration (s)", "float"),
    ("analysis_available", "Analysis Available", "bool"),
]

# Legacy aliases that must never be rendered twice. When the canonical key is
# present, the alias is skipped; otherwise the alias is shown under the
# canonical label so historical reports still display correctly.
SPEECH_LEGACY_ALIASES: Dict[str, str] = {
    "speaking_rate_wpm": "articulation_wpm",
    "words_per_minute": "effective_wpm",
}

_DICT_LABELS = {
    "filler_word_counts": "Filler Word Counts",
}


def validate_scorecard(scorecard: Dict[str, Any]) -> ScoreBreakdown:
    """Validate a raw scorecard dict against the strict typed schema.

    Raises ``pydantic.ValidationError`` when a metric has the wrong type or is
    outside its valid range. Missing optional values are filled with defaults.
    """
    return ScoreBreakdown.model_validate(scorecard or {})