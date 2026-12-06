"""Text analysis of interview transcripts: filler words, WPM, STAR, relevance."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Tuple

from .llm import achat_completion, extract_faithful_json

logger = logging.getLogger(__name__)

FILLER_WORDS: Dict[str, int] = {
    "um": 0,
    "uh": 0,
    "erm": 0,
    "hmm": 0,
    "like": 0,
    "basically": 0,
    "literally": 0,
    "actually": 0,
    "you_know": 0,
    "matlab": 0,
    "yaani": 0,
}

_PLAIN_FILLER_RE = re.compile(
    r"(?<!\w)(?:um|uh|erm|hmm|basically|literally|actually|matlab|yaani|"
    r"مطلب|یعنی|you[\s_-]+know)(?!\w)",
    re.IGNORECASE,
)
_LIKE_FILLER_RE = re.compile(
    r"(?:^|(?<=[.!?])\s+|(?<=,)\s+)like\b(?=[,!?]|\s+(?:I mean|you know|I guess))",
    re.IGNORECASE,
)

_RUBRIC_BEHAVIORAL = """- star_score: Does the response naturally follow Situation → Task → Action → Result?
  Apply the full STAR rubric here because this is a behavioural/situational question.
  Give 0 for incoherent answers; 10 for perfectly structured STAR stories.
- relevance_score: How directly does the answer address the question?
  Give 10 for a directly relevant answer; 0 for an irrelevant one.
- conciseness_score: Is the answer within a 60-150 second speaking window?
  Reward focused, tight answers. Penalise rambling. 60-120s = 8-10; <30s or >180s = 3-4."""

_RUBRIC_INTRODUCTION = """- star_score: IMPORTANT: this is a self-introduction / pitch / video resume,
  NOT a behavioural question. Do NOT require STAR and do NOT penalise a missing
  Situation-Task-Action-Result. Instead score the PITCH STRUCTURE on:
  1) clear self-introduction and relevant background/education,
  2) key skills and achievements,
  3) a specific value proposition (what the candidate offers the role),
  4) a clear closing or call-to-action.
  8-10 = all four elements present and coherent; 5-7 = most elements present;
  0-4 = rambling, no clear background/skills/value/close.
- relevance_score: How well does the pitch position the candidate for the
  target role or interview? When no question was asked, do NOT punish the
  candidate for not answering one; judge fit and coherence with their background.
- conciseness_score: Is the pitch focused and within roughly 45-120 seconds?
  Reward a tight narrative; penalise rambling. 45-90s = 8-10; <20s or >150s = 3-4."""

_RUBRIC_GENERAL = """- star_score: Score the answer's STRUCTURE/logical flow, not just STAR.
  Use STAR only when the question is behavioural/situational; for technical or
  general questions, reward a clear, well-organised answer and do NOT penalise
  a missing STAR structure.
- relevance_score: How directly does the answer address the question?
  Give 10 for a directly relevant answer; 0 for an irrelevant one.
- conciseness_score: Is the answer focused and appropriately long?
  Reward tight answers. 60-120s = 8-10; <30s or >180s = 3-4."""

_TEXT_REVIEW_PROMPT_TEMPLATE = """You are an interview coach scoring a candidate's transcribed answer.
QUESTION TYPE: {question_type}
{rubric}

Return ONLY valid JSON with exactly this shape (no commentary):
{{
  "star_score": <float 0-10>,
  "relevance_score": <float 0-10>,
  "conciseness_score": <float 0-10>
}}
Use the rubric for the stated question type. Do not invent facts that are not
in the transcript."""


def _build_text_review_prompt(question_type: str) -> str:
    """Return the system prompt for the detected question type."""
    rubrics = {
        "behavioral": _RUBRIC_BEHAVIORAL,
        "introduction": _RUBRIC_INTRODUCTION,
        "general": _RUBRIC_GENERAL,
    }
    return _TEXT_REVIEW_PROMPT_TEMPLATE.format(
        question_type=question_type,
        rubric=rubrics.get(question_type, _RUBRIC_GENERAL),
    )


_INTRO_PATTERNS = (
    r"\btell me about (?:yourself|you)\b",
    r"\bintroduce yourself\b",
    r"\bself[- ]introduction\b",
    r"\babout yourself\b",
    r"\bwalk me through (?:your|the) (?:resume|cv|background)\b",
    r"\bvideo resume\b",
    r"\belevator pitch\b",
    r"\b(?:pitch|introduce) yourself\b",
    r"\bdescribe yourself\b",
    r"\bwhy should we hire you\b",
    r"\bwhat can you bring\b",
)

_BEHAVIORAL_PATTERNS = (
    r"\btell me about a time\b",
    r"\bdescribe a time\b",
    r"\bgive me an example\b",
    r"\bprovide an example\b",
    r"\bsituation\b",
    r"\bconflict\b",
    r"\bdisagreement\b",
    r"\bchalleng(?:e|ing)\b",
    r"\bdifficult\b",
    r"\bteamwork\b",
    r"\bleadership\b",
    r"\bfailure\b",
    r"\baccomplishment\b",
    r"\bdeadline\b",
    r"\bhandle(?:d)? (?:a|the|this)\b",
)

_PITCH_ELEMENT_PATTERNS = {
    "background": re.compile(
        r"\b(?:i am|i'm|my name|graduat|degree|university|college|studied|"
        r"education|background|certified)\b",
        re.IGNORECASE,
    ),
    "skills": re.compile(
        r"\b(?:skills?|experience|intern|worked|built|develop|proficien|"
        r"analytical|python|sql|excel|finance|marketing|leadership)\b",
        re.IGNORECASE,
    ),
    "value": re.compile(
        r"\b(?:value|contribute|bring|offer|passionate|motivated|strength|"
        r"unique|deliver)\b",
        re.IGNORECASE,
    ),
    "close": re.compile(
        r"\b(?:thank you|look forward|excited|opportunity|join|hired|hire|"
        r"role|team|career|goal)\b",
        re.IGNORECASE,
    ),
}


def classify_question(question_prompt: str | None) -> str:
    """Classify the prompt as 'behavioral', 'introduction', or 'general'.

    A missing prompt means the candidate recorded a free-form pitch/video
    resume, so it is treated as an introduction rather than a failed STAR
    answer.
    """
    prompt = (question_prompt or "").strip().lower()
    if not prompt:
        return "introduction"
    if any(re.search(pattern, prompt) for pattern in _INTRO_PATTERNS):
        return "introduction"
    if any(re.search(pattern, prompt) for pattern in _BEHAVIORAL_PATTERNS):
        return "behavioral"
    return "general"



def _count_filler_words(text: str) -> Tuple[int, Dict[str, int]]:
    """Count fillers with word boundaries, one key for all 'you know' variants.

    'like' only counts as a discourse marker (sentence/comma-initial, or
    followed by 'I mean'/'you know'), not as the verb in 'I like Python'.
    """
    normalized = re.sub(r"you[\s_-]+know", "you_know", text, flags=re.IGNORECASE)
    normalized = re.sub(r"یعنی(?:\s+کہ)?", "yaani", normalized)
    normalized = re.sub(r"مطلب(?:\s+کی)?", "matlab", normalized)
    result = dict(FILLER_WORDS)
    for match in _PLAIN_FILLER_RE.finditer(normalized):
        word = re.sub(r"\s+", "_", match.group(0).lower())
        word = "you_know" if word.startswith("you") else word
        if word in result:
            result[word] += 1
    result["like"] += len(_LIKE_FILLER_RE.findall(normalized))
    counts = {key: int(value) for key, value in result.items()}
    return int(sum(counts.values())), counts


_STAGE_PATTERNS = {
    "situation": re.compile(
        r"\b(?:situation|context|background|challenge|project|team|company|role|"
        r"when|at my previous|in my last)\b",
        re.IGNORECASE,
    ),
    "task": re.compile(
        r"\b(?:task|responsibility|responsibilities|goal|objective|asked|needed|"
        r"required|had to|my role|charged with)\b",
        re.IGNORECASE,
    ),
    "action": re.compile(
        r"\b(?:i|we|my team)\s+(?:led|built|implemented|developed|created|"
        r"organized|managed|initiated|proposed|designed|automated|delivered|"
        r"wrote|owned|drove|shipped|rebuilt|coordinated)\b",
        re.IGNORECASE,
    ),
    "result": re.compile(
        r"\b(?:result|outcome|achieved|increased|reduced|improved|saved|"
        r"delivered|grew|impact|percent)\b",
        re.IGNORECASE,
    ),
}


def _simple_star_check(text: str) -> float:
    """Heuristic STAR structure check (0-10) requiring whole-word evidence.

    Each stage needs a real signal: a bare pronoun, copula or substring such as
    "i" in "pig" never counts as an action.
    """
    hits = sum(
        1 for pattern in _STAGE_PATTERNS.values() if pattern.search(text or "")
    )
    return round(10 * hits / len(_STAGE_PATTERNS), 1)


def _simple_pitch_check(text: str) -> float:
    """Heuristic self-introduction/pitch structure check (0-10).

    A pitch does not need STAR; it needs a background, skills/achievements,
    a value proposition, and a closing. Short or empty answers cannot score
    highly even if they contain a keyword.
    """
    body = text or ""
    hits = sum(1 for pattern in _PITCH_ELEMENT_PATTERNS.values() if pattern.search(body))
    word_count = len(body.split())
    score = 3.0 + 1.6 * hits
    if word_count >= 40:
        score += 0.5
    if word_count < 15:
        score -= 1.5
    return round(max(0.0, min(10.0, score)), 1)


async def _llm_scores(
    text: str, question_prompt: str | None
) -> Tuple[float, float | None, float | None, str]:
    """Get STAR/structure, relevance and conciseness scores via LLM.

    Returns `(star, relevance, conciseness, scoring_mode)`. Missing signals
    stay `None` rather than being silently replaced with a fixed 7.0/6.5.
    """
    question_type = classify_question(question_prompt)
    if question_type == "introduction":
        heuristic_star = _simple_pitch_check(text)
    else:
        heuristic_star = _simple_star_check(text)
    if not settings_has_llm():
        return heuristic_star, None, None, "heuristic"

    user_msg = (
        f"Question the candidate was answering: {question_prompt or '(none provided — free-form pitch/video resume)'}\n\n"
        f"Candidate transcript (may contain speech-to-text artefacts):\n"
        f"{text[:3000]}\n\n"
        "Return ONLY the JSON described in the system prompt."
    )
    try:
        content = await achat_completion(
            [
                {
                    "role": "system",
                    "content": _build_text_review_prompt(question_type),
                },
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
        )
        data = await extract_faithful_json(content)
    except Exception as exc:  # includes rate limits and transport errors
        logger.warning("LLM scoring unavailable (%s); using heuristic only.", exc)
        return heuristic_star, None, None, "heuristic"

    def _score(key: str) -> float | None:
        value = data.get(key)
        if value is None:
            return None
        try:
            return max(0.0, min(10.0, float(value)))
        except (TypeError, ValueError):
            return None

    star = _score("star_score")
    relevance = _score("relevance_score")
    conciseness = _score("conciseness_score")
    if star is None and relevance is None and conciseness is None:
        return heuristic_star, None, None, "heuristic"
    return (
        star if star is not None else heuristic_star,
        relevance,
        conciseness,
        "llm",
    )


def settings_has_llm() -> bool:
    """Local alias to avoid circular import."""
    from ..config import settings

    return settings.has_llm()


async def analyze_text(
    transcript: str,
    duration_seconds: float,
    question_prompt: str | None = None,
    scoring_text: str | None = None,
) -> Dict[str, Any]:
    """Analyse an interview transcript and return structured metrics.

    ``transcript`` is the original speech and drives word count, WPM and
    filler counts. ``scoring_text`` (typically a faithful translation) is used
    only for STAR/relevance/conciseness grading, never to clean up metrics.
    """
    words = transcript.split()
    word_count = len(words)
    minutes = max(duration_seconds / 60, 0.01)
    wpm = round(word_count / minutes, 1)

    question_type = classify_question(question_prompt)
    filler_total, filler_counts = _count_filler_words(transcript)
    filler_total = int(filler_total)
    filler_counts = {key: int(value) for key, value in filler_counts.items()}
    fpm = round(filler_total / minutes, 2)

    star_score, relevance_score, conciseness_score, scoring_mode = await _llm_scores(
        scoring_text if scoring_text is not None else transcript, question_prompt
    )

    if conciseness_score is not None and 60 <= duration_seconds <= 120:
        conciseness_score = max(0.0, min(10.0, conciseness_score + 1.0))

    return {
        "word_count": word_count,
        "words_per_minute": wpm,
        "filler_word_count": filler_total,
        "filler_word_counts": filler_counts,
        "filler_words_per_minute": fpm,
        "conciseness_score": (
            round(conciseness_score, 2) if conciseness_score is not None else None
        ),
        "star_score": round(max(0, min(10, star_score)), 2),
        "relevance_score": (
            round(relevance_score, 2) if relevance_score is not None else None
        ),
        "question_type": question_type,
        "scoring_mode": scoring_mode,
    }
