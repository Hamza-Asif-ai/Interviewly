"""Text analysis of interview transcripts: fillers, WPM, structure, relevance.

The evaluation is deliberately generic: nothing here assumes a particular
sample video, question, speaking speed or word count. Question routing is
dynamic and falls back to classifying the transcript itself when the user did
not provide a question.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Tuple

from .llm import achat_completion, extract_faithful_json

logger = logging.getLogger(__name__)

# Canonical question types. ``general`` is kept as a legacy alias for
# ``general_unstructured`` so older reports keep scoring correctly.
QUESTION_TYPES = (
    "behavioral",
    "technical",
    "introduction",
    "situational",
    "general_unstructured",
)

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


# --------------------------------------------------------------------------- #
#  Rubrics — one per dynamic question type
# --------------------------------------------------------------------------- #
_RUBRIC_STAR = """- star_score: Does the response naturally follow Situation → Task →
  Action → Result? This is a behavioural/situational question, so apply the full
  STAR rubric. Give 0 for incoherent answers and 10 for a clear, complete STAR
  story.
- relevance_score: How directly does the answer address the actual question?
  10 = directly relevant, 0 = irrelevant or unanswered.
- conciseness_score: Is the answer focused relative to the question, with no
  rambling or repetition? Reward tight answers; penalise repetition, tangents
  or an answer that is far too brief to satisfy the question. Judge focus — do
  not apply a fixed word count or fixed time window."""

_RUBRIC_TECHNICAL = """- star_score: Do NOT require STAR. Score conceptual accuracy and
  structured reasoning: a clear problem statement, correct domain concepts,
  sound approach, acknowledged trade-offs and a conclusion. 8-10 = accurate,
  well-reasoned and complete; 4-7 = partially correct or thin reasoning;
  0-3 = incorrect, incoherent or unsupported.
- relevance_score: How directly does the explanation answer the technical
  question? 10 = precisely on point, 0 = off-topic.
- conciseness_score: Is the explanation focused and appropriately detailed?
  Reward clear, well-organised explanations; penalise repetition, rambling or
  unexplained jargon dumps. No fixed word count."""

_RUBRIC_INTRODUCTION = """- star_score: IMPORTANT: this is a self-introduction / pitch / video resume,
  NOT a behavioural question. Do NOT require STAR. Score PITCH STRUCTURE on:
  1) a clear self-introduction and relevant background/education,
  2) key skills and achievements,
  3) a specific value proposition for the role,
  4) a clear closing or call-to-action.
  8-10 = all four elements present and coherent; 5-7 = most elements present;
  0-4 = rambling or missing background/skills/value/close.
- relevance_score: How well does the pitch position the candidate for the
  target role or interview? When no question was asked, do NOT punish the
  candidate for not answering one; judge fit and coherence. If a question was
  asked, judge how well it is answered.
- conciseness_score: Is the pitch focused without repetition? Reward a tight
  narrative; penalise rambling. Judge focus, not a fixed time window."""

_RUBRIC_GENERAL = """- star_score: Score the answer's STRUCTURE and logical flow, not STAR.
  Do NOT penalise a missing STAR structure. Reward a clear opening, coherent
  supporting points and a conclusion.
- relevance_score: How directly and usefully does the answer address the
  question or topic? 10 = directly relevant, 0 = irrelevant.
- conciseness_score: Is the answer coherent and focused, with no rambling or
  repetition? Judge focus, not a fixed word count."""


def _build_text_review_prompt(
    question_type: str,
    question: str | None = None,
    word_count: int | None = None,
    duration_seconds: float | None = None,
) -> str:
    """Return the evidence-grounded grading prompt for a question type."""
    rubrics = {
        "behavioral": _RUBRIC_STAR,
        "situational": _RUBRIC_STAR,
        "technical": _RUBRIC_TECHNICAL,
        "introduction": _RUBRIC_INTRODUCTION,
        "general_unstructured": _RUBRIC_GENERAL,
        "general": _RUBRIC_GENERAL,
    }
    rubric = rubrics.get(question_type, _RUBRIC_GENERAL)
    question_text = (question or "").strip() or "(none provided — free-form answer)"
    context = ""
    if word_count is not None:
        context = f"\nANSWER LENGTH: {word_count} words"
        if duration_seconds:
            context += f" over {duration_seconds:.1f} seconds"
        context += "."
    return f"""You are a meticulous interview coach scoring a candidate's transcribed answer.
QUESTION TYPE: {question_type}
QUESTION ASKED: {question_text}{context}
RUBRIC:
{rubric}

METHOD (mandatory):
1. First extract EVIDENCE: copy exact quotes or short phrases VERBATIM from the
   transcript that justify each dimension. If no evidence exists for a
   dimension, state that explicitly and score it low.
2. Then assign each score using ONLY the evidence you extracted. Never invent
   facts, accomplishments or details that are not in the transcript.

Return ONLY valid JSON with exactly this shape (no commentary):
{{
  "evidence": {{
    "structure": ["exact quote from transcript"],
    "relevance": ["exact quote from transcript"],
    "conciseness": ["exact quote from transcript"]
  }},
  "star_score": <float 0-10>,
  "relevance_score": <float 0-10>,
  "conciseness_score": <float 0-10>
}}
Use the rubric for the stated question type."""


# --------------------------------------------------------------------------- #
#  Question / transcript classification
# --------------------------------------------------------------------------- #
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
    r"\bconflict\b",
    r"\bdisagreement\b",
    r"\bchalleng(?:e|ing)\b",
    r"\bteamwork\b",
    r"\bleadership\b",
    r"\bfailure\b",
    r"\baccomplishment\b",
    r"\bdeadline\b",
)

# Narrative-story openers. These are strong enough to beat technical keywords
# (e.g. "tell me about a time you designed an API" is still behavioural).
_BEHAVIORAL_EXPLICIT_PATTERNS = _BEHAVIORAL_PATTERNS[:4]

# Technical vocabulary. Deliberately specific: generic openers like "what is"
# are NOT included because they would misclassify non-technical questions such
# as "what is your favourite colour?" as technical.
_TECHNICAL_PATTERNS = (
    r"\bexplain\b",
    r"\bhow does\b",
    r"\bhow do (?:es|you)\b",
    r"\bdifference between\b",
    r"\bdescribe how\b",
    r"\bwalk me through how\b",
    r"\bdesign\b",
    r"\bimplement\b",
    r"\balgorithm\b",
    r"\bcomplexity\b",
    r"\bdata structure\b",
    r"\bapi\b",
    r"\bdatabase\b",
    r"\bsql\b",
    r"\bframework\b",
    r"\barchitecture\b",
    r"\btrade[- ]?offs?\b",
    r"\bdebug\b",
    r"\boptimi[sz]e\b",
    r"\bconcurren",
    r"\bdistributed\b",
    r"\bscalab",
    r"\bcach(?:e|ing)\b",
    r"\bdeploy",
    r"\bpolymorphism\b",
    r"\binheritance\b",
    r"\brecursion\b",
    r"\bhash\b",
    r"\bthread\b",
    r"\bindex(?:es|ing)?\b",
    r"\bquery\b",
    r"\bhttp\b",
    r"\brest\b",
    r"\bgit\b",
    r"\bdocker\b",
    r"\bkubernetes\b",
    r"\bcloud\b",
    r"\bmicroservice",
    r"\blatency\b",
    r"\bthroughput\b",
    r"\bsecurity\b",
    r"\bmemory\b",
    r"\bpointer\b",
    r"\barray\b",
    r"\blinked list\b",
    r"\bbinary tree\b",
    r"\bgraph\b",
    r"\bsorting\b",
    r"\bpython\b",
    r"\bjava\b",
    r"\bjavascript\b",
    r"\breact\b",
    r"\bbackend\b",
    r"\bfrontend\b",
    r"\bserver\b",
    r"\bclient-server\b",
)

_SITUATIONAL_PATTERNS = (
    r"\bwhat would you do (?:if|when)\b",
    r"\bhow would you handle\b",
    r"\bhow would you react\b",
    r"\bimagine\b",
    r"\bsuppose\b",
    r"\bscenario\b",
    r"\bhypothetical",
    r"\bif you were\b",
    r"\bif a (?:colleague|teammate|coworker|client|manager)\b",
)

# Transcript-side signals (used only when no question was supplied).
_TRANSCRIPT_INTRO_PATTERNS = (
    r"\bmy name is\b",
    r"\bi(?:'m| am) (?:a|an)\b",
    r"\bi graduated\b",
    r"\bi studied\b",
    r"\bmy background\b",
    r"\bi have (?:experience|worked|built|developed)\b",
    r"\bmy (?:skills?|experience|education)\b",
    r"\bi(?:'m| am) passionate\b",
    r"\bi bring\b",
    r"\bi(?:'m| am) excited\b",
    r"\bcareer goal\b",
)

_TRANSCRIPT_BEHAVIORAL_PATTERNS = (
    r"\bat my (?:previous|last)\b",
    r"\bin my (?:previous|last) (?:role|job|company)\b",
    r"\bmy task was\b",
    r"\bi (?:led|built|implemented|created|managed|designed|delivered|owned|drove|shipped)\b",
    r"\bas a result\b",
    r"\bthe result was\b",
    r"\bwe achieved\b",
    r"\bi reduced\b",
    r"\bi increased\b",
    r"\bthe challenge was\b",
)

_TRANSCRIPT_SITUATIONAL_PATTERNS = (
    r"\bi would (?:first|then|probably|start|approach|handle)\b",
    r"\bif (?:this|that|a|the) .* (?:happened|occurs|arises)\b",
    r"\bin that situation\b",
    r"\bi would try to\b",
)


def _hits(patterns: Tuple[str, ...], text: str) -> int:
    return sum(1 for pattern in patterns if re.search(pattern, text, re.IGNORECASE))


def _classify_transcript(transcript: str) -> str:
    """Classify a free-form answer into a rubric type from its own content."""
    text = (transcript or "").strip()
    if not text:
        return "general_unstructured"
    intro = _hits(_TRANSCRIPT_INTRO_PATTERNS, text)
    behavioral = _hits(_TRANSCRIPT_BEHAVIORAL_PATTERNS, text)
    technical = _hits(_TECHNICAL_PATTERNS, text)
    situational = _hits(_TRANSCRIPT_SITUATIONAL_PATTERNS, text)

    # A self-introduction must dominate; narration beats terminology, and a
    # hypothetical ("I would...") is situational only when nothing concrete is
    # being described.
    if intro >= 2 and intro >= behavioral and intro >= technical:
        return "introduction"
    if behavioral >= 2 and behavioral >= technical:
        return "behavioral"
    if technical >= 2 and technical >= situational:
        return "technical"
    if situational >= 1:
        return "situational"
    if behavioral >= 1:
        return "behavioral"
    if technical >= 1:
        return "technical"
    return "general_unstructured"


def classify_question(
    question_prompt: str | None, transcript: str | None = None
) -> str:
    """Classify into one of the five dynamic question types.

    When a question is supplied it drives the routing. When it is missing, the
    transcript content decides the rubric so a free-form answer is never
    silently forced into an "introduction" bucket.
    """
    prompt = (question_prompt or "").strip().lower()
    if not prompt:
        return _classify_transcript(transcript or "")
    if any(re.search(pattern, prompt) for pattern in _INTRO_PATTERNS):
        return "introduction"
    # A concrete story opener always means behavioural, even if the story
    # happens to mention a technical artefact.
    if any(re.search(pattern, prompt) for pattern in _BEHAVIORAL_EXPLICIT_PATTERNS):
        return "behavioral"
    # Technical vocabulary outranks a hypothetical ("how would you handle a
    # distributed cache?" is a technical question, not merely situational).
    if any(re.search(pattern, prompt) for pattern in _TECHNICAL_PATTERNS):
        return "technical"
    if any(re.search(pattern, prompt) for pattern in _SITUATIONAL_PATTERNS):
        return "situational"
    if any(re.search(pattern, prompt) for pattern in _BEHAVIORAL_PATTERNS):
        return "behavioral"
    return "general_unstructured"


# --------------------------------------------------------------------------- #
#  Filler detection
# --------------------------------------------------------------------------- #
def _count_filler_words(text: str) -> Tuple[int, Dict[str, int]]:
    """Count fillers with word boundaries, one key for all 'you know' variants.

    'like' only counts as a discourse marker (sentence/comma-initial, or
    followed by 'I mean'/'you know'), not as the verb in 'I like Python'.
    Multilingual fillers (``matlab``, ``yaani`` and their Urdu script forms)
    are normalised first so code-switched speech is detected accurately.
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


# --------------------------------------------------------------------------- #
#  Deterministic structure heuristics (used when the LLM is unavailable)
# --------------------------------------------------------------------------- #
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

_REASONING_PATTERNS = {
    "opening": re.compile(
        r"\b(?:first|to start|the key|the main|in short|generally|fundamentally)\b",
        re.IGNORECASE,
    ),
    "reasoning": re.compile(
        r"\b(?:because|therefore|so|since|for example|such as|which means|"
        r"as a result|this allows|this ensures)\b",
        re.IGNORECASE,
    ),
    "tradeoff": re.compile(
        r"\b(?:however|but|trade[- ]?off|on the other hand|whereas|although|"
        r"downside|caveat|limitation|complexity|vs\.?|versus)\b",
        re.IGNORECASE,
    ),
    "conclusion": re.compile(
        r"\b(?:in conclusion|to summarise|to summarize|overall|ultimately|"
        r"in practice|the result|so the answer)\b",
        re.IGNORECASE,
    ),
}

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


def _simple_star_check(text: str) -> float:
    """Heuristic STAR structure check (0-10) requiring whole-word evidence."""
    hits = sum(
        1 for pattern in _STAGE_PATTERNS.values() if pattern.search(text or "")
    )
    return round(10 * hits / len(_STAGE_PATTERNS), 1)


def _simple_reasoning_check(text: str) -> float:
    """Heuristic logical-structure check for technical/general answers (0-10)."""
    hits = sum(
        1 for pattern in _REASONING_PATTERNS.values() if pattern.search(text or "")
    )
    return round(10 * hits / len(_REASONING_PATTERNS), 1)


def _simple_pitch_check(text: str) -> float:
    """Heuristic self-introduction/pitch structure check (0-10).

    A pitch does not need STAR; it needs a background, skills/achievements,
    a value proposition, and a closing. No fixed word-count bonus is applied.
    """
    body = text or ""
    hits = sum(
        1 for pattern in _PITCH_ELEMENT_PATTERNS.values() if pattern.search(body)
    )
    return round(max(0.0, min(10.0, 2.5 * hits)), 1)


def _heuristic_structure_score(text: str, question_type: str) -> float:
    if question_type == "introduction":
        return _simple_pitch_check(text)
    if question_type in {"behavioral", "situational"}:
        return _simple_star_check(text)
    return _simple_reasoning_check(text)


# --------------------------------------------------------------------------- #
#  Repetition / rambling detection
# --------------------------------------------------------------------------- #
def _repetition_metrics(text: str) -> Tuple[float, float]:
    """Return (repetition_ratio, unique_word_ratio) over alphabetic words."""
    words = re.findall(r"[a-zA-Z\u0600-\u06ff']+", (text or "").lower())
    if not words:
        return 0.0, 1.0
    unique = len(set(words))
    total = len(words)
    unique_ratio = unique / total
    return round(max(0.0, 1.0 - unique_ratio), 4), round(unique_ratio, 4)


# --------------------------------------------------------------------------- #
#  LLM scoring
# --------------------------------------------------------------------------- #
async def _llm_scores(
    text: str, question_prompt: str | None
) -> Tuple[float, float | None, float | None, str]:
    """Get structure, relevance and conciseness scores via LLM.

    Returns ``(star, relevance, conciseness, scoring_mode)``. Missing signals
    stay ``None`` rather than being silently replaced with a fixed value.
    """
    question_type = classify_question(question_prompt, transcript=text)
    heuristic_star = _heuristic_structure_score(text, question_type)
    if not settings_has_llm():
        return heuristic_star, None, None, "heuristic"

    word_count = len((text or "").split())
    user_msg = (
        f"Question the candidate was answering: "
        f"{question_prompt or '(none provided — free-form answer)'}\n\n"
        f"Candidate transcript (may contain speech-to-text artefacts):\n"
        f"{text[:6000]}\n\n"
        "Extract verbatim evidence first, then return ONLY the JSON described "
        "in the system prompt."
    )
    try:
        content = await achat_completion(
            [
                {
                    "role": "system",
                    "content": _build_text_review_prompt(
                        question_type,
                        question=question_prompt,
                        word_count=word_count,
                    ),
                },
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
        )
        data = await extract_faithful_json(content)
    except Exception as exc:  # includes rate limits and transport errors
        logger.warning("LLM scoring unavailable (%s); using heuristic only.", exc)
        return heuristic_star, None, None, "heuristic"

    if not isinstance(data, dict):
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


# --------------------------------------------------------------------------- #
#  Length / edge-case guards
# --------------------------------------------------------------------------- #
SHORT_TRANSCRIPT_WORDS = 15


def _guard_short_transcript(
    value: float | None, low: float = 1.0, high: float = 2.5
) -> float | None:
    """Clamp an otherwise confident score down for a near-empty answer.

    ``None`` is preserved (not inflated) because it means the signal could not
    be measured — e.g. the LLM was unavailable. Fabricating a score here would
    misreport an unmeasured dimension as a real judgement.
    """
    if value is None:
        return None
    return round(max(low, min(float(value), high)), 2)


def _apply_length_and_quality_guards(
    star: float,
    relevance: float | None,
    conciseness: float | None,
    word_count: int,
    repetition_ratio: float,
) -> Tuple[float, float | None, float | None]:
    """Deterministically protect against inflated scores.

    * Fewer than 15 words can never earn more than a low content/relevance score.
    * Highly repetitive or rambling answers lose conciseness and relevance in
      proportion to the repetition.
    """
    if word_count < SHORT_TRANSCRIPT_WORDS:
        star = _guard_short_transcript(star)
        relevance = _guard_short_transcript(relevance)
        conciseness = _guard_short_transcript(conciseness)
        return star, relevance, conciseness

    if repetition_ratio > 0.30:
        penalty = min((repetition_ratio - 0.30) * 12.0, 3.0)
        if conciseness is not None:
            conciseness = round(max(0.0, conciseness - penalty), 2)
        if relevance is not None:
            relevance = round(max(0.0, relevance - penalty * 0.5), 2)
    return star, relevance, conciseness


async def analyze_text(
    transcript: str,
    duration_seconds: float,
    question_prompt: str | None = None,
    scoring_text: str | None = None,
) -> Dict[str, Any]:
    """Analyse an interview transcript and return structured metrics.

    ``transcript`` is the original speech and drives word count, WPM and
    filler counts. ``scoring_text`` (typically a faithful translation) is used
    only for structure/relevance/conciseness grading, never to clean up metrics.
    """
    transcript = transcript or ""
    words = transcript.split()
    word_count = len(words)
    minutes = max(duration_seconds / 60.0, 0.01)
    effective_wpm = round(word_count / minutes, 1)

    question_type = classify_question(
        question_prompt,
        transcript=scoring_text if scoring_text is not None else transcript,
    )
    filler_total, filler_counts = _count_filler_words(transcript)
    filler_total = int(filler_total)
    filler_counts = {key: int(value) for key, value in filler_counts.items()}
    fpm = round(filler_total / minutes, 2)

    repetition_ratio, unique_ratio = _repetition_metrics(transcript)

    grade_text = scoring_text if scoring_text is not None else transcript
    star_score, relevance_score, conciseness_score, scoring_mode = await _llm_scores(
        grade_text, question_prompt
    )

    star_score, relevance_score, conciseness_score = _apply_length_and_quality_guards(
        star_score,
        relevance_score,
        conciseness_score,
        word_count,
        repetition_ratio,
    )

    return {
        "word_count": word_count,
        "words_per_minute": effective_wpm,
        "effective_wpm": effective_wpm,
        "filler_word_count": filler_total,
        "filler_word_counts": filler_counts,
        "filler_words_per_minute": fpm,
        "conciseness_score": (
            round(float(conciseness_score), 2)
            if conciseness_score is not None
            else None
        ),
        "star_score": round(max(0.0, min(10.0, star_score)), 2),
        "relevance_score": (
            round(float(relevance_score), 2) if relevance_score is not None else None
        ),
        "question_type": question_type,
        "scoring_mode": scoring_mode,
        "repetition_ratio": repetition_ratio,
        "unique_word_ratio": unique_ratio,
    }
