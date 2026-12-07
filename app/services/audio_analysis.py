"""Audio signal analysis using librosa: speaking rate, pauses, pitch, clarity.

All time-dependent metrics are normalised by the actual clip/speaking duration
so a 15-second answer and a 3-minute answer are judged fairly. Voice Activity
Detection adapts to each clip's own background-noise floor instead of using a
rigid fixed volume threshold.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict

logger = logging.getLogger(__name__)

# A silence must last longer than this to count as a deliberate pause.
PAUSE_THRESHOLD_S = 0.3


def _clamp(value: float, low: float = 0.0, high: float = 10.0) -> float:
    return max(low, min(high, value))


def _pace_clarity(
    articulation_wpm: float, pause_ratio: float, pitch_std: float
) -> float:
    """Heuristic 0-10 delivery clarity from articulation pace and prosody.

    This is combined with the ASR confidence (when available) so the final
    score reflects what the recogniser actually heard, not just pacing.
    """
    clarity = 5.0
    if articulation_wpm <= 0:
        clarity -= 2.0
    elif 120 <= articulation_wpm <= 180:
        clarity += 1.5
    elif 90 <= articulation_wpm <= 220:
        clarity += 0.7
    else:
        clarity -= 1.0

    if 0.15 <= pause_ratio <= 0.35:
        clarity += 1.5
    elif pause_ratio < 0.10:
        clarity -= 0.5
    else:
        clarity -= 0.5

    if 20 < pitch_std < 80:
        clarity += 1.0
    elif pitch_std < 10:
        clarity -= 0.5
    return _clamp(clarity)


def _empty_metrics(duration: float = 0.0) -> Dict[str, Any]:
    return {
        "speaking_rate_wpm": 0.0,
        "articulation_wpm": 0.0,
        "effective_wpm": 0.0,
        "words_per_minute": 0.0,
        "pause_ratio": 0.0,
        "pause_count": 0,
        "pauses_per_minute": 0.0,
        "pitch_mean_hz": 0.0,
        "pitch_std_hz": 0.0,
        "energy_variance": 0.0,
        "clarity_score": 0.0,
        "asr_confidence": 0.0,
        "duration_seconds": round(duration, 2),
    }


def analyze_audio(
    audio_path: str,
    word_count: int = 0,
    asr_confidence: float = 0.0,
    duration_seconds: float | None = None,
) -> Dict[str, Any]:
    """Analyse a 16 kHz mono WAV file using librosa.

    Args:
        audio_path: Path to the 16 kHz mono WAV file.
        word_count: Number of words in the transcript.
        asr_confidence: Optional 0-1 recogniser confidence (avg word probability).
        duration_seconds: Optional known duration to avoid re-decoding metadata.

    Returns:
        articulation_wpm: Transcribed words / active speaking minutes.
        effective_wpm: Transcribed words / total clip minutes (includes silence).
        pauses_per_minute: Deliberate pauses per minute of clip.
        pause_ratio: Fraction of total duration spent in deliberate pauses.
        clarity_score: 0-10 blend of ASR confidence and articulation pacing.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    started = time.time()
    logger.info("Starting audio analysis (librosa)...")

    import librosa
    import numpy as np

    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    duration = float(duration_seconds or 0.0) or float(
        librosa.get_duration(y=y, sr=sr)
    )
    if duration < 0.01:
        logger.info("Audio analysis finished in %.2fs", time.time() - started)
        return _empty_metrics(duration)

    # ---- Adaptive Voice Activity Detection ------------------------------- #
    frame_length = 2048
    hop_length = 512
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    frame_duration = hop_length / sr

    noise_floor = float(np.percentile(rms, 10))
    peak_energy = float(np.percentile(rms, 90))
    if peak_energy <= 1e-6:
        voiced_mask = np.zeros(len(rms), dtype=bool)
    else:
        # Threshold sits above the clip's own noise floor but is capped below
        # the peak so continuous speech is never mistaken for silence.
        adaptive = noise_floor + 0.15 * (peak_energy - noise_floor)
        adaptive = max(adaptive, noise_floor * 1.2, 1e-4)
        adaptive = min(adaptive, peak_energy * 0.9)
        voiced_mask = rms > adaptive

    # Voiced (active speaking) time = sum of contiguous voiced runs.
    voiced_seconds = 0.0
    run = 0
    for is_voiced in voiced_mask:
        if is_voiced:
            run += 1
        elif run:
            voiced_seconds += run * frame_duration
            run = 0
    if run:
        voiced_seconds += run * frame_duration

    # Only silences longer than PAUSE_THRESHOLD_S count as deliberate pauses.
    pause_count = 0
    pause_seconds = 0.0
    silent_run = 0
    for is_voiced in voiced_mask:
        if is_voiced:
            run_seconds = silent_run * frame_duration
            if run_seconds > PAUSE_THRESHOLD_S:
                pause_count += 1
                pause_seconds += run_seconds
            silent_run = 0
        else:
            silent_run += 1
    trailing_seconds = silent_run * frame_duration
    if trailing_seconds > PAUSE_THRESHOLD_S:
        pause_count += 1
        pause_seconds += trailing_seconds

    # ---- Duration-normalised speaking rates ------------------------------ #
    if voiced_seconds > 0:
        articulation_wpm = round(word_count / (voiced_seconds / 60.0), 1)
    else:
        articulation_wpm = 0.0
    effective_wpm = (
        round(word_count / (duration / 60.0), 1) if word_count else 0.0
    )
    minutes = max(duration / 60.0, 0.01)
    pauses_per_minute = round(pause_count / minutes, 2)

    # ---- Pitch (F0) via pyin --------------------------------------------- #
    f0, _voiced_flag, _ = librosa.pyin(
        y, fmin=50, fmax=500, sr=sr, hop_length=hop_length
    )
    f0 = np.asarray(f0)
    voiced_f0 = f0[~np.isnan(f0)]
    pitch_mean = float(np.mean(voiced_f0)) if len(voiced_f0) > 0 else 0.0
    pitch_std = float(np.std(voiced_f0)) if len(voiced_f0) > 0 else 0.0

    energy_var = float(np.var(rms))
    pause_ratio = round(pause_seconds / max(duration, 0.01), 3)

    # ---- Clarity: ASR confidence + articulation pacing ------------------- #
    confidence = _clamp(float(asr_confidence or 0.0), 0.0, 1.0)
    pace_clarity = _pace_clarity(articulation_wpm, pause_ratio, pitch_std)
    if confidence > 0.0:
        clarity = 0.55 * (confidence * 10.0) + 0.45 * pace_clarity
    else:
        clarity = pace_clarity
    clarity = round(_clamp(clarity), 2)

    logger.info("Audio analysis finished in %.2fs", time.time() - started)
    return {
        "speaking_rate_wpm": max(0.0, articulation_wpm),
        "articulation_wpm": max(0.0, articulation_wpm),
        "effective_wpm": max(0.0, effective_wpm),
        "words_per_minute": max(0.0, effective_wpm),
        "pause_ratio": pause_ratio,
        "pause_count": int(pause_count),
        "pauses_per_minute": max(0.0, pauses_per_minute),
        "pitch_mean_hz": round(pitch_mean, 1),
        "pitch_std_hz": round(pitch_std, 2),
        "energy_variance": round(energy_var, 6),
        "clarity_score": clarity,
        "asr_confidence": round(confidence, 4),
        "duration_seconds": round(duration, 2),
    }
