"""
HireSense AI — Speech Analysis Pipeline
Whisper → transcript → NLP metrics (clarity, pace, filler words, confidence)
"""
import re
import os
import tempfile
from typing import Dict

FILLER_WORDS = [
    "um", "uh", "like", "you know", "basically", "literally",
    "actually", "sort of", "kind of", "right", "okay so", "so yeah"
]

CONFIDENCE_KEYWORDS = {
    "high": ["definitely", "certainly", "confident", "absolutely", "clearly",
             "I believe", "I know", "I have", "I led", "I built", "I created"],
    "low": ["maybe", "I think", "perhaps", "I'm not sure", "possibly",
            "I guess", "kind of", "sort of", "hopefully"]
}


def transcribe_audio(file_path: str, model_size: str = "base") -> str:
    """
    Transcribe audio/video file using OpenAI Whisper.
    model_size options: tiny, base, small, medium, large
    """
    try:
        import whisper
        model = whisper.load_model(model_size)
        result = model.transcribe(file_path)
        return result["text"].strip()
    except ImportError:
        return "[Whisper not installed. Install with: pip install openai-whisper]"
    except Exception as e:
        return f"[Transcription error: {e}]"


def count_words(text: str) -> int:
    return len(text.split())


def estimate_duration_seconds(file_path: str) -> float:
    """Estimate audio duration in seconds."""
    try:
        import librosa
        y, sr = librosa.load(file_path, sr=None)
        return float(len(y) / sr)
    except Exception:
        # Fallback: assume 1 word per 0.4 seconds (avg ~150 wpm)
        return None


def compute_speech_pace(text: str, duration_seconds: float = None) -> float:
    """Return words-per-minute. If duration unknown, estimate from text length."""
    n_words = count_words(text)
    if duration_seconds and duration_seconds > 0:
        return round(n_words / (duration_seconds / 60), 1)
    # Rough estimate based on typical interview duration
    estimated_duration = max(n_words / 130, 0.1)  # assume 130 wpm average
    return round(n_words / estimated_duration, 1)


def compute_filler_rate(text: str) -> float:
    """Return proportion of filler words to total words."""
    words = text.lower().split()
    total = max(len(words), 1)
    filler_count = 0
    text_lower = text.lower()
    for fw in FILLER_WORDS:
        filler_count += len(re.findall(r'\b' + re.escape(fw) + r'\b', text_lower))
    return round(filler_count / total, 4)


def compute_clarity_score(text: str) -> float:
    """
    Proxy clarity score 0–10 based on:
    - Average sentence length (optimal 10-20 words)
    - Filler word rate (lower = clearer)
    - Vocabulary richness (type-token ratio)
    """
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences or not words:
        return 5.0

    avg_sent_len = len(words) / max(len(sentences), 1)
    # Optimal sentence length 15 words → score 10; too short or too long → lower
    len_score = 10 - abs(avg_sent_len - 15) * 0.3
    len_score = max(1, min(10, len_score))

    filler_rate = compute_filler_rate(text)
    filler_penalty = filler_rate * 30  # e.g. 10% filler = 3 point penalty

    # Vocabulary richness
    unique_words = len(set(w.lower() for w in words))
    ttr = unique_words / max(len(words), 1)
    richness_score = ttr * 10

    clarity = (len_score * 0.4 + richness_score * 0.4 + max(0, 10 - filler_penalty) * 0.2)
    return round(max(1.0, min(10.0, clarity)), 2)


def compute_confidence_score(text: str) -> float:
    """Score 0–10 based on confident vs uncertain language."""
    text_lower = text.lower()
    high_count = sum(text_lower.count(kw.lower()) for kw in CONFIDENCE_KEYWORDS["high"])
    low_count = sum(text_lower.count(kw.lower()) for kw in CONFIDENCE_KEYWORDS["low"])
    total = max(high_count + low_count, 1)
    score = (high_count / total) * 10
    return round(max(1.0, min(10.0, score)), 2)


def analyze_speech(file_path: str = None, transcript: str = None, model_size: str = "base") -> Dict:
    """
    Full speech analysis pipeline.
    Accepts either a file_path to audio/video OR a pre-computed transcript string.
    """
    if transcript is None:
        if file_path is None:
            raise ValueError("Either file_path or transcript must be provided")
        transcript = transcribe_audio(file_path, model_size)

    duration = None
    if file_path:
        duration = estimate_duration_seconds(file_path)

    clarity = compute_clarity_score(transcript)
    pace = compute_speech_pace(transcript, duration)
    filler_rate = compute_filler_rate(transcript)
    confidence = compute_confidence_score(transcript)

    return {
        "transcript": transcript,
        "speech_clarity": clarity,
        "speech_pace_wpm": pace,
        "filler_word_rate": filler_rate,
        "confidence_score": confidence,
        "word_count": count_words(transcript),
        "duration_seconds": duration,
    }
