"""
HireSense AI — Emotion Detection Pipeline
Frame-by-frame analysis using DeepFace + OpenCV.
CPU-compatible (slow but functional).
"""
import os
import tempfile
from typing import Dict, List
import numpy as np


EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# Map DeepFace emotions → HireSense categories
EMOTION_MAP = {
    "happy": "happy",
    "surprise": "happy",
    "neutral": "neutral",
    "fear": "anxious",
    "sad": "anxious",
    "angry": "angry",
    "disgust": "angry",
}


def extract_frames(video_path: str, sample_rate: int = 30) -> List[np.ndarray]:
    """
    Extract frames from video at every `sample_rate` frame interval.
    Returns list of BGR numpy arrays.
    """
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_rate == 0:
                frames.append(frame)
            frame_idx += 1
        cap.release()
        return frames
    except ImportError:
        raise ImportError("OpenCV not installed. Install with: pip install opencv-python")


def analyze_frame(frame: np.ndarray) -> Dict:
    """Run DeepFace emotion analysis on a single frame."""
    try:
        from deepface import DeepFace
        import cv2
        # Save frame to temp file (DeepFace accepts file paths or arrays)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        cv2.imwrite(tmp_path, frame)
        result = DeepFace.analyze(
            img_path=tmp_path,
            actions=["emotion"],
            enforce_detection=False,
            silent=True
        )
        os.unlink(tmp_path)
        if isinstance(result, list):
            result = result[0]
        return result.get("emotion", {})
    except Exception as e:
        # Return neutral if frame fails
        return {"neutral": 100.0}


def aggregate_emotions(emotion_list: List[Dict]) -> Dict:
    """Average emotion scores across all frames."""
    if not emotion_list:
        return {e: 0.0 for e in EMOTION_LABELS}

    aggregated = {e: 0.0 for e in EMOTION_LABELS}
    for frame_emotions in emotion_list:
        for emotion, score in frame_emotions.items():
            if emotion in aggregated:
                aggregated[emotion] += score

    total_frames = len(emotion_list)
    averaged = {e: round(v / total_frames / 100, 4) for e, v in aggregated.items()}  # normalize to 0-1
    return averaged


def get_dominant_emotion(aggregated: Dict) -> str:
    """Return the dominant emotion category (using HireSense mapping)."""
    if not aggregated:
        return "neutral"
    raw_dominant = max(aggregated, key=aggregated.get)
    return EMOTION_MAP.get(raw_dominant, "neutral")


def analyze_video_emotions(
    video_path: str = None,
    frames: List[np.ndarray] = None,
    sample_rate: int = 30,
    progress_callback=None
) -> Dict:
    """
    Full emotion analysis pipeline.
    Args:
        video_path: path to video file
        frames: pre-extracted frames (optional, overrides video_path)
        sample_rate: analyze every Nth frame
        progress_callback: optional callable(current, total) for Streamlit progress bars
    Returns:
        dict with aggregated emotion scores + dominant emotion
    """
    if frames is None:
        if video_path is None:
            raise ValueError("Either video_path or frames must be provided")
        frames = extract_frames(video_path, sample_rate)

    if not frames:
        return {
            "dominant_emotion": "neutral",
            "emotion_happy": 0.3,
            "emotion_neutral": 0.5,
            "emotion_anxious": 0.1,
            "emotion_sad": 0.05,
            "emotion_angry": 0.05,
            "frame_count": 0,
        }

    emotion_list = []
    total = len(frames)
    for i, frame in enumerate(frames):
        emotions = analyze_frame(frame)
        emotion_list.append(emotions)
        if progress_callback:
            progress_callback(i + 1, total)

    aggregated = aggregate_emotions(emotion_list)
    dominant = get_dominant_emotion(aggregated)

    return {
        "dominant_emotion": dominant,
        "emotion_happy": aggregated.get("happy", 0) + aggregated.get("surprise", 0),
        "emotion_neutral": aggregated.get("neutral", 0),
        "emotion_anxious": aggregated.get("fear", 0) + aggregated.get("sad", 0),
        "emotion_sad": aggregated.get("sad", 0),
        "emotion_angry": aggregated.get("angry", 0) + aggregated.get("disgust", 0),
        "frame_count": total,
        "raw_aggregated": aggregated,
    }


def analyze_image_emotion(image_path: str) -> Dict:
    """Analyze emotion from a single image (photo upload use-case)."""
    try:
        import cv2
        frame = cv2.imread(image_path)
        if frame is None:
            return {"dominant_emotion": "neutral", "emotion_happy": 0.5, "emotion_neutral": 0.5,
                    "emotion_anxious": 0.0, "frame_count": 1}
        raw = analyze_frame(frame)
        agg = aggregate_emotions([raw])
        dominant = get_dominant_emotion(agg)
        return {
            "dominant_emotion": dominant,
            "emotion_happy": agg.get("happy", 0) + agg.get("surprise", 0),
            "emotion_neutral": agg.get("neutral", 0),
            "emotion_anxious": agg.get("fear", 0) + agg.get("sad", 0),
            "frame_count": 1,
        }
    except Exception as e:
        return {"dominant_emotion": "neutral", "emotion_happy": 0.3, "emotion_neutral": 0.5,
                "emotion_anxious": 0.2, "frame_count": 0, "error": str(e)}
