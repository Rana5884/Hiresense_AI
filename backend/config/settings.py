"""
HireSense AI — Application Configuration
"""
import os
from pathlib import Path

# ── Base Paths ───────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "ml" / "hiring_model"
DB_PATH = DATA_DIR / "hiresense.db"

# ── Whisper ──────────────────────────────────────────────────────────────────
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")  # tiny | base | small

# ── Ollama ───────────────────────────────────────────────────────────────────
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

# ── Emotion Detection ────────────────────────────────────────────────────────
EMOTION_FRAME_SAMPLE_RATE = int(os.getenv("EMOTION_SAMPLE_RATE", "30"))

# ── Hiring Model ─────────────────────────────────────────────────────────────
HIRE_THRESHOLD_STRONG = 0.70
HIRE_THRESHOLD_POTENTIAL = 0.50
HIRE_THRESHOLD_BORDERLINE = 0.35

# ── Fairness ─────────────────────────────────────────────────────────────────
FAIRNESS_DISPARITY_THRESHOLD = 0.15     # > 15% = high disparity
DISPARATE_IMPACT_THRESHOLD = 0.80       # < 0.8 = legal concern

# ── Streamlit ────────────────────────────────────────────────────────────────
STREAMLIT_THEME = "dark"
APP_TITLE = "HireSense AI"
APP_ICON = "🧠"
