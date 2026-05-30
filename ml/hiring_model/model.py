"""
HireSense AI — XGBoost Hiring Prediction Model
Trains on synthetic data and provides hire probability + score.
"""
import os
import pickle
import numpy as np
import pandas as pd
from typing import Dict, Tuple

_default_model = os.path.join(os.path.dirname(__file__), "hiring_model.pkl")
MODEL_PATH = os.environ.get("HIRESENSE_MODEL_PATH", _default_model)
_default_data = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "synthetic_candidates.csv")
DATA_PATH = os.environ.get("HIRESENSE_DATA_PATH", _default_data)

FEATURE_COLS = [
    "skill_score", "experience_years", "edu_score",
    "speech_clarity", "speech_pace_wpm", "filler_word_rate",
    "confidence_score", "emotion_happy", "emotion_neutral",
    "emotion_anxious", "semantic_match_score"
]

LABEL_COL = "hired"


def train_model(data_path: str = DATA_PATH, save_path: str = MODEL_PATH) -> Dict:
    """Train XGBoost model on synthetic data and save to disk."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        raise ImportError("XGBoost not installed. Run: pip install xgboost")

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

    df = pd.read_csv(data_path)
    X = df[FEATURE_COLS].fillna(0)
    y = df[LABEL_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        verbosity=0
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    with open(save_path, "wb") as f:
        pickle.dump(model, f)

    metrics = {
        "accuracy": round(acc, 4),
        "roc_auc": round(auc, 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    print(f"[Model] Trained. Acc={acc:.3f} AUC={auc:.3f}")
    return metrics


def load_model(model_path: str = MODEL_PATH):
    """Load trained model from disk. Train if not found."""
    if not os.path.exists(model_path):
        print("[Model] No saved model found. Training from synthetic data...")
        train_model()
    with open(model_path, "rb") as f:
        return pickle.load(f)


def predict(features: Dict, model=None) -> Tuple[float, float, str]:
    """
    Predict hire probability for a candidate.
    Args:
        features: dict with keys matching FEATURE_COLS
        model: pre-loaded model (optional, loads from disk if None)
    Returns:
        (final_score, hire_probability, recommendation)
    """
    if model is None:
        model = load_model()

    row = [features.get(col, 0) for col in FEATURE_COLS]
    X = np.array(row).reshape(1, -1)

    hire_prob = float(model.predict_proba(X)[0][1])

    # Composite score (0–10)
    final_score = round(
        features.get("skill_score", 5) * 0.20 +
        min(features.get("experience_years", 0) / 15, 1) * 10 * 0.20 +
        features.get("edu_score", 2) / 4 * 10 * 0.10 +
        features.get("speech_clarity", 5) * 0.15 +
        features.get("confidence_score", 5) * 0.15 +
        features.get("semantic_match_score", 0.5) * 10 * 0.15 +
        hire_prob * 10 * 0.05,
        2
    )

    if hire_prob >= 0.70:
        recommendation = "✅ Strong Hire"
    elif hire_prob >= 0.50:
        recommendation = "🟡 Potential Hire"
    elif hire_prob >= 0.35:
        recommendation = "🟠 Borderline"
    else:
        recommendation = "❌ Not Recommended"

    return final_score, round(hire_prob, 4), recommendation


def get_feature_importance(model=None) -> Dict[str, float]:
    """Return feature importances as a dict."""
    if model is None:
        model = load_model()
    importances = model.feature_importances_
    return {col: round(float(imp), 4) for col, imp in zip(FEATURE_COLS, importances)}
