"""
HireSense AI — SHAP Explainability Module
Generates SHAP values and visual explanations for hiring decisions.
"""
import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

FEATURE_COLS = [
    "skill_score", "experience_years", "edu_score",
    "speech_clarity", "speech_pace_wpm", "filler_word_rate",
    "confidence_score", "emotion_happy", "emotion_neutral",
    "emotion_anxious", "semantic_match_score"
]

FEATURE_DISPLAY_NAMES = {
    "skill_score": "Skill Match Score",
    "experience_years": "Years of Experience",
    "edu_score": "Education Level",
    "speech_clarity": "Speech Clarity",
    "speech_pace_wpm": "Speaking Pace (WPM)",
    "filler_word_rate": "Filler Word Rate",
    "confidence_score": "Confidence Score",
    "emotion_happy": "Positive Emotion",
    "emotion_neutral": "Neutral Emotion",
    "emotion_anxious": "Anxiety Level",
    "semantic_match_score": "JD Semantic Match",
}


def compute_shap_values(features: Dict, model=None) -> Tuple[np.ndarray, float]:
    """
    Compute SHAP values for a single candidate prediction.
    Returns (shap_values array, base_value).
    """
    if model is None:
        from ml.hiring_model.model import load_model
        model = load_model()

    try:
        import shap
        explainer = shap.TreeExplainer(model)
        row = np.array([features.get(col, 0) for col in FEATURE_COLS]).reshape(1, -1)
        X_df = pd.DataFrame(row, columns=FEATURE_COLS)
        shap_vals = explainer.shap_values(X_df)

        # For binary classification, shap_values is [class0, class1] or single array
        if isinstance(shap_vals, list):
            sv = shap_vals[1][0]  # class=1 (hired)
        else:
            sv = shap_vals[0]

        base_value = float(explainer.expected_value[1] if isinstance(explainer.expected_value, np.ndarray)
                           else explainer.expected_value)
        return sv, base_value

    except ImportError:
        # Fallback: use feature importances as proxy SHAP values
        fi = model.feature_importances_
        row = np.array([features.get(col, 0) for col in FEATURE_COLS])
        sv = fi * (row - row.mean())
        return sv, 0.0
    except Exception as e:
        fi = model.feature_importances_
        row = np.array([features.get(col, 0) for col in FEATURE_COLS])
        sv = fi * (row - row.mean())
        return sv, 0.0


def plot_shap_waterfall(features: Dict, shap_values: np.ndarray, hire_prob: float) -> plt.Figure:
    """Generate a horizontal bar chart showing SHAP contributions."""
    feature_names = [FEATURE_DISPLAY_NAMES.get(c, c) for c in FEATURE_COLS]
    feature_vals = [features.get(c, 0) for c in FEATURE_COLS]

    # Sort by absolute SHAP value
    sorted_idx = np.argsort(np.abs(shap_values))
    sv_sorted = shap_values[sorted_idx]
    fn_sorted = [feature_names[i] for i in sorted_idx]
    fv_sorted = [feature_vals[i] for i in sorted_idx]

    colors = ["#e74c3c" if v < 0 else "#2ecc71" for v in sv_sorted]

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1d2e")

    bars = ax.barh(fn_sorted, sv_sorted, color=colors, edgecolor="none", height=0.6)

    ax.axvline(0, color="white", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("SHAP Value (impact on hire probability)", color="white", fontsize=10)
    ax.set_title(f"Why this decision? (Hire Probability: {hire_prob:.1%})", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white", labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Annotate bars with feature values
    for i, (bar, val) in enumerate(zip(bars, fv_sorted)):
        x_pos = bar.get_width() + 0.002 if bar.get_width() >= 0 else bar.get_width() - 0.002
        ha = "left" if bar.get_width() >= 0 else "right"
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va="center", ha=ha, color="white", fontsize=7.5)

    pos_patch = mpatches.Patch(color="#2ecc71", label="Increases hire chance")
    neg_patch = mpatches.Patch(color="#e74c3c", label="Decreases hire chance")
    ax.legend(handles=[pos_patch, neg_patch], loc="lower right",
              facecolor="#1a1d2e", labelcolor="white", fontsize=8)

    plt.tight_layout()
    return fig


def plot_feature_importance(model=None) -> plt.Figure:
    """Plot global feature importances from the XGBoost model."""
    if model is None:
        from ml.hiring_model.model import load_model
        model = load_model()

    importances = model.feature_importances_
    feature_names = [FEATURE_DISPLAY_NAMES.get(c, c) for c in FEATURE_COLS]
    sorted_idx = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1d2e")

    colors = plt.cm.YlOrRd(importances[sorted_idx] / importances.max())
    ax.barh([feature_names[i] for i in sorted_idx], importances[sorted_idx],
            color=colors, edgecolor="none")

    ax.set_xlabel("Feature Importance (XGBoost)", color="white", fontsize=10)
    ax.set_title("Global Feature Importance", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white", labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()
    return fig


def get_text_explanation(features: Dict, shap_values: np.ndarray,
                         recommendation: str, hire_prob: float) -> List[str]:
    """Generate human-readable bullet-point explanations."""
    insights = []
    top_idx = np.argsort(np.abs(shap_values))[::-1][:3]

    for idx in top_idx:
        col = FEATURE_COLS[idx]
        sv = shap_values[idx]
        val = features.get(col, 0)
        name = FEATURE_DISPLAY_NAMES.get(col, col)
        direction = "positively" if sv > 0 else "negatively"

        if col == "skill_score":
            insights.append(f"**{name}** of {val:.1f}/10 {direction} influenced the decision.")
        elif col == "experience_years":
            insights.append(f"**{val:.1f} years of experience** {direction} influenced the decision.")
        elif col == "semantic_match_score":
            insights.append(f"**JD Match** ({val:.0%}) {direction} influenced the decision.")
        elif col == "speech_clarity":
            insights.append(f"**Speech clarity** score of {val:.1f}/10 {direction} influenced the decision.")
        elif col == "confidence_score":
            insights.append(f"**Confidence** score of {val:.1f}/10 {direction} influenced the decision.")
        else:
            insights.append(f"**{name}** = {val:.3f} {direction} influenced the decision.")

    return insights
