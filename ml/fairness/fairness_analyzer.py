"""
HireSense AI — Fairness & Bias Analysis Module
Uses Fairlearn + demographic parity checks.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROTECTED_ATTRIBUTES = ["gender", "age_group"]

DEMOGRAPHIC_GROUPS = {
    "gender": ["Male", "Female", "Non-binary"],
    "age_group": ["18-25", "26-35", "36-45", "46+"],
}


def compute_demographic_parity(df: pd.DataFrame,
                                 prediction_col: str = "hired",
                                 group_col: str = "gender") -> Dict:
    """
    Compute demographic parity: selection rate per group.
    Returns per-group selection rates and disparity.
    """
    groups = df[group_col].unique()
    rates = {}
    for g in groups:
        subset = df[df[group_col] == g]
        if len(subset) == 0:
            continue
        rate = subset[prediction_col].mean()
        rates[g] = round(float(rate), 4)

    if not rates:
        return {"rates": {}, "disparity": 0.0, "max_rate": 0.0, "min_rate": 0.0}

    max_rate = max(rates.values())
    min_rate = min(rates.values())
    disparity = round(max_rate - min_rate, 4)  # 0 = perfectly fair

    return {
        "rates": rates,
        "disparity": disparity,
        "max_rate": max_rate,
        "min_rate": min_rate,
        "disparate_impact_ratio": round(min_rate / max(max_rate, 1e-6), 4),
    }


def fairness_report_from_synthetic(n_candidates: int = 200) -> pd.DataFrame:
    """Generate a fairness analysis report from the synthetic dataset."""
    data_path = "data/raw/synthetic_candidates.csv"
    try:
        df = pd.read_csv(data_path)
        return df.sample(min(n_candidates, len(df)), random_state=42)
    except Exception:
        # Generate small synthetic sample
        np.random.seed(42)
        genders = np.random.choice(["Male", "Female", "Non-binary"], n_candidates)
        ages = np.random.choice(["18-25", "26-35", "36-45", "46+"], n_candidates)
        hired = np.random.binomial(1, 0.30, n_candidates)
        return pd.DataFrame({"gender": genders, "age_group": ages, "hired": hired})


def compute_full_fairness_report(df: pd.DataFrame) -> Dict:
    """Run fairness checks across all protected attributes."""
    report = {}
    for attr in PROTECTED_ATTRIBUTES:
        if attr in df.columns:
            report[attr] = compute_demographic_parity(df, group_col=attr)

    # Fairness flags
    flags = []
    for attr, result in report.items():
        if result["disparity"] > 0.15:
            flags.append(f"⚠️ High disparity detected in **{attr}** (Δ={result['disparity']:.2%})")
        elif result["disparity"] > 0.05:
            flags.append(f"🟡 Moderate disparity in **{attr}** (Δ={result['disparity']:.2%})")
        else:
            flags.append(f"✅ Low disparity in **{attr}** (Δ={result['disparity']:.2%})")

        # Disparate impact check (80% rule)
        if result.get("disparate_impact_ratio", 1.0) < 0.8:
            flags.append(f"🚨 Disparate Impact violation for **{attr}** (ratio < 0.8)")

    report["flags"] = flags
    return report


def plot_fairness_bars(fairness_data: Dict) -> plt.Figure:
    """Plot selection rates by protected attribute groups."""
    fig, axes = plt.subplots(1, len(PROTECTED_ATTRIBUTES), figsize=(12, 5))
    fig.patch.set_facecolor("#0e1117")

    if len(PROTECTED_ATTRIBUTES) == 1:
        axes = [axes]

    for ax, attr in zip(axes, PROTECTED_ATTRIBUTES):
        ax.set_facecolor("#1a1d2e")
        attr_data = fairness_data.get(attr, {})
        rates = attr_data.get("rates", {})

        if not rates:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", color="white")
            continue

        groups = list(rates.keys())
        values = [rates[g] for g in groups]

        bar_colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12"]
        bars = ax.bar(groups, values, color=bar_colors[:len(groups)], edgecolor="none")

        # 80% rule reference line (relative to max)
        if values:
            threshold = max(values) * 0.8
            ax.axhline(threshold, color="orange", linestyle="--", linewidth=1, alpha=0.8, label="80% rule threshold")

        ax.set_title(f"Selection Rate by {attr.replace('_', ' ').title()}", color="white", fontsize=11)
        ax.set_ylabel("Selection Rate", color="white")
        ax.set_ylim(0, min(1.0, max(values) * 1.4 + 0.05))
        ax.tick_params(colors="white", rotation=15)
        ax.legend(facecolor="#1a1d2e", labelcolor="white", fontsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.1%}", ha="center", va="bottom", color="white", fontsize=9)

    plt.suptitle("Fairness Analysis — Selection Rate by Protected Attributes",
                 color="white", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig


def single_candidate_fairness_flag(gender: str, age_group: str,
                                    hire_prob: float, df_reference: pd.DataFrame = None) -> Dict:
    """
    Flag potential bias for a single candidate by comparing their group's
    average hire probability to the global average.
    """
    if df_reference is None:
        df_reference = fairness_report_from_synthetic()

    global_mean = df_reference["hired"].mean()
    flags = []
    bias_notes = []

    for attr, value in [("gender", gender), ("age_group", age_group)]:
        if attr not in df_reference.columns:
            continue
        group_df = df_reference[df_reference[attr] == value]
        if len(group_df) == 0:
            continue
        group_mean = group_df["hired"].mean()
        disparity = abs(group_mean - global_mean)
        if disparity > 0.10:
            flags.append(True)
            bias_notes.append(
                f"Group '{value}' ({attr}) has a {disparity:.1%} selection rate "
                f"difference vs population average."
            )

    return {
        "fairness_flag": int(any(flags)),
        "bias_notes": "; ".join(bias_notes) if bias_notes else "No significant bias detected.",
    }
