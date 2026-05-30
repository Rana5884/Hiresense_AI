"""
HireSense AI — Dashboard Page
"""
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import numpy as np


def render():
    st.title("🧠 HireSense AI Dashboard")
    st.markdown("*Explainable Multimodal Interview Intelligence Platform*")
    st.divider()

    # Pipeline overview
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style='background:#1a1d2e; border-radius:16px; padding:1.5rem; border:1px solid #2d3748; text-align:center;'>
            <h3 style='color:#667eea; margin-bottom:1rem;'>🔄 Analysis Pipeline</h3>
            <div style='display:flex; align-items:center; justify-content:center; flex-wrap:wrap; gap:8px;'>
                <span style='background:#2d3748; color:#e2e8f0; padding:6px 14px; border-radius:20px; font-size:0.85rem;'>📄 Resume</span>
                <span style='color:#667eea;'>→</span>
                <span style='background:#2d3748; color:#e2e8f0; padding:6px 14px; border-radius:20px; font-size:0.85rem;'>🎙️ Speech</span>
                <span style='color:#667eea;'>→</span>
                <span style='background:#2d3748; color:#e2e8f0; padding:6px 14px; border-radius:20px; font-size:0.85rem;'>😊 Emotion</span>
                <span style='color:#667eea;'>→</span>
                <span style='background:#2d3748; color:#e2e8f0; padding:6px 14px; border-radius:20px; font-size:0.85rem;'>🎯 Score</span>
                <span style='color:#667eea;'>→</span>
                <span style='background:#2d3748; color:#e2e8f0; padding:6px 14px; border-radius:20px; font-size:0.85rem;'>🔍 Explain</span>
                <span style='color:#667eea;'>→</span>
                <span style='background:#667eea; color:white; padding:6px 14px; border-radius:20px; font-size:0.85rem;'>🤖 Copilot</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Quick stats from DB
    try:
        from database.queries.crud import get_all_candidates
        candidates = get_all_candidates()
        total = len(candidates)
        hired = sum(1 for c in candidates if c.get("recommendation") and "Strong Hire" in c["recommendation"])
        avg_score = np.mean([c["final_score"] for c in candidates if c.get("final_score")]) if candidates else 0
    except Exception:
        total, hired, avg_score = 0, 0, 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("👥 Total Candidates", total)
    c2.metric("✅ Strong Hires", hired)
    c3.metric("📊 Avg Score", f"{avg_score:.1f}/10" if avg_score else "N/A")
    c4.metric("🎯 Hire Rate", f"{hired/max(total,1):.1%}")

    st.divider()

    # Two-column layout
    left, right = st.columns(2)

    with left:
        st.subheader("📋 Current Session")
        candidate_data = st.session_state.get("candidate_data", {})
        analysis_complete = st.session_state.get("analysis_complete", {})

        steps = [
            ("📄 Resume Analysis", "resume"),
            ("🎙️ Speech Analysis", "speech"),
            ("😊 Emotion Detection", "emotion"),
            ("🎯 Hiring Score", "hiring"),
            ("🔍 Explainability", "explainability"),
            ("⚖️ Fairness Report", "fairness"),
            ("🤖 AI Copilot", "copilot"),
        ]

        for label, key in steps:
            done = analysis_complete.get(key, False)
            icon = "✅" if done else "⏳"
            color = "#4ade80" if done else "#718096"
            st.markdown(
                f'<div style="display:flex; align-items:center; gap:10px; padding:8px 0; border-bottom:1px solid #2d3748;">'
                f'<span style="color:{color}; font-size:1.2rem;">{icon}</span>'
                f'<span style="color:#e2e8f0;">{label}</span>'
                f'</div>',
                unsafe_allow_html=True
            )

        if candidate_data.get("name"):
            st.info(f"**Active Candidate:** {candidate_data['name']}")

    with right:
        st.subheader("📊 Score Distribution (Dataset)")
        try:
            df = pd.read_csv("data/raw/synthetic_candidates.csv")
            fig, ax = plt.subplots(figsize=(7, 4))
            fig.patch.set_facecolor("#1a1d2e")
            ax.set_facecolor("#0e1117")

            hired_df = df[df["hired"] == 1]["skill_score"]
            not_hired_df = df[df["hired"] == 0]["skill_score"]

            ax.hist(hired_df, bins=20, alpha=0.7, color="#4ade80", label="Hired", edgecolor="none")
            ax.hist(not_hired_df, bins=20, alpha=0.7, color="#f87171", label="Not Hired", edgecolor="none")
            ax.set_xlabel("Skill Score", color="white")
            ax.set_ylabel("Count", color="white")
            ax.set_title("Skill Score Distribution by Outcome", color="white", fontweight="bold")
            ax.tick_params(colors="white")
            ax.legend(facecolor="#2d3748", labelcolor="white")
            for sp in ax.spines.values():
                sp.set_visible(False)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
        except Exception as e:
            st.info("Run the synthetic data generator to see distribution charts.")

    st.divider()

    # Features overview
    st.subheader("🚀 Platform Capabilities")
    caps = [
        ("📄", "Resume Parsing", "PDF upload → skill extraction, experience, education via PyMuPDF + regex"),
        ("🎙️", "Speech Analysis", "Whisper transcription → clarity, pace, filler words, confidence scoring"),
        ("😊", "Emotion Detection", "Frame-by-frame DeepFace analysis → happy, neutral, anxious, angry"),
        ("🎯", "Hiring Model", "XGBoost trained on 1,000 synthetic candidates across 3 domains"),
        ("🔍", "SHAP Explainability", "Per-candidate feature contribution waterfall charts"),
        ("⚖️", "Fairness Analysis", "Demographic parity checks — gender, age group"),
        ("🤖", "AI Copilot", "Local Ollama LLM for candidate summaries, interview questions, skill gap analysis"),
        ("🗄️", "Candidate DB", "SQLite-backed candidate history with full report access"),
    ]
    cols = st.columns(4)
    for i, (icon, title, desc) in enumerate(caps):
        with cols[i % 4]:
            st.markdown(
                f'<div style="background:#1a1d2e; border:1px solid #2d3748; border-radius:12px; padding:1rem; margin-bottom:1rem; height:140px;">'
                f'<div style="font-size:2rem;">{icon}</div>'
                f'<div style="color:#667eea; font-weight:600; margin:4px 0;">{title}</div>'
                f'<div style="color:#718096; font-size:0.8rem;">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True
            )
