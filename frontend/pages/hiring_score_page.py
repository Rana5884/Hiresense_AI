"""
HireSense AI — Hiring Score Page
"""
import streamlit as st
import numpy as np


def render():
    st.title("🎯 Hiring Score Engine")
    st.markdown("XGBoost-powered hiring recommendation based on multimodal signals.")
    st.divider()

    cd = st.session_state.get("candidate_data", {})

    # Check if model is trained
    import os
    model_path = "ml/hiring_model/hiring_model.pkl"
    if not os.path.exists(model_path):
        st.warning("⚠️ ML model not trained yet.")
        if st.button("🚀 Train Model Now", use_container_width=True):
            with st.spinner("Training XGBoost on 1,000 synthetic candidates..."):
                try:
                    from ml.hiring_model.model import train_model
                    metrics = train_model()
                    st.success(f"✅ Model trained! Accuracy: {metrics['accuracy']:.3f} | AUC: {metrics['roc_auc']:.3f}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Training failed: {e}\nInstall: `pip install xgboost scikit-learn`")
        return

    st.subheader("📋 Feature Input")
    st.info("Values pre-filled from previous analysis steps. Adjust manually if needed.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Resume Features**")
        skill_score = st.slider("Skill Score", 0.0, 10.0,
                                float(cd.get("skill_score", 5.0)), 0.1, key="ss")
        exp_years = st.slider("Experience Years", 0.0, 20.0,
                              float(cd.get("experience_years", 2.0)), 0.5, key="exp")
        edu_score = st.selectbox("Education Level",
                                 [("High School", 1), ("Bachelor's", 2), ("Master's", 3), ("PhD", 4)],
                                 format_func=lambda x: x[0],
                                 index=min(cd.get("edu_score", 2) - 1, 3),
                                 key="edu")[1]
        semantic_match = st.slider("JD Semantic Match", 0.0, 1.0,
                                   float(cd.get("semantic_match_score", 0.5)), 0.01, key="sem")

    with col2:
        st.markdown("**Speech Features**")
        speech_clarity = st.slider("Speech Clarity", 0.0, 10.0,
                                   float(cd.get("speech_clarity", 6.0)), 0.1, key="sc")
        speech_pace = st.slider("Speaking Pace (WPM)", 80.0, 220.0,
                                float(cd.get("speech_pace_wpm", 140.0)), 1.0, key="sp")
        filler_rate = st.slider("Filler Word Rate", 0.0, 0.2,
                                float(cd.get("filler_word_rate", 0.05)), 0.001, key="fr")
        confidence = st.slider("Confidence Score", 0.0, 10.0,
                               float(cd.get("confidence_score", 6.0)), 0.1, key="conf")

    with col3:
        st.markdown("**Emotion Features**")
        em_happy = st.slider("Emotion: Happy", 0.0, 1.0,
                             float(cd.get("emotion_happy", 0.3)), 0.01, key="eh")
        em_neutral = st.slider("Emotion: Neutral", 0.0, 1.0,
                               float(cd.get("emotion_neutral", 0.4)), 0.01, key="en")
        em_anxious = st.slider("Emotion: Anxious", 0.0, 1.0,
                               float(cd.get("emotion_anxious", 0.15)), 0.01, key="ea")
        domain = st.selectbox("Job Domain", ["Software Engineer", "Data Scientist", "General"],
                              index=["Software Engineer", "Data Scientist", "General"].index(
                                  cd.get("domain", "General")), key="dom")

    st.divider()

    if st.button("🎯 Compute Hiring Score", use_container_width=True, type="primary"):
        features = {
            "skill_score": skill_score,
            "experience_years": exp_years,
            "edu_score": edu_score,
            "speech_clarity": speech_clarity,
            "speech_pace_wpm": speech_pace,
            "filler_word_rate": filler_rate,
            "confidence_score": confidence,
            "emotion_happy": em_happy,
            "emotion_neutral": em_neutral,
            "emotion_anxious": em_anxious,
            "semantic_match_score": semantic_match,
        }

        with st.spinner("Computing hiring recommendation..."):
            try:
                from ml.hiring_model.model import predict
                final_score, hire_prob, recommendation = predict(features)

                # Save to session
                cd.update({
                    **features,
                    "final_score": final_score,
                    "hire_probability": hire_prob,
                    "recommendation": recommendation,
                    "domain": domain,
                })
                st.session_state.analysis_complete["hiring"] = True

                _display_score_results(final_score, hire_prob, recommendation, features, cd)

                # Save to DB
                cid = cd.get("candidate_id")
                if cid:
                    try:
                        from database.queries.crud import save_hiring_score
                        save_hiring_score(cid, final_score, hire_prob, recommendation, semantic_match)
                    except Exception:
                        pass

            except Exception as e:
                st.error(f"Prediction error: {e}")


def _display_score_results(final_score, hire_prob, recommendation, features, cd):
    st.divider()
    st.subheader("📊 Hiring Assessment Result")

    # Big result card
    color_map = {
        "✅ Strong Hire": "#1a4731",
        "🟡 Potential Hire": "#3d2b00",
        "🟠 Borderline": "#3d2000",
        "❌ Not Recommended": "#4a1728",
    }
    text_map = {
        "✅ Strong Hire": "#4ade80",
        "🟡 Potential Hire": "#fbbf24",
        "🟠 Borderline": "#fb923c",
        "❌ Not Recommended": "#f87171",
    }
    bg = color_map.get(recommendation, "#1a1d2e")
    tc = text_map.get(recommendation, "#e2e8f0")

    st.markdown(
        f'<div style="background:{bg}; border-radius:16px; padding:2rem; text-align:center; margin:1rem 0;">'
        f'<div style="color:{tc}; font-size:2.5rem; font-weight:700;">{recommendation}</div>'
        f'<div style="color:#e2e8f0; font-size:1rem; margin-top:0.5rem;">'
        f'Final Score: <b>{final_score:.1f}/10</b> | Hire Probability: <b>{hire_prob:.1%}</b>'
        f'</div></div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎯 Final Score", f"{final_score:.1f}/10")
    c2.metric("📊 Hire Probability", f"{hire_prob:.1%}")
    c3.metric("🧠 Skill Score", f"{features['skill_score']:.1f}/10")
    c4.metric("💼 Experience", f"{features['experience_years']:.1f} yrs")

    # Gauge chart
    st.divider()
    _plot_gauge(hire_prob)


def _plot_gauge(hire_prob: float):
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches

    fig, ax = plt.subplots(figsize=(7, 3.5), subplot_kw={"aspect": "equal"})
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    # Background arc
    theta = np.linspace(np.pi, 0, 100)
    ax.plot(np.cos(theta), np.sin(theta), color="#2d3748", linewidth=20, solid_capstyle="round")

    # Color zones
    zones = [(0, 0.35, "#f87171"), (0.35, 0.65, "#fbbf24"), (0.65, 1.0, "#4ade80")]
    for start, end, color in zones:
        t = np.linspace(np.pi * (1 - start), np.pi * (1 - end), 50)
        ax.plot(np.cos(t), np.sin(t), color=color, linewidth=20, solid_capstyle="round")

    # Needle
    angle = np.pi * (1 - hire_prob)
    ax.annotate("", xy=(0.7 * np.cos(angle), 0.7 * np.sin(angle)),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="white", lw=2))
    ax.plot(0, 0, "o", color="white", markersize=8, zorder=5)

    ax.text(0, -0.25, f"{hire_prob:.1%}", ha="center", fontsize=22, color="white", fontweight="bold")
    ax.text(0, -0.45, "Hire Probability", ha="center", fontsize=10, color="#718096")
    ax.text(-0.9, -0.1, "Low", ha="center", fontsize=9, color="#f87171")
    ax.text(0, 1.1, "High", ha="center", fontsize=9, color="#4ade80")
    ax.text(0.9, -0.1, "", ha="center", fontsize=9, color="#4ade80")

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.6, 1.2)
    ax.axis("off")
    plt.tight_layout()

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.pyplot(fig, use_container_width=True)
    plt.close()
