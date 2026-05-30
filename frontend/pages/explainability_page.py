"""
HireSense AI — Explainability Page (SHAP)
"""
import streamlit as st


def render():
    st.title("🔍 Explainability Report")
    st.markdown("SHAP-based feature contribution analysis — understand *why* the model made this decision.")
    st.divider()

    cd = st.session_state.get("candidate_data", {})
    hiring_done = st.session_state.get("analysis_complete", {}).get("hiring", False)

    if not hiring_done or not cd.get("final_score"):
        st.warning("⚠️ Please complete the **Hiring Score** step first.")
        st.info("Go to 🎯 Hiring Score → Compute Hiring Score → come back here.")
        return

    features = {
        "skill_score": cd.get("skill_score", 5),
        "experience_years": cd.get("experience_years", 2),
        "edu_score": cd.get("edu_score", 2),
        "speech_clarity": cd.get("speech_clarity", 6),
        "speech_pace_wpm": cd.get("speech_pace_wpm", 140),
        "filler_word_rate": cd.get("filler_word_rate", 0.05),
        "confidence_score": cd.get("confidence_score", 6),
        "emotion_happy": cd.get("emotion_happy", 0.3),
        "emotion_neutral": cd.get("emotion_neutral", 0.4),
        "emotion_anxious": cd.get("emotion_anxious", 0.15),
        "semantic_match_score": cd.get("semantic_match_score", 0.5),
    }

    if st.button("🔍 Generate SHAP Explanation", use_container_width=True, type="primary"):
        with st.spinner("Computing SHAP values..."):
            try:
                from ml.explainability.shap_explainer import (
                    compute_shap_values,
                    plot_shap_waterfall,
                    plot_feature_importance,
                    get_text_explanation,
                )
                from ml.hiring_model.model import load_model

                model = load_model()
                shap_vals, base_val = compute_shap_values(features, model)
                hire_prob = cd.get("hire_probability", 0.5)
                recommendation = cd.get("recommendation", "N/A")

                insights = get_text_explanation(features, shap_vals, recommendation, hire_prob)

                # Save to session
                st.session_state.candidate_data["shap_insights"] = insights
                st.session_state.analysis_complete["explainability"] = True

                st.success("✅ SHAP explanation generated!")
                st.divider()

                # Metrics recap
                c1, c2, c3 = st.columns(3)
                c1.metric("🎯 Final Score", f"{cd.get('final_score', 0):.1f}/10")
                c2.metric("📊 Hire Probability", f"{hire_prob:.1%}")
                c3.metric("💡 Recommendation", recommendation)

                st.divider()

                # Waterfall plot
                st.subheader("📊 SHAP Waterfall — Per-Candidate Feature Impact")
                fig_wf = plot_shap_waterfall(features, shap_vals, hire_prob)
                st.pyplot(fig_wf, use_container_width=True)
                import matplotlib.pyplot as plt
                plt.close()

                st.divider()
                tab1, tab2 = st.tabs(["🌍 Global Feature Importance", "💬 Plain-Language Explanation"])

                with tab1:
                    fig_fi = plot_feature_importance(model)
                    st.pyplot(fig_fi, use_container_width=True)
                    plt.close()

                with tab2:
                    st.subheader("📝 Why this recommendation?")
                    name = cd.get("name", "This candidate")
                    st.markdown(
                        f'<div style="background:#1a1d2e; border-left:4px solid #667eea; '
                        f'padding:1rem 1.5rem; border-radius:0 10px 10px 0; margin:1rem 0;">'
                        f'<b style="color:#667eea;">{name}</b> received: '
                        f'<b style="color:#e2e8f0;">{recommendation}</b>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown("**Top contributing factors:**")
                    for insight in insights:
                        st.markdown(f"- {insight}")

                    st.divider()
                    st.markdown("**Feature Values Summary:**")
                    import pandas as pd
                    feature_display = {
                        "Skill Score": f"{features['skill_score']:.1f}/10",
                        "Experience": f"{features['experience_years']:.1f} years",
                        "Education": ["High School", "Bachelor's", "Master's", "PhD"][min(features['edu_score']-1, 3)],
                        "Speech Clarity": f"{features['speech_clarity']:.1f}/10",
                        "Confidence": f"{features['confidence_score']:.1f}/10",
                        "JD Match": f"{features['semantic_match_score']:.1%}",
                        "Filler Rate": f"{features['filler_word_rate']:.1%}",
                        "Dominant Emotion": cd.get("dominant_emotion", "neutral").title(),
                    }
                    df_display = pd.DataFrame(list(feature_display.items()),
                                              columns=["Feature", "Value"])
                    st.dataframe(df_display, use_container_width=True, hide_index=True)

            except Exception as e:
                st.error(f"Explainability error: {e}")
                st.info("Install SHAP: `pip install shap`")
