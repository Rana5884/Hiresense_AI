"""
HireSense AI — Recruiter AI Copilot Page (Ollama)
"""
import streamlit as st


def render():
    st.title("🤖 Recruiter AI Copilot")
    st.markdown("Powered by local Ollama LLM — fully private, no data leaves your machine.")
    st.divider()

    # Ollama status check
    from llm.chains.recruiter_copilot import check_ollama_status
    status = check_ollama_status()

    if status["running"]:
        models = status["models"]
        st.success(f"✅ Ollama is running | Available models: {', '.join(models[:5]) if models else 'none pulled'}")
        if not models:
            st.warning("No models pulled yet. Run: `ollama pull llama3` in your terminal.")
    else:
        st.warning(
            "⚠️ Ollama is not running. AI features will use rule-based fallback responses.\n\n"
            "To enable AI: Install Ollama → `ollama serve` → `ollama pull llama3`"
        )

    cd = st.session_state.get("candidate_data", {})

    # Model selector
    col1, col2 = st.columns([3, 1])
    with col1:
        available_models = status.get("models", [])
        model_options = available_models if available_models else ["llama3", "mistral", "phi3"]
        selected_model = st.selectbox("LLM Model", model_options, key="llm_model")
    with col2:
        st.metric("Candidate", cd.get("name", "Not set") or "Not set")

    st.divider()

    # Four copilot features as tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 Candidate Summary",
        "📚 Skill Gap Analysis",
        "❓ Interview Questions",
        "🔎 Bias Review",
    ])

    # ── Tab 1: Candidate Summary ─────────────────────────────────────────────
    with tab1:
        st.subheader("📋 AI-Generated Candidate Summary")
        st.markdown("Get an executive summary with strengths, concerns, and hiring verdict.")

        if not cd.get("final_score"):
            st.info("Complete the **Hiring Score** step first for best results. You can still generate a partial summary.")

        if st.button("✨ Generate Summary", use_container_width=True, key="gen_summary", type="primary"):
            with st.spinner("AI is analyzing the candidate..."):
                try:
                    from llm.chains.recruiter_copilot import generate_candidate_summary
                    shap_insights = cd.get("shap_insights", ["No SHAP insights available — run Explainability step."])
                    summary = generate_candidate_summary(cd, shap_insights, model=selected_model)

                    st.session_state.analysis_complete["copilot"] = True
                    st.session_state.candidate_data["ai_summary"] = summary

                    st.markdown(
                        f'<div style="background:#1a1d2e; border:1px solid #2d3748; border-radius:12px; '
                        f'padding:1.5rem; color:#e2e8f0; line-height:1.8; font-size:0.95rem;">'
                        f'{summary.replace(chr(10), "<br>")}'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    # Score snapshot below summary
                    if cd.get("final_score"):
                        st.divider()
                        c1, c2, c3 = st.columns(3)
                        c1.metric("🎯 Score", f"{cd['final_score']:.1f}/10")
                        c2.metric("📊 Hire Prob", f"{cd.get('hire_probability', 0):.1%}")
                        c3.metric("💡 Decision", cd.get("recommendation", "N/A"))

                except Exception as e:
                    st.error(f"Copilot error: {e}")

    # ── Tab 2: Skill Gap Analysis ─────────────────────────────────────────────
    with tab2:
        st.subheader("📚 Skill Gap Analysis & Learning Path")
        st.markdown("AI identifies missing skills and recommends a learning roadmap.")

        col1, col2 = st.columns(2)
        with col1:
            domain_for_gap = st.selectbox(
                "Target Domain",
                ["Software Engineer", "Data Scientist", "General"],
                index=["Software Engineer", "Data Scientist", "General"].index(
                    cd.get("domain", "General")
                ) if cd.get("domain") in ["Software Engineer", "Data Scientist", "General"] else 2,
                key="gap_domain"
            )
        with col2:
            current_skills = st.text_input(
                "Current Skills (comma-separated)",
                value=", ".join(cd.get("skills", [])) if cd.get("skills") else "",
                key="gap_skills"
            )

        if st.button("📚 Analyze Skill Gaps", use_container_width=True, key="gen_gap", type="primary"):
            with st.spinner("Analyzing skill gaps..."):
                try:
                    from llm.chains.recruiter_copilot import generate_skill_gap_analysis
                    from ml.resume_parser.semantic_match import get_skill_gap

                    skills_list = [s.strip() for s in current_skills.split(",") if s.strip()]
                    gaps = get_skill_gap(skills_list, domain_for_gap)
                    gaps = cd.get("skill_gaps", gaps)

                    # Show gaps as tags first
                    if gaps:
                        st.markdown("**Identified Gaps:**")
                        gap_html = " ".join(
                            f'<span style="background:#3d1515; color:#f87171; padding:4px 10px; '
                            f'border-radius:15px; margin:3px; font-size:0.85rem; display:inline-block;">{g}</span>'
                            for g in gaps
                        )
                        st.markdown(f'<div style="line-height:2.2; margin-bottom:1rem;">{gap_html}</div>',
                                    unsafe_allow_html=True)
                    else:
                        st.success("No critical skill gaps detected!")

                    analysis = generate_skill_gap_analysis(domain_for_gap, skills_list, gaps, model=selected_model)
                    st.markdown(
                        f'<div style="background:#1a1d2e; border:1px solid #2d3748; border-radius:12px; '
                        f'padding:1.5rem; color:#e2e8f0; line-height:1.8;">'
                        f'{analysis.replace(chr(10), "<br>")}'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                except Exception as e:
                    st.error(f"Error: {e}")

    # ── Tab 3: Interview Questions ─────────────────────────────────────────────
    with tab3:
        st.subheader("❓ AI-Generated Interview Questions")
        st.markdown("Targeted questions based on candidate profile, domain, and identified gaps.")

        weak_areas_input = st.text_input(
            "Weak areas to probe (comma-separated, optional)",
            value=", ".join(cd.get("skill_gaps", [])[:3]) if cd.get("skill_gaps") else "",
            placeholder="e.g., Docker, leadership, system design",
            key="weak_areas"
        )

        if st.button("❓ Generate Interview Questions", use_container_width=True, key="gen_questions", type="primary"):
            with st.spinner("Generating personalized interview questions..."):
                try:
                    from llm.chains.recruiter_copilot import generate_interview_questions
                    weak_list = [w.strip() for w in weak_areas_input.split(",") if w.strip()]
                    questions = generate_interview_questions(cd, weak_list, model=selected_model)
                    st.markdown(
                        f'<div style="background:#1a1d2e; border:1px solid #2d3748; border-radius:12px; '
                        f'padding:1.5rem; color:#e2e8f0; line-height:2; font-size:0.95rem;">'
                        f'{questions.replace(chr(10), "<br>")}'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                except Exception as e:
                    st.error(f"Error: {e}")

    # ── Tab 4: Bias Review ─────────────────────────────────────────────────────
    with tab4:
        st.subheader("🔎 AI Bias Review")
        st.markdown("AI-powered review of the hiring decision for potential bias or unfairness.")

        fairness_flags = []
        if cd.get("fairness_flag"):
            fairness_flags.append(cd.get("bias_notes", "Bias flag raised"))
        else:
            fairness_flags.append("No automated bias flags raised")

        st.markdown("**Current fairness flags:**")
        for flag in fairness_flags:
            st.markdown(f"- {flag}")

        if st.button("🔎 Generate Bias Review", use_container_width=True, key="gen_bias", type="primary"):
            with st.spinner("Running AI bias review..."):
                try:
                    from llm.chains.recruiter_copilot import generate_bias_review
                    review = generate_bias_review(cd, fairness_flags, model=selected_model)
                    st.markdown(
                        f'<div style="background:#1a1d2e; border:1px solid #2d3748; border-radius:12px; '
                        f'padding:1.5rem; color:#e2e8f0; line-height:1.8;">'
                        f'{review.replace(chr(10), "<br>")}'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                except Exception as e:
                    st.error(f"Error: {e}")

    # ── Bottom: Full Pipeline Button ────────────────────────────────────────
    st.divider()
    with st.expander("⚡ Run Full AI Analysis (All 4 Modules)", expanded=False):
        st.markdown("Run all 4 copilot modules in sequence and export a complete report.")
        if st.button("🚀 Run Full AI Analysis", use_container_width=True, type="primary"):
            results = {}
            with st.spinner("Running full AI analysis..."):
                try:
                    from llm.chains.recruiter_copilot import (
                        generate_candidate_summary,
                        generate_skill_gap_analysis,
                        generate_interview_questions,
                        generate_bias_review,
                    )
                    from ml.resume_parser.semantic_match import get_skill_gap

                    shap_insights = cd.get("shap_insights", [])
                    skills = cd.get("skills", [])
                    gaps = cd.get("skill_gaps", get_skill_gap(skills, cd.get("domain", "General")))
                    weak = gaps[:3]
                    flags = [cd.get("bias_notes", "No flags")] if cd.get("fairness_flag") else ["No flags"]

                    results["summary"] = generate_candidate_summary(cd, shap_insights, model=selected_model)
                    results["skill_gap"] = generate_skill_gap_analysis(cd.get("domain", "General"), skills, gaps, model=selected_model)
                    results["questions"] = generate_interview_questions(cd, weak, model=selected_model)
                    results["bias"] = generate_bias_review(cd, flags, model=selected_model)

                    st.session_state.candidate_data.update({"full_ai_report": results})

                    for title, key in [("📋 Summary", "summary"), ("📚 Skill Gaps", "skill_gap"),
                                       ("❓ Questions", "questions"), ("🔎 Bias Review", "bias")]:
                        st.markdown(f"### {title}")
                        st.markdown(
                            f'<div style="background:#1a1d2e; border:1px solid #2d3748; border-radius:10px; '
                            f'padding:1rem; color:#e2e8f0; line-height:1.7; margin-bottom:1rem;">'
                            f'{results[key].replace(chr(10), "<br>")}'
                            f'</div>',
                            unsafe_allow_html=True
                        )

                except Exception as e:
                    st.error(f"Full analysis error: {e}")
