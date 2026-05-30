"""
HireSense AI — Candidates Database Page
"""
import streamlit as st
import pandas as pd


def render():
    st.title("📊 Candidates Database")
    st.markdown("All evaluated candidates with full report history.")
    st.divider()

    try:
        from database.queries.crud import get_all_candidates, get_candidate_full_report
        candidates = get_all_candidates()
    except Exception as e:
        st.error(f"Database error: {e}")
        return

    if not candidates:
        st.info("No candidates evaluated yet. Go through the analysis pipeline to add your first candidate.")
        return

    # Summary metrics
    total = len(candidates)
    strong_hire = sum(1 for c in candidates if c.get("recommendation") and "Strong Hire" in str(c.get("recommendation", "")))
    potential = sum(1 for c in candidates if c.get("recommendation") and "Potential" in str(c.get("recommendation", "")))
    not_rec = sum(1 for c in candidates if c.get("recommendation") and "Not Recommended" in str(c.get("recommendation", "")))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("👥 Total", total)
    c2.metric("✅ Strong Hire", strong_hire)
    c3.metric("🟡 Potential", potential)
    c4.metric("❌ Not Recommended", not_rec)

    st.divider()

    # Filter controls
    col1, col2, col3 = st.columns(3)
    with col1:
        filter_rec = st.multiselect(
            "Filter by Recommendation",
            ["✅ Strong Hire", "🟡 Potential Hire", "🟠 Borderline", "❌ Not Recommended"],
            default=[]
        )
    with col2:
        search_name = st.text_input("Search by Name", placeholder="Type to search...")
    with col3:
        sort_by = st.selectbox("Sort By", ["Created (Newest)", "Score (High→Low)", "Name A→Z"])

    # Build DataFrame
    df = pd.DataFrame(candidates)
    df = df.rename(columns={
        "candidate_id": "ID",
        "name": "Name",
        "domain": "Domain",
        "created_at": "Date",
        "final_score": "Score",
        "recommendation": "Recommendation",
    })

    # Apply filters
    if search_name:
        df = df[df["Name"].str.contains(search_name, case=False, na=False)]
    if filter_rec:
        df = df[df["Recommendation"].isin(filter_rec)]
    if sort_by == "Score (High→Low)":
        df = df.sort_values("Score", ascending=False, na_position="last")
    elif sort_by == "Name A→Z":
        df = df.sort_values("Name")

    st.markdown(f"**Showing {len(df)} candidate(s)**")

    # Styled table
    def color_rec(val):
        if not val:
            return "color: #718096"
        if "Strong" in str(val):
            return "color: #4ade80; font-weight: 600"
        elif "Potential" in str(val):
            return "color: #fbbf24; font-weight: 600"
        elif "Borderline" in str(val):
            return "color: #fb923c; font-weight: 600"
        elif "Not" in str(val):
            return "color: #f87171; font-weight: 600"
        return ""

    def color_score(val):
        if not val:
            return ""
        try:
            v = float(val)
            if v >= 7:
                return "color: #4ade80; font-weight: 600"
            elif v >= 5:
                return "color: #fbbf24"
            else:
                return "color: #f87171"
        except Exception:
            return ""

    display_cols = ["ID", "Name", "Domain", "Score", "Recommendation", "Date"]
    display_df = df[[c for c in display_cols if c in df.columns]]

    if "Score" in display_df.columns:
        display_df = display_df.copy()
        display_df["Score"] = display_df["Score"].apply(
            lambda x: f"{x:.1f}" if pd.notna(x) else "N/A"
        )

    styled = (
        display_df.style
        .applymap(color_rec, subset=["Recommendation"] if "Recommendation" in display_df.columns else [])
        .applymap(color_score, subset=["Score"] if "Score" in display_df.columns else [])
    )

    st.dataframe(styled, use_container_width=True, hide_index=True, height=400)

    # Export
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        csv = display_df.to_csv(index=False)
        st.download_button(
            "⬇️ Export as CSV",
            data=csv,
            file_name="hiresense_candidates.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col_e2:
        if st.button("🗑️ Clear Session", use_container_width=True):
            st.session_state.candidate_data = {}
            st.session_state.analysis_complete = {}
            st.success("Session cleared. Start a new analysis.")

    st.divider()

    # Full report drill-down
    st.subheader("🔍 View Full Report")
    candidate_ids = [c["candidate_id"] for c in candidates if c.get("candidate_id")]
    candidate_names = {c["candidate_id"]: c.get("name", c["candidate_id"]) for c in candidates}

    selected_id = st.selectbox(
        "Select Candidate",
        candidate_ids,
        format_func=lambda x: f"{candidate_names.get(x, x)} ({x})"
    )

    if selected_id and st.button("📋 Load Full Report", use_container_width=True):
        try:
            report = get_candidate_full_report(selected_id)
            _render_full_report(report)
        except Exception as e:
            st.error(f"Could not load report: {e}")


def _render_full_report(report: dict):
    st.divider()
    cand = report.get("candidate", {})
    hiring = report.get("hiring", {})
    resume = report.get("resume", {})
    speech = report.get("speech", {})
    emotion = report.get("emotion", {})
    fairness = report.get("fairness", {})

    st.subheader(f"📋 Full Report — {cand.get('name', 'Unknown')} ({cand.get('candidate_id', '')})")

    tab1, tab2, tab3, tab4 = st.tabs(["🎯 Hiring", "📄 Resume", "🎙️ Speech & Emotion", "⚖️ Fairness"])

    with tab1:
        if hiring:
            rec = hiring.get("recommendation", "N/A")
            color = "#4ade80" if "Strong" in str(rec) else "#fbbf24" if "Potential" in str(rec) else "#f87171"
            st.markdown(
                f'<div style="background:#1a1d2e; border-radius:12px; padding:1.5rem; '
                f'border-left:4px solid {color};">'
                f'<h3 style="color:{color}; margin:0;">{rec}</h3>'
                f'<p style="color:#e2e8f0;">Score: {hiring.get("final_score", "N/A")}/10 | '
                f'Hire Probability: {float(hiring.get("hire_probability", 0)):.1%}</p>'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            st.info("No hiring score recorded.")

    with tab2:
        if resume:
            c1, c2, c3 = st.columns(3)
            c1.metric("Skill Score", f"{resume.get('skill_score', 0):.1f}/10")
            c2.metric("Experience", f"{resume.get('experience_years', 0):.1f} yrs")
            c3.metric("Education", resume.get("education_level", "N/A"))
            skills_str = resume.get("skills", "")
            if skills_str:
                skill_list = skills_str.split("|")
                skill_html = " ".join(
                    f'<span style="background:#1e3a5f; color:#60a5fa; padding:3px 9px; '
                    f'border-radius:12px; margin:2px; font-size:0.8rem; display:inline-block;">{s}</span>'
                    for s in skill_list
                )
                st.markdown(f'<div style="line-height:2;">{skill_html}</div>', unsafe_allow_html=True)
        else:
            st.info("No resume data recorded.")

    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Speech Analysis**")
            if speech:
                st.metric("Clarity", f"{speech.get('speech_clarity', 0):.1f}/10")
                st.metric("Confidence", f"{speech.get('confidence_score', 0):.1f}/10")
                st.metric("Pace", f"{speech.get('speech_pace_wpm', 0):.0f} WPM")
                st.metric("Filler Rate", f"{float(speech.get('filler_word_rate', 0)):.1%}")
            else:
                st.info("No speech data.")
        with col2:
            st.markdown("**Emotion Detection**")
            if emotion:
                st.metric("Dominant", emotion.get("dominant_emotion", "N/A").title())
                st.metric("Happy", f"{float(emotion.get('emotion_happy', 0)):.1%}")
                st.metric("Neutral", f"{float(emotion.get('emotion_neutral', 0)):.1%}")
                st.metric("Anxious", f"{float(emotion.get('emotion_anxious', 0)):.1%}")
            else:
                st.info("No emotion data.")

    with tab4:
        if fairness:
            flag = fairness.get("fairness_flag", 0)
            if flag:
                st.error(f"🚨 Bias Flag: {fairness.get('bias_notes', 'N/A')}")
            else:
                st.success(f"✅ No bias detected — {fairness.get('bias_notes', '')}")
            c1, c2 = st.columns(2)
            c1.metric("Gender", fairness.get("gender", "N/A"))
            c2.metric("Age Group", fairness.get("age_group", "N/A"))
        else:
            st.info("No fairness data recorded.")
