"""
HireSense AI — Resume Analysis Page
"""
import streamlit as st
import os
import tempfile


def render():
    st.title("📄 Resume Analysis")
    st.markdown("Upload a candidate's resume (PDF) or paste raw text for NLP-based parsing.")
    st.divider()

    tab1, tab2 = st.tabs(["📁 Upload PDF", "📝 Paste Text"])

    with tab1:
        col1, col2 = st.columns([1, 1])
        with col1:
            uploaded_file = st.file_uploader(
                "Upload Resume (PDF)",
                type=["pdf"],
                help="Supports standard PDF resumes"
            )

        with col2:
            domain = st.selectbox(
                "Target Role Domain",
                ["Software Engineer", "Data Scientist", "General"],
                help="Select the job domain for semantic matching"
            )
            candidate_name_override = st.text_input("Candidate Name (optional override)")
            candidate_email_override = st.text_input("Email (optional override)")

        if uploaded_file:
            if st.button("🔍 Analyze Resume", key="analyze_pdf", use_container_width=True):
                with st.spinner("Parsing resume..."):
                    try:
                        from ml.resume_parser.parser import parse_resume
                        from ml.resume_parser.semantic_match import compute_semantic_match, get_skill_gap

                        # Save to temp file
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(uploaded_file.read())
                            tmp_path = tmp.name

                        result = parse_resume(tmp_path)
                        os.unlink(tmp_path)

                        # Override name/email if provided
                        if candidate_name_override:
                            result["name"] = candidate_name_override
                        if candidate_email_override:
                            result["email"] = candidate_email_override

                        result["domain"] = domain

                        # Semantic match
                        semantic_score = compute_semantic_match(result["raw_text"], domain)
                        result["semantic_match_score"] = semantic_score

                        skill_gaps = get_skill_gap(result["skills"], domain)
                        result["skill_gaps"] = skill_gaps

                        _display_resume_results(result)
                        _save_to_session(result)

                    except Exception as e:
                        st.error(f"Error parsing resume: {e}")
                        st.info("Make sure PyMuPDF is installed: `pip install pymupdf`")

    with tab2:
        col1, col2 = st.columns([2, 1])
        with col1:
            raw_text = st.text_area(
                "Paste Resume Text",
                height=300,
                placeholder="Paste the full text of the resume here...",
            )
        with col2:
            domain2 = st.selectbox(
                "Target Role Domain",
                ["Software Engineer", "Data Scientist", "General"],
                key="domain2"
            )
            name2 = st.text_input("Candidate Name", key="name2")
            email2 = st.text_input("Email", key="email2")

        if st.button("🔍 Analyze Text", key="analyze_text", use_container_width=True):
            if not raw_text.strip():
                st.warning("Please paste resume text first.")
            else:
                with st.spinner("Parsing..."):
                    try:
                        from ml.resume_parser.parser import parse_resume_from_text
                        from ml.resume_parser.semantic_match import compute_semantic_match, get_skill_gap

                        result = parse_resume_from_text(raw_text)
                        if name2:
                            result["name"] = name2
                        if email2:
                            result["email"] = email2
                        result["domain"] = domain2

                        semantic_score = compute_semantic_match(raw_text, domain2)
                        result["semantic_match_score"] = semantic_score
                        result["skill_gaps"] = get_skill_gap(result["skills"], domain2)

                        _display_resume_results(result)
                        _save_to_session(result)

                    except Exception as e:
                        st.error(f"Error: {e}")


def _display_resume_results(result: dict):
    st.success("✅ Resume analyzed successfully!")
    st.divider()

    # Top metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎯 Skill Score", f"{result['skill_score']:.1f}/10")
    c2.metric("💼 Experience", f"{result['experience_years']:.1f} yrs")
    c3.metric("🎓 Education", result['education_level'])
    c4.metric("🔗 JD Match", f"{result['semantic_match_score']:.1%}")

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("✅ Detected Skills")
        if result["skills"]:
            skill_html = " ".join(
                f'<span style="background:#1e3a5f; color:#60a5fa; padding:4px 10px; '
                f'border-radius:15px; margin:3px; font-size:0.85rem; display:inline-block;">{s}</span>'
                for s in result["skills"]
            )
            st.markdown(f'<div style="line-height:2.2;">{skill_html}</div>', unsafe_allow_html=True)
        else:
            st.info("No skills detected. Try adding more technical keywords.")

    with right:
        st.subheader("⚠️ Skill Gaps")
        gaps = result.get("skill_gaps", [])
        if gaps:
            gap_html = " ".join(
                f'<span style="background:#3d1515; color:#f87171; padding:4px 10px; '
                f'border-radius:15px; margin:3px; font-size:0.85rem; display:inline-block;">{g}</span>'
                for g in gaps
            )
            st.markdown(f'<div style="line-height:2.2;">{gap_html}</div>', unsafe_allow_html=True)
        else:
            st.success("No major skill gaps for this domain!")

    with st.expander("📃 Raw Extracted Text", expanded=False):
        st.text(result.get("raw_text", "")[:3000])


def _save_to_session(result: dict):
    """Save parsed resume data to session state."""
    cd = st.session_state.candidate_data
    cd.update({
        "name": result.get("name", "Unknown"),
        "email": result.get("email", ""),
        "domain": result.get("domain", "General"),
        "skills": result.get("skills", []),
        "skill_score": result.get("skill_score", 0),
        "experience_years": result.get("experience_years", 0),
        "education_level": result.get("education_level", "Not specified"),
        "edu_score": result.get("edu_score", 1),
        "semantic_match_score": result.get("semantic_match_score", 0.5),
        "raw_resume_text": result.get("raw_text", ""),
        "skill_gaps": result.get("skill_gaps", []),
    })
    st.session_state.analysis_complete["resume"] = True

    # Save to DB
    try:
        from database.queries.crud import upsert_candidate, save_resume_analysis
        cid = upsert_candidate(cd["name"], cd["email"], cd["domain"])
        cd["candidate_id"] = cid
        save_resume_analysis(
            cid, result.get("raw_text", ""), result.get("skills", []),
            result.get("experience_years", 0), result.get("education_level", ""),
            result.get("skill_score", 0), result.get("edu_score", 1)
        )
        st.info(f"💾 Saved to database (ID: {cid})")
    except Exception as e:
        st.warning(f"Could not save to DB: {e}")
