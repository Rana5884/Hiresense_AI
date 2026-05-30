"""
HireSense AI — Speech Analysis Page
"""
import streamlit as st


def render():
    st.title("🎙️ Speech Analysis")
    st.markdown("Upload an audio/video file or paste a transcript for NLP-based speech intelligence.")
    st.divider()

    tab1, tab2 = st.tabs(["🎵 Upload Audio/Video", "📝 Paste Transcript"])

    with tab1:
        col1, col2 = st.columns([2, 1])
        with col1:
            audio_file = st.file_uploader(
                "Upload Audio or Video",
                type=["mp3", "wav", "mp4", "m4a", "ogg", "flac", "webm"],
                help="Whisper will transcribe and analyze speech"
            )
        with col2:
            model_size = st.selectbox(
                "Whisper Model Size",
                ["tiny", "base", "small"],
                index=1,
                help="Larger = more accurate but slower. 'base' recommended for MVP."
            )
            st.caption("⚡ tiny: fast | base: balanced | small: accurate")

        if audio_file:
            st.audio(audio_file)
            if st.button("🎙️ Transcribe & Analyze", use_container_width=True):
                with st.spinner(f"Transcribing with Whisper ({model_size})... this may take 1-3 minutes"):
                    try:
                        import tempfile, os
                        from ml.speech_analysis.analyzer import analyze_speech

                        with tempfile.NamedTemporaryFile(
                            delete=False, suffix="." + audio_file.name.split(".")[-1]
                        ) as tmp:
                            tmp.write(audio_file.read())
                            tmp_path = tmp.name

                        result = analyze_speech(file_path=tmp_path, model_size=model_size)
                        os.unlink(tmp_path)

                        _display_speech_results(result)
                        _save_to_session(result)

                    except ImportError:
                        st.error("Whisper not installed. Run: `pip install openai-whisper`")
                    except Exception as e:
                        st.error(f"Speech analysis error: {e}")

    with tab2:
        transcript = st.text_area(
            "Paste Interview Transcript",
            height=280,
            placeholder="Paste the full interview transcript here...\n\nExample: 'I have been working as a software engineer for 5 years. I'm confident in Python and cloud technologies...'",
        )

        if st.button("🔍 Analyze Transcript", use_container_width=True, key="analyze_transcript"):
            if not transcript.strip():
                st.warning("Please paste a transcript.")
            else:
                with st.spinner("Analyzing..."):
                    try:
                        from ml.speech_analysis.analyzer import analyze_speech
                        result = analyze_speech(transcript=transcript)
                        _display_speech_results(result)
                        _save_to_session(result)
                    except Exception as e:
                        st.error(f"Error: {e}")


def _display_speech_results(result: dict):
    st.success("✅ Speech analysis complete!")
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎯 Clarity Score", f"{result['speech_clarity']:.1f}/10")
    c2.metric("💬 Confidence", f"{result['confidence_score']:.1f}/10")
    c3.metric("🏃 Pace", f"{result['speech_pace_wpm']:.0f} WPM")
    c4.metric("🔤 Filler Rate", f"{result['filler_word_rate']:.1%}")

    st.divider()

    left, right = st.columns(2)
    with left:
        st.subheader("📈 Speech Metrics Breakdown")
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use("Agg")
        import numpy as np

        categories = ["Clarity", "Confidence", "Pace\n(normalized)", "Fluency"]
        pace_norm = min(result["speech_pace_wpm"] / 180 * 10, 10)
        fluency = max(0, 10 - result["filler_word_rate"] * 100)
        values = [result["speech_clarity"], result["confidence_score"], pace_norm, fluency]

        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#1a1d2e")
        ax.set_facecolor("#0e1117")

        colors = ["#667eea" if v >= 7 else "#fbbf24" if v >= 5 else "#f87171" for v in values]
        bars = ax.bar(categories, values, color=colors, edgecolor="none", width=0.5)
        ax.set_ylim(0, 11)
        ax.axhline(7, color="#4ade80", linestyle="--", alpha=0.5, linewidth=1, label="Good threshold (7)")
        ax.set_ylabel("Score (0-10)", color="white")
        ax.tick_params(colors="white")
        ax.legend(facecolor="#2d3748", labelcolor="white", fontsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                    f"{val:.1f}", ha="center", color="white", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with right:
        st.subheader("💬 Transcript")
        transcript_text = result.get("transcript", "")
        if transcript_text:
            st.markdown(
                f'<div style="background:#1a1d2e; border:1px solid #2d3748; border-radius:10px; '
                f'padding:1rem; max-height:280px; overflow-y:auto; color:#e2e8f0; font-size:0.9rem; '
                f'line-height:1.6;">{transcript_text}</div>',
                unsafe_allow_html=True
            )
            st.caption(f"Word count: {result.get('word_count', 0)}")
        else:
            st.info("No transcript available.")

    # Pace interpretation
    pace = result["speech_pace_wpm"]
    if pace < 110:
        st.warning(f"🐢 Speaking pace ({pace:.0f} WPM) is slow. Optimal: 130-160 WPM.")
    elif pace > 170:
        st.warning(f"⚡ Speaking pace ({pace:.0f} WPM) is fast. Optimal: 130-160 WPM.")
    else:
        st.success(f"✅ Speaking pace ({pace:.0f} WPM) is in the ideal range (130-160 WPM).")

    # Filler word interpretation
    fr = result["filler_word_rate"]
    if fr > 0.08:
        st.warning(f"⚠️ High filler word rate ({fr:.1%}). Consider focused communication practice.")
    elif fr > 0.04:
        st.info(f"🟡 Moderate filler word rate ({fr:.1%}).")
    else:
        st.success(f"✅ Low filler word rate ({fr:.1%}). Clean and articulate delivery.")


def _save_to_session(result: dict):
    cd = st.session_state.candidate_data
    cd.update({
        "transcript": result.get("transcript", ""),
        "speech_clarity": result.get("speech_clarity", 5),
        "speech_pace_wpm": result.get("speech_pace_wpm", 130),
        "filler_word_rate": result.get("filler_word_rate", 0.05),
        "confidence_score": result.get("confidence_score", 5),
    })
    st.session_state.analysis_complete["speech"] = True

    cid = cd.get("candidate_id")
    if cid:
        try:
            from database.queries.crud import save_speech_analysis
            save_speech_analysis(
                cid, result.get("transcript", ""),
                result.get("speech_clarity", 5), result.get("speech_pace_wpm", 130),
                result.get("filler_word_rate", 0.05), result.get("confidence_score", 5)
            )
        except Exception:
            pass
