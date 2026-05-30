"""
HireSense AI — Emotion Detection Page
"""
import streamlit as st
import numpy as np


def render():
    st.title("😊 Emotion Detection")
    st.markdown("Frame-by-frame facial emotion analysis using DeepFace (CPU-compatible).")
    st.divider()

    tab1, tab2, tab3 = st.tabs(["🎬 Upload Video", "📸 Upload Image", "🎲 Demo (Synthetic)"])

    with tab1:
        st.info("⏱️ **Note:** Frame-by-frame analysis is slow on CPU (~2-5 sec/frame). A 1-min video at 1 FPS = ~60 frames ≈ 5-10 minutes.")

        col1, col2 = st.columns([2, 1])
        with col1:
            video_file = st.file_uploader(
                "Upload Interview Video",
                type=["mp4", "avi", "mov", "mkv", "webm"],
                help="Video will be analyzed frame-by-frame"
            )
        with col2:
            sample_rate = st.slider(
                "Sample every N frames",
                min_value=15, max_value=90, value=30,
                help="Higher = fewer frames analyzed = faster but less accurate"
            )
            st.caption(f"~{30 // sample_rate * 2} fps video → {30 // sample_rate} frames/sec analyzed")

        if video_file:
            st.video(video_file)
            if st.button("😊 Analyze Emotions", use_container_width=True, key="analyze_video"):
                import tempfile, os
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                    tmp.write(video_file.read())
                    tmp_path = tmp.name

                progress_bar = st.progress(0, text="Extracting frames...")
                status_text = st.empty()

                try:
                    from ml.emotion_detection.detector import extract_frames, analyze_video_emotions

                    frames = extract_frames(tmp_path, sample_rate)
                    total = len(frames)
                    status_text.info(f"Analyzing {total} frames...")

                    def update_progress(current, total_f):
                        pct = current / max(total_f, 1)
                        progress_bar.progress(pct, text=f"Analyzing frame {current}/{total_f}")

                    result = analyze_video_emotions(
                        frames=frames,
                        progress_callback=update_progress
                    )
                    os.unlink(tmp_path)
                    progress_bar.progress(1.0, text="Complete!")
                    _display_emotion_results(result)
                    _save_to_session(result)

                except ImportError as e:
                    st.error(f"Missing dependency: {e}\n\nInstall: `pip install deepface opencv-python`")
                except Exception as e:
                    st.error(f"Emotion detection error: {e}")

    with tab2:
        img_file = st.file_uploader(
            "Upload Candidate Photo / Screenshot",
            type=["jpg", "jpeg", "png", "webp"],
            help="Single image emotion analysis"
        )
        if img_file:
            st.image(img_file, width=300)
            if st.button("😊 Analyze Image Emotion", use_container_width=True, key="analyze_img"):
                import tempfile, os
                with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                    tmp.write(img_file.read())
                    tmp_path = tmp.name
                with st.spinner("Analyzing emotion..."):
                    try:
                        from ml.emotion_detection.detector import analyze_image_emotion
                        result = analyze_image_emotion(tmp_path)
                        os.unlink(tmp_path)
                        _display_emotion_results(result)
                        _save_to_session(result)
                    except Exception as e:
                        st.error(f"Error: {e}")

    with tab3:
        st.info("Use this if you don't have a video/image ready. Generates realistic synthetic emotion data.")
        col1, col2 = st.columns(2)
        with col1:
            dominant = st.selectbox("Dominant Emotion", ["happy", "neutral", "anxious", "confident"])
        with col2:
            variability = st.slider("Emotion Variability", 0.1, 0.5, 0.2)

        if st.button("🎲 Generate Demo Emotions", use_container_width=True):
            rng = np.random.default_rng(42)
            base = {"happy": 0.1, "neutral": 0.5, "anxious": 0.2, "angry": 0.1, "sad": 0.1}
            base[dominant] += 0.3
            total = sum(base.values())
            normalized = {k: round(v / total + rng.uniform(-variability, variability) * 0.1, 3)
                          for k, v in base.items()}
            normalized = {k: max(0, v) for k, v in normalized.items()}
            total = sum(normalized.values())
            normalized = {k: round(v / total, 3) for k, v in normalized.items()}

            result = {
                "dominant_emotion": dominant,
                "emotion_happy": normalized.get("happy", 0.2),
                "emotion_neutral": normalized.get("neutral", 0.4),
                "emotion_anxious": normalized.get("anxious", 0.2),
                "emotion_sad": normalized.get("sad", 0.1),
                "emotion_angry": normalized.get("angry", 0.1),
                "frame_count": 45,
            }
            _display_emotion_results(result)
            _save_to_session(result)


def _display_emotion_results(result: dict):
    st.success("✅ Emotion analysis complete!")
    st.divider()

    dominant = result.get("dominant_emotion", "neutral")
    emotion_icons = {"happy": "😊", "neutral": "😐", "anxious": "😰", "angry": "😠", "sad": "😢", "confident": "💪"}
    icon = emotion_icons.get(dominant, "🤔")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{icon} Dominant", dominant.title())
    c2.metric("😊 Happy", f"{result.get('emotion_happy', 0):.1%}")
    c3.metric("😐 Neutral", f"{result.get('emotion_neutral', 0):.1%}")
    c4.metric("😰 Anxious", f"{result.get('emotion_anxious', 0):.1%}")

    if result.get("frame_count"):
        st.caption(f"Analyzed {result['frame_count']} frames")

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("📊 Emotion Distribution")
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use("Agg")

        emotions = {
            "Happy": result.get("emotion_happy", 0),
            "Neutral": result.get("emotion_neutral", 0),
            "Anxious": result.get("emotion_anxious", 0),
            "Sad": result.get("emotion_sad", 0),
            "Angry": result.get("emotion_angry", 0),
        }
        labels = list(emotions.keys())
        sizes = [max(v, 0.001) for v in emotions.values()]
        colors = ["#4ade80", "#60a5fa", "#fbbf24", "#a78bfa", "#f87171"]

        fig, ax = plt.subplots(figsize=(5, 5))
        fig.patch.set_facecolor("#1a1d2e")
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors,
            autopct=lambda p: f"{p:.1f}%" if p > 3 else "",
            startangle=90,
            wedgeprops={"edgecolor": "#0e1117", "linewidth": 2}
        )
        for t in texts + autotexts:
            t.set_color("white")
            t.set_fontsize(9)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with right:
        st.subheader("🎯 Interpretation")
        em_score = result.get("emotion_happy", 0) + result.get("emotion_neutral", 0) * 0.5
        em_score -= result.get("emotion_anxious", 0) * 0.8 + result.get("emotion_angry", 0) * 1.2

        if dominant in ["happy", "confident"]:
            st.success("✅ **Positive engagement** — Candidate appears enthusiastic and engaged.")
        elif dominant == "neutral":
            st.info("ℹ️ **Composed demeanor** — Professional and controlled expression.")
        elif dominant == "anxious":
            st.warning("⚠️ **Signs of anxiety** — May indicate nervousness; consider providing comfort.")
        else:
            st.warning(f"⚠️ **{dominant.title()} expression** — Monitor behavioral cues carefully.")

        st.markdown("---")
        st.markdown("**Emotional Intelligence Score**")
        score = max(1, min(10, 5 + em_score * 10))
        st.progress(score / 10, text=f"EI Score: {score:.1f}/10")

        if result.get("frame_count", 0) > 20:
            st.caption(f"Based on {result['frame_count']} analyzed frames")


def _save_to_session(result: dict):
    cd = st.session_state.candidate_data
    cd.update({
        "dominant_emotion": result.get("dominant_emotion", "neutral"),
        "emotion_happy": result.get("emotion_happy", 0.3),
        "emotion_neutral": result.get("emotion_neutral", 0.5),
        "emotion_anxious": result.get("emotion_anxious", 0.1),
        "emotion_sad": result.get("emotion_sad", 0.05),
        "emotion_angry": result.get("emotion_angry", 0.05),
    })
    st.session_state.analysis_complete["emotion"] = True

    cid = cd.get("candidate_id")
    if cid:
        try:
            from database.queries.crud import save_emotion_analysis
            save_emotion_analysis(
                cid,
                result.get("dominant_emotion", "neutral"),
                result.get("emotion_happy", 0), result.get("emotion_neutral", 0),
                result.get("emotion_anxious", 0), result.get("emotion_sad", 0),
                result.get("emotion_angry", 0), result.get("frame_count", 0)
            )
        except Exception:
            pass
