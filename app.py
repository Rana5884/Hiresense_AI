"""
HireSense AI — Main Streamlit Application Entry Point
Run with: streamlit run app.py
"""
import streamlit as st
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

# --- Page Config (MUST be first Streamlit call) ---
st.set_page_config(
    page_title="HireSense AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "HireSense AI — Multimodal Interview Intelligence Platform",
    }
)

# --- Custom CSS ---
st.markdown("""
<style>
    /* Global */
    [data-testid="stAppViewContainer"] {
        background-color: #0e1117;
    }
    [data-testid="stSidebar"] {
        background-color: #1a1d2e;
        border-right: 1px solid #2d3748;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(102,126,234,0.4);
    }
    /* Metric cards */
    [data-testid="metric-container"] {
        background: #1a1d2e;
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 1rem;
    }
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #1a1d2e;
        border-radius: 10px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #a0aec0;
        border-radius: 8px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
    }
    /* Headers */
    h1, h2, h3 { color: #e2e8f0 !important; }
    /* Sidebar nav */
    .sidebar-logo {
        text-align: center;
        padding: 1rem 0;
    }
    /* Success / Warning badges */
    .badge-green {
        background: #1a4731;
        color: #4ade80;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-red {
        background: #4a1728;
        color: #f87171;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-yellow {
        background: #3d2b00;
        color: #fbbf24;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    div[data-testid="stExpander"] {
        background: #1a1d2e;
        border: 1px solid #2d3748;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# --- Initialize DB on startup ---
try:
    from database.models.schema import init_db
    init_db()
except Exception as e:
    st.error(f"Database initialization failed: {e}")

# --- Sidebar Navigation ---
with st.sidebar:
    st.markdown("""
    <div class='sidebar-logo'>
        <h1 style='font-size:2rem; margin:0;'>🧠</h1>
        <h2 style='font-size:1.3rem; margin:0; color:#667eea;'>HireSense AI</h2>
        <p style='font-size:0.75rem; color:#718096; margin:0;'>Multimodal Interview Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "Navigation",
        options=[
            "🏠 Dashboard",
            "📄 Resume Analysis",
            "🎙️ Speech Analysis",
            "😊 Emotion Detection",
            "🎯 Hiring Score",
            "🔍 Explainability",
            "⚖️ Fairness Report",
            "🤖 AI Copilot",
            "📊 Candidates DB",
        ],
        label_visibility="collapsed"
    )

    st.divider()

    # Ollama Status
    with st.expander("⚙️ System Status", expanded=False):
        try:
            from llm.chains.recruiter_copilot import check_ollama_status
            status = check_ollama_status()
            if status["running"]:
                st.success("✅ Ollama Running")
                if status["models"]:
                    st.caption(f"Models: {', '.join(status['models'][:3])}")
            else:
                st.warning("⚠️ Ollama Offline")
                st.caption("AI Copilot will use rule-based fallback")
        except Exception:
            st.warning("⚠️ Ollama Offline")

        # Check model files
        model_path = "ml/hiring_model/hiring_model.pkl"
        if os.path.exists(model_path):
            st.success("✅ ML Model Ready")
        else:
            st.warning("⚠️ ML Model: Not trained")
            if st.button("Train Model", key="train_btn"):
                with st.spinner("Training..."):
                    try:
                        from ml.hiring_model.model import train_model
                        metrics = train_model()
                        st.success(f"Trained! AUC={metrics['roc_auc']:.3f}")
                    except Exception as e:
                        st.error(str(e))

# --- Session State Init ---
if "candidate_data" not in st.session_state:
    st.session_state.candidate_data = {}
if "analysis_complete" not in st.session_state:
    st.session_state.analysis_complete = {}

# --- Page Router ---
clean_page = page.split(" ", 1)[1].strip()

if clean_page == "Dashboard":
    from frontend.pages.dashboard import render
    render()
elif clean_page == "Resume Analysis":
    from frontend.pages.resume_page import render
    render()
elif clean_page == "Speech Analysis":
    from frontend.pages.speech_page import render
    render()
elif clean_page == "Emotion Detection":
    from frontend.pages.emotion_page import render
    render()
elif clean_page == "Hiring Score":
    from frontend.pages.hiring_score_page import render
    render()
elif clean_page == "Explainability":
    from frontend.pages.explainability_page import render
    render()
elif clean_page == "Fairness Report":
    from frontend.pages.fairness_page import render
    render()
elif clean_page == "AI Copilot":
    from frontend.pages.copilot_page import render
    render()
elif clean_page == "Candidates DB":
    from frontend.pages.candidates_db_page import render
    render()
