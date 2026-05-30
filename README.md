# 🧠 HireSense AI
### Multimodal Interview Intelligence Platform — Streamlit MVP

> An end-to-end AI hiring intelligence system that analyzes resumes, speech, and facial emotions to generate explainable, fair hiring recommendations.

---

## 🏗️ Architecture Overview

```
HireSense-AI/
├── app.py                        ← Streamlit entry point
├── frontend/
│   ├── pages/                    ← 8 Streamlit pages
│   │   ├── dashboard.py          ← Home + pipeline overview
│   │   ├── resume_page.py        ← PDF upload + NLP parsing
│   │   ├── speech_page.py        ← Whisper transcription + analysis
│   │   ├── emotion_page.py       ← DeepFace frame-by-frame detection
│   │   ├── hiring_score_page.py  ← XGBoost prediction + gauge chart
│   │   ├── explainability_page.py← SHAP waterfall + feature importance
│   │   ├── fairness_page.py      ← Demographic parity + bias flags
│   │   ├── copilot_page.py       ← Ollama AI summary/questions/review
│   │   └── candidates_db_page.py ← SQLite history + export
│   ├── components/               ← Reusable UI components (future)
│   └── services/                 ← Frontend service layer (future)
├── ml/
│   ├── resume_parser/
│   │   ├── parser.py             ← PyMuPDF + regex skill/edu/exp extraction
│   │   └── semantic_match.py     ← Sentence Transformers JD similarity
│   ├── speech_analysis/
│   │   └── analyzer.py           ← Whisper + clarity/confidence/pace metrics
│   ├── emotion_detection/
│   │   └── detector.py           ← DeepFace frame-by-frame CPU analysis
│   ├── hiring_model/
│   │   └── model.py              ← XGBoost train/predict/feature importance
│   ├── explainability/
│   │   └── shap_explainer.py     ← SHAP values + waterfall/importance plots
│   └── fairness/
│       └── fairness_analyzer.py  ← Demographic parity + disparate impact
├── llm/
│   ├── prompts/templates.py      ← Prompt templates for all copilot modes
│   └── chains/recruiter_copilot.py ← Ollama API + rule-based fallback
├── database/
│   ├── models/schema.py          ← SQLite schema + init
│   └── queries/crud.py           ← CRUD helpers
├── data/
│   ├── raw/
│   │   ├── generate_synthetic_data.py
│   │   └── synthetic_candidates.csv  ← 1,000 generated records
│   └── hiresense.db              ← SQLite database (auto-created)
├── backend/
│   ├── main.py                   ← FastAPI stub (future REST API)
│   └── config/settings.py        ← App configuration
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml        ← App + Ollama services
├── tests/test_pipeline.py        ← pytest suite (7 test classes)
├── notebooks/exploration.ipynb   ← EDA + model analysis
└── requirements.txt
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone <repo-url>
cd HireSense-AI

# Create virtual environment
python -m venv venv
source venv/bin/activate      # Linux/Mac
# venv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate Synthetic Data & Train Model

```bash
python data/raw/generate_synthetic_data.py
python -c "from ml.hiring_model.model import train_model; train_model()"
```

### 3. (Optional) Set up Ollama for AI Copilot

```bash
# Install Ollama: https://ollama.ai
ollama serve                  # Start Ollama server
ollama pull llama3            # Pull default model (~4GB)
```

### 4. Run Streamlit App

```bash
streamlit run app.py
```

Open: **http://localhost:8501**

---

## 🐳 Docker Deployment

```bash
cd docker
docker-compose up --build
```

This starts:
- `hiresense-app` on port **8501** (Streamlit)
- `hiresense-ollama` on port **11434** (Ollama LLM)

After startup, pull an LLM model:
```bash
docker exec hiresense-ollama ollama pull llama3
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v --tb=short
```

Test coverage includes:
- ✅ Resume parser (skills, experience, education, email extraction)
- ✅ Speech analysis (clarity, confidence, filler word rate)
- ✅ Emotion aggregation and dominant emotion detection
- ✅ XGBoost training, strong hire prediction, weak candidate prediction
- ✅ Fairness: demographic parity, disparate impact, single candidate flag
- ✅ Database: init, upsert, query

---

## 📊 Pipeline Walkthrough

| Step | Page | What Happens |
|------|------|-------------|
| 1 | 📄 Resume Analysis | Upload PDF or paste text → extract skills, experience, education + semantic JD match |
| 2 | 🎙️ Speech Analysis | Upload audio/video → Whisper transcription → clarity, pace, filler rate, confidence |
| 3 | 😊 Emotion Detection | Upload video/image → DeepFace frame-by-frame → happy/neutral/anxious distribution |
| 4 | 🎯 Hiring Score | All features → XGBoost → final score + hire probability + gauge chart |
| 5 | 🔍 Explainability | SHAP waterfall → per-candidate feature contributions + plain-language explanation |
| 6 | ⚖️ Fairness Report | Demographic parity check + disparate impact ratio (80% rule) |
| 7 | 🤖 AI Copilot | Ollama LLM → candidate summary, skill gap analysis, interview questions, bias review |
| 8 | 📊 Candidates DB | SQLite-backed history → filter, sort, export CSV, full drill-down report |

---

## 🤖 ML Model Details

| Component | Method | Notes |
|-----------|--------|-------|
| Resume Parser | Regex + skill taxonomy | 60+ skills, PyMuPDF for PDF |
| Semantic Match | `all-MiniLM-L6-v2` | Falls back to TF-IDF |
| Speech Transcription | OpenAI Whisper | `base` model default |
| Emotion Detection | DeepFace | Frame-by-frame, CPU-compatible |
| Hiring Model | XGBoost | AUC ~0.91 on synthetic data |
| Explainability | SHAP TreeExplainer | Falls back to feature importance proxy |
| Fairness | Demographic parity | Gender + age group checks |
| AI Copilot | Ollama (local) | Rule-based fallback if offline |

---

## ⚙️ Configuration

Edit `backend/config/settings.py` or set environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `WHISPER_MODEL_SIZE` | `base` | `tiny` / `base` / `small` / `medium` |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3` | LLM model name |
| `EMOTION_SAMPLE_RATE` | `30` | Analyze every Nth video frame |

---

## 📦 Key Dependencies

```
streamlit          → UI framework
pymupdf            → PDF text extraction
sentence-transformers → Semantic similarity
openai-whisper     → Speech transcription
deepface           → Facial emotion detection
opencv-python      → Video frame extraction
xgboost            → Hiring prediction model
shap               → Explainability
fairlearn          → Bias detection
sqlite3            → Candidate storage (built-in)
```

---

## ⚠️ Performance Notes

- **Emotion detection** is CPU-bound. A 1-minute video at default settings (~60 frames) takes ~5-10 minutes on CPU. Reduce sample rate or use GPU for production.
- **Whisper** downloads ~150MB (base model) on first run.
- **Sentence Transformers** downloads ~90MB (MiniLM) on first run.
- **Ollama** requires ~4GB disk per model. Falls back to rule-based responses if offline.

---

## 🗺️ Roadmap

- [ ] FastAPI REST API (backend/main.py stub ready)
- [ ] GPU support for DeepFace (CUDA)
- [ ] Real interview dataset integration
- [ ] Candidate comparison view
- [ ] PDF report export
- [ ] Auth & multi-recruiter support

---

## 📄 License

MIT — Built for educational and research purposes. Not for production hiring without human oversight.
