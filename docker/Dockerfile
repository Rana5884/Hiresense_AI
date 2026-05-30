
# ─── HireSense AI — Hugging Face Spaces Dockerfile ──────────────────────────
# HF Spaces uses Docker SDK. Port must be 7860. /root is read-only.
# All writable paths must point to /tmp.
 
FROM python:3.11-slim
 
# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsm6 \
    libxext6 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    gcc \
    g++ \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*
 
# ── Set writable cache paths (HF Spaces /root is read-only) ──────────────────
ENV HOME=/tmp
ENV HF_HOME=/tmp/huggingface
ENV TRANSFORMERS_CACHE=/tmp/huggingface/transformers
ENV SENTENCE_TRANSFORMERS_HOME=/tmp/sentence_transformers
ENV XDG_CACHE_HOME=/tmp/.cache
ENV STREAMLIT_CONFIG_DIR=/tmp/.streamlit
ENV MPLCONFIGDIR=/tmp/matplotlib
ENV NUMBA_CACHE_DIR=/tmp/numba_cache
 
# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app
 
# ── Install Python dependencies ───────────────────────────────────────────────
COPY requirements_hf.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements_hf.txt
 
# ── Copy project files ────────────────────────────────────────────────────────
COPY . .
 
# ── Streamlit config (disable telemetry, set port) ────────────────────────────
RUN mkdir -p /tmp/.streamlit && \
    echo '[general]\nemail = ""\n' > /tmp/.streamlit/credentials.toml && \
    echo '[server]\nport = 7860\naddress = "0.0.0.0"\nheadless = true\nenableCORS = false\nenableXsrfProtection = false\n[browser]\ngatherUsageStats = false\n' > /tmp/.streamlit/config.toml
 
# ── Pre-generate synthetic data and train model at build time ─────────────────
RUN python hf_deploy/setup.py
 
# ── Expose HF Spaces port ─────────────────────────────────────────────────────
EXPOSE 7860
 
# ── Health check ─────────────────────────────────────────────────────────────
HEALTHCHECK CMD curl --fail http://localhost:7860/_stcore/health || exit 1
 
# ── Launch ───────────────────────────────────────────────────────────────────
CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]