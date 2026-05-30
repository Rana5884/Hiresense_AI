"""
HireSense AI — HF Spaces Build-Time Setup
Runs inside Docker at build time to:
1. Generate synthetic training data
2. Train XGBoost hiring model
3. Initialize SQLite database
4. Pre-create /tmp directories needed at runtime
"""
import os
import sys
import random
import numpy as np
import pandas as pd
 
# Add project root to path
sys.path.insert(0, "/app")
 
print("=" * 60)
print("HireSense AI — HF Spaces Setup")
print("=" * 60)
 
# ── 1. Ensure directories exist ──────────────────────────────────────────────
dirs_to_create = [
    "/tmp/.streamlit",
    "/tmp/huggingface",
    "/tmp/sentence_transformers",
    "/tmp/.cache",
    "/tmp/matplotlib",
    "/tmp/numba_cache",
    "/app/data/raw",
    "/app/data/processed",
    "/app/data/embeddings",
    "/app/ml/hiring_model",
]
for d in dirs_to_create:
    os.makedirs(d, exist_ok=True)
print("✅ Directories created")
 
# ── 2. Generate synthetic data ───────────────────────────────────────────────
print("\n[1/3] Generating synthetic training data...")
random.seed(42)
np.random.seed(42)
 
DOMAINS = ["Software Engineer", "Data Scientist", "General"]
SKILLS_MAP = {
    "Software Engineer": ["Python", "Java", "React", "Node.js", "Docker", "Kubernetes", "AWS", "Git", "SQL", "REST APIs"],
    "Data Scientist": ["Python", "R", "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "SQL", "Tableau", "Statistics", "NLP"],
    "General": ["Communication", "Leadership", "Project Management", "Excel", "PowerPoint", "Teamwork", "Problem Solving", "SQL", "Python", "Agile"],
}
NAMES = ["Alice Johnson", "Bob Smith", "Carol Williams", "David Brown", "Eva Martinez",
         "Frank Lee", "Grace Kim", "Henry Patel", "Irene Chen", "James Wilson"]
 
records = []
for i in range(1000):
    domain = random.choice(DOMAINS)
    skills_pool = SKILLS_MAP[domain]
    n_skills = random.randint(3, 8)
    skills = random.sample(skills_pool, n_skills)
    skill_score = round(n_skills / len(skills_pool) * 10, 2)
    exp_years = round(random.uniform(0, 15), 1)
    edu = random.choice(["High School", "Bachelor's", "Master's", "PhD"])
    edu_score = {"High School": 1, "Bachelor's": 2, "Master's": 3, "PhD": 4}[edu]
    sp_clarity = round(random.uniform(3, 10), 2)
    conf = round(random.uniform(3, 10), 2)
    sp_pace = round(random.uniform(100, 180), 1)
    filler = round(random.uniform(0, 0.15), 3)
    em_h = round(random.uniform(0, 0.5), 3)
    em_n = round(random.uniform(0.2, 0.6), 3)
    em_a = round(random.uniform(0, 0.3), 3)
    sem = round(random.uniform(0.3, 0.95), 3)
    gender = random.choice(["Male", "Female", "Non-binary"])
    age = random.choice(["18-25", "26-35", "36-45", "46+"])
    base = (skill_score * 0.25 + min(exp_years / 15, 1) * 10 * 0.20 +
            edu_score / 4 * 10 * 0.10 + sp_clarity * 0.15 +
            conf * 0.15 + sem * 10 * 0.15)
    hired = 1 if base + np.random.normal(0, 0.5) >= 6.5 else 0
    name = NAMES[i % len(NAMES)] + f" {i}"
    records.append({
        "candidate_id": f"C{str(i+1).zfill(4)}", "name": name,
        "email": name.lower().replace(" ", ".") + "@example.com",
        "domain": domain, "skills": "|".join(skills), "skill_score": skill_score,
        "experience_years": exp_years, "edu_score": edu_score, "education_level": edu,
        "speech_clarity": sp_clarity, "speech_pace_wpm": sp_pace, "filler_word_rate": filler,
        "confidence_score": conf, "emotion_happy": em_h, "emotion_neutral": em_n,
        "emotion_anxious": em_a, "semantic_match_score": sem,
        "gender": gender, "age_group": age, "hired": hired,
    })
 
df = pd.DataFrame(records)
df.to_csv("/app/data/raw/synthetic_candidates.csv", index=False)
print(f"   ✅ Generated {len(df)} records (hire rate: {df.hired.mean():.2%})")
 
# ── 3. Train XGBoost model ────────────────────────────────────────────────────
print("\n[2/3] Training XGBoost hiring model...")
try:
    from ml.hiring_model.model import train_model
    metrics = train_model(
        data_path="/app/data/raw/synthetic_candidates.csv",
        save_path="/app/ml/hiring_model/hiring_model.pkl"
    )
    print(f"   ✅ Model trained — Accuracy: {metrics['accuracy']:.3f} | AUC: {metrics['roc_auc']:.3f}")
except Exception as e:
    print(f"   ⚠️  Model training failed (will retry at runtime): {e}")
 
# ── 4. Initialize SQLite database ─────────────────────────────────────────────
print("\n[3/3] Initializing SQLite database...")
try:
    # Point DB to writable /tmp on HF Spaces
    os.environ["HIRESENSE_DB_PATH"] = "/tmp/hiresense.db"
    from database.models.schema import init_db
    init_db()
    print("   ✅ Database initialized at /tmp/hiresense.db")
except Exception as e:
    print(f"   ⚠️  DB init will run at startup: {e}")
 
print("\n" + "=" * 60)
print("✅ HF Spaces setup complete!")
print("=" * 60)
 