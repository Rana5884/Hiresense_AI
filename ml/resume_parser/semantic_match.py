"""
HireSense AI — Semantic Matching (Resume ↔ Job Description)
Uses sentence-transformers for cosine similarity.
Falls back to TF-IDF if sentence-transformers not installed.
"""
from typing import List
import numpy as np

_model = None

JOB_DESCRIPTIONS = {
    "Software Engineer": """
        We are looking for a skilled Software Engineer with expertise in Python, Java, or similar languages.
        Experience with REST APIs, Docker, cloud platforms (AWS/GCP), and databases required.
        Strong problem-solving, Git proficiency, and experience with microservices architecture preferred.
    """,
    "Data Scientist": """
        Seeking a Data Scientist with strong background in machine learning, statistics, and data analysis.
        Proficiency in Python, R, TensorFlow or PyTorch, SQL, and data visualization tools required.
        Experience with NLP, deep learning, and deploying ML models to production is a plus.
    """,
    "General": """
        Looking for a motivated professional with strong communication, leadership, and teamwork skills.
        Proficiency in common software tools, project management experience, and adaptability required.
        Problem-solving mindset and ability to work in fast-paced environments is essential.
    """,
}


def _get_model():
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer("all-MiniLM-L6-v2")
        except ImportError:
            _model = "tfidf"
    return _model


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.array(a).flatten()
    b = np.array(b).flatten()
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _tfidf_similarity(text1: str, text2: str) -> float:
    """Fallback TF-IDF cosine similarity."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sk_cos
    try:
        vec = TfidfVectorizer(stop_words="english")
        tfidf = vec.fit_transform([text1, text2])
        return float(sk_cos(tfidf[0], tfidf[1])[0][0])
    except Exception:
        return 0.5  # neutral fallback


def compute_semantic_match(resume_text: str, domain: str = "General") -> float:
    """
    Compute cosine similarity between resume text and JD for the given domain.
    Returns a float between 0.0 and 1.0.
    """
    jd = JOB_DESCRIPTIONS.get(domain, JOB_DESCRIPTIONS["General"])
    model = _get_model()

    if model == "tfidf":
        return round(_tfidf_similarity(resume_text, jd), 4)

    try:
        emb_resume = model.encode([resume_text[:512]])[0]
        emb_jd = model.encode([jd.strip()])[0]
        sim = _cosine_similarity(emb_resume, emb_jd)
        # Sentence-transformer similarities are often 0.2–0.9; normalise to 0–1
        sim = max(0.0, min(1.0, sim))
        return round(sim, 4)
    except Exception:
        return round(_tfidf_similarity(resume_text, jd), 4)


def get_skill_gap(resume_skills: List[str], domain: str = "General") -> List[str]:
    """Return skills in JD that are missing from the resume."""
    from ml.resume_parser.parser import ALL_SKILLS

    domain_keywords = {
        "Software Engineer": ["Python", "Docker", "REST APIs", "AWS", "SQL", "Git"],
        "Data Scientist": ["Python", "Machine Learning", "SQL", "TensorFlow", "Statistics"],
        "General": ["Communication", "Leadership", "Project Management", "Agile"],
    }
    required = domain_keywords.get(domain, domain_keywords["General"])
    resume_lower = {s.lower() for s in resume_skills}
    return [s for s in required if s.lower() not in resume_lower]
