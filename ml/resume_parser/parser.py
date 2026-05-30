"""
HireSense AI — Resume Parser
Uses PyMuPDF for PDF text extraction + regex/spaCy-lite for field extraction.
"""
import re
import os
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Skill taxonomy
# ---------------------------------------------------------------------------
ALL_SKILLS = [
    # Programming
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "Go", "Rust", "R", "Scala",
    # Web
    "React", "Angular", "Vue", "Node.js", "Django", "FastAPI", "Flask", "HTML", "CSS",
    # Data / ML
    "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "Keras", "Scikit-learn",
    "NLP", "Computer Vision", "Pandas", "NumPy", "Matplotlib", "Tableau", "Power BI",
    # Cloud / DevOps
    "AWS", "GCP", "Azure", "Docker", "Kubernetes", "Terraform", "CI/CD", "GitHub Actions",
    # Databases
    "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Elasticsearch",
    # Soft skills
    "Leadership", "Communication", "Teamwork", "Problem Solving", "Agile", "Scrum",
    "Project Management", "REST APIs", "Git", "Linux",
]

EDUCATION_KEYWORDS = {
    "PhD": 4, "Doctorate": 4, "Doctor": 4,
    "Master": 3, "M.S": 3, "M.Tech": 3, "MBA": 3, "M.Sc": 3,
    "Bachelor": 2, "B.S": 2, "B.Tech": 2, "B.E": 2, "B.Sc": 2, "Undergraduate": 2,
    "High School": 1, "Diploma": 1,
}

FILLER_WORDS = ["um", "uh", "like", "you know", "basically", "literally", "actually", "sort of", "kind of"]


def extract_text_from_pdf(file_path: str) -> str:
    """Extract raw text from a PDF file using PyMuPDF."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(file_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text.strip()
    except ImportError:
        return _fallback_pdf_text(file_path)
    except Exception as e:
        return f"[PDF extraction error: {e}]"


def _fallback_pdf_text(file_path: str) -> str:
    """Fallback: try pdfminer if PyMuPDF not available."""
    try:
        from pdfminer.high_level import extract_text
        return extract_text(file_path)
    except Exception:
        return "[Could not extract PDF text. Please install pymupdf: pip install pymupdf]"


def extract_skills(text: str) -> List[str]:
    """Match skills from taxonomy against resume text (case-insensitive)."""
    found = []
    text_lower = text.lower()
    for skill in ALL_SKILLS:
        if skill.lower() in text_lower:
            found.append(skill)
    return found


def extract_experience_years(text: str) -> float:
    """Heuristic: look for explicit 'X years' mentions or count job date ranges."""
    # Pattern: "5 years", "3+ years", "over 7 years"
    patterns = [
        r'(\d+)\+?\s*years?\s+of\s+experience',
        r'(\d+)\+?\s*years?\s+experience',
        r'experience\s+of\s+(\d+)\+?\s*years?',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return float(m.group(1))

    # Fallback: count date ranges like "2018 – 2022"
    year_ranges = re.findall(r'(20\d{2}|19\d{2})\s*[-–—]\s*(20\d{2}|present|current)', text, re.IGNORECASE)
    total = 0.0
    import datetime
    current_year = datetime.datetime.now().year
    for start, end in year_ranges:
        try:
            s = int(start)
            e = current_year if end.lower() in ("present", "current") else int(end)
            total += max(0, e - s)
        except ValueError:
            pass
    return min(total, 30.0)  # cap at 30


def extract_education(text: str) -> Tuple[str, int]:
    """Return (education_label, numeric_score)."""
    for keyword, score in EDUCATION_KEYWORDS.items():
        if keyword.lower() in text.lower():
            return keyword, score
    return "Not specified", 1


def extract_name_email(text: str) -> Tuple[str, str]:
    """Best-effort name and email extraction."""
    email_match = re.search(r'[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}', text)
    email = email_match.group(0) if email_match else "unknown@example.com"

    # Take first non-empty line as name heuristic
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    name = lines[0] if lines else "Unknown Candidate"
    # Remove email if it bled into the name line
    name = re.sub(r'[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}', '', name).strip()
    name = name[:60]  # truncate
    return name, email


def parse_resume(file_path: str) -> Dict:
    """Full resume parsing pipeline. Returns structured dict."""
    raw_text = extract_text_from_pdf(file_path)
    skills = extract_skills(raw_text)
    exp_years = extract_experience_years(raw_text)
    edu_label, edu_score = extract_education(raw_text)
    name, email = extract_name_email(raw_text)
    skill_score = round(len(skills) / len(ALL_SKILLS) * 10, 2)

    return {
        "raw_text": raw_text,
        "name": name,
        "email": email,
        "skills": skills,
        "skill_score": skill_score,
        "experience_years": exp_years,
        "education_level": edu_label,
        "edu_score": edu_score,
    }


def parse_resume_from_text(raw_text: str) -> Dict:
    """Parse from raw text string (when PDF is pre-extracted or user pastes text)."""
    skills = extract_skills(raw_text)
    exp_years = extract_experience_years(raw_text)
    edu_label, edu_score = extract_education(raw_text)
    name, email = extract_name_email(raw_text)
    skill_score = round(len(skills) / len(ALL_SKILLS) * 10, 2)

    return {
        "raw_text": raw_text,
        "name": name,
        "email": email,
        "skills": skills,
        "skill_score": skill_score,
        "experience_years": exp_years,
        "education_level": edu_label,
        "edu_score": edu_score,
    }
