import pandas as pd
import numpy as np
import random
import os
import sys

try:
    from faker import Faker
    fake = Faker()
except ImportError:
    print("faker not installed. Using fallback.")
    fake = None

random.seed(42)
np.random.seed(42)

DOMAINS = ["Software Engineer", "Data Scientist", "General"]
SKILLS_MAP = {
    "Software Engineer": ["Python", "Java", "React", "Node.js", "Docker", "Kubernetes", "AWS", "Git", "SQL", "REST APIs"],
    "Data Scientist": ["Python", "R", "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "SQL", "Tableau", "Statistics", "NLP"],
    "General": ["Communication", "Leadership", "Project Management", "Excel", "PowerPoint", "Teamwork", "Problem Solving", "SQL", "Python", "Agile"]
}

NAMES = ["Alice Johnson", "Bob Smith", "Carol Williams", "David Brown", "Eva Martinez",
         "Frank Lee", "Grace Kim", "Henry Patel", "Irene Chen", "James Wilson",
         "Karen Davis", "Liam Moore", "Mia Taylor", "Noah Anderson", "Olivia Thomas"]

records = []
for i in range(1000):
    domain = random.choice(DOMAINS)
    skills_pool = SKILLS_MAP[domain]
    n_skills = random.randint(3, 8)
    skills = random.sample(skills_pool, n_skills)
    skill_score = round(n_skills / len(skills_pool) * 10, 2)

    exp_years = round(random.uniform(0, 15), 1)
    education_level = random.choice(["High School", "Bachelor's", "Master's", "PhD"])
    edu_score = {"High School": 1, "Bachelor's": 2, "Master's": 3, "PhD": 4}[education_level]

    speech_clarity = round(random.uniform(3, 10), 2)
    speech_pace = round(random.uniform(100, 180), 1)
    filler_word_rate = round(random.uniform(0, 0.15), 3)
    confidence_score = round(random.uniform(3, 10), 2)

    emotion_happy = round(random.uniform(0, 0.5), 3)
    emotion_neutral = round(random.uniform(0.2, 0.6), 3)
    emotion_anxious = round(random.uniform(0, 0.3), 3)
    dominant_emotion = random.choice(["happy", "neutral", "anxious", "confident"])

    semantic_match_score = round(random.uniform(0.3, 0.95), 3)

    gender = random.choice(["Male", "Female", "Non-binary"])
    age_group = random.choice(["18-25", "26-35", "36-45", "46+"])

    base_score = (
        skill_score * 0.25 +
        min(exp_years / 15, 1) * 10 * 0.20 +
        edu_score / 4 * 10 * 0.10 +
        speech_clarity * 0.15 +
        confidence_score * 0.15 +
        semantic_match_score * 10 * 0.15
    )
    noise = np.random.normal(0, 0.5)
    final_score = base_score + noise
    hired = 1 if final_score >= 6.5 else 0

    name = NAMES[i % len(NAMES)] + f" {i}"
    email = name.lower().replace(" ", ".") + "@example.com"

    records.append({
        "candidate_id": f"C{str(i+1).zfill(4)}",
        "name": name,
        "email": email,
        "domain": domain,
        "skills": "|".join(skills),
        "skill_score": skill_score,
        "experience_years": exp_years,
        "education_level": education_level,
        "edu_score": edu_score,
        "speech_clarity": speech_clarity,
        "speech_pace_wpm": speech_pace,
        "filler_word_rate": filler_word_rate,
        "confidence_score": confidence_score,
        "emotion_happy": emotion_happy,
        "emotion_neutral": emotion_neutral,
        "emotion_anxious": emotion_anxious,
        "dominant_emotion": dominant_emotion,
        "semantic_match_score": semantic_match_score,
        "gender": gender,
        "age_group": age_group,
        "hired": hired
    })

df = pd.DataFrame(records)
out_path = os.path.join(os.path.dirname(__file__), "synthetic_candidates.csv")
df.to_csv(out_path, index=False)
print(f"Generated {len(df)} records. Hire rate: {df['hired'].mean():.2%}")
print(df.head(3).to_string())
