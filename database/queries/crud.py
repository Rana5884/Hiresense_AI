"""
HireSense AI — Database Query Helpers
"""
import uuid
from database.models.schema import get_connection


def upsert_candidate(name: str, email: str, domain: str) -> str:
    conn = get_connection()
    cur = conn.cursor()
    candidate_id = str(uuid.uuid4())[:8].upper()
    cur.execute(
        "INSERT INTO candidates (candidate_id, name, email, domain) VALUES (?, ?, ?, ?)",
        (candidate_id, name, email, domain)
    )
    conn.commit()
    conn.close()
    return candidate_id


def save_resume_analysis(candidate_id, raw_text, skills, exp_years, edu_level, skill_score, edu_score):
    conn = get_connection()
    conn.execute(
        """INSERT INTO resume_analysis
           (candidate_id, raw_text, skills, experience_years, education_level, skill_score, edu_score)
           VALUES (?,?,?,?,?,?,?)""",
        (candidate_id, raw_text, "|".join(skills), exp_years, edu_level, skill_score, edu_score)
    )
    conn.commit()
    conn.close()


def save_speech_analysis(candidate_id, transcript, clarity, pace, filler_rate, confidence):
    conn = get_connection()
    conn.execute(
        """INSERT INTO speech_analysis
           (candidate_id, transcript, speech_clarity, speech_pace_wpm, filler_word_rate, confidence_score)
           VALUES (?,?,?,?,?,?)""",
        (candidate_id, transcript, clarity, pace, filler_rate, confidence)
    )
    conn.commit()
    conn.close()


def save_emotion_analysis(candidate_id, dominant, happy, neutral, anxious, sad, angry, frame_count):
    conn = get_connection()
    conn.execute(
        """INSERT INTO emotion_analysis
           (candidate_id, dominant_emotion, emotion_happy, emotion_neutral,
            emotion_anxious, emotion_sad, emotion_angry, frame_count)
           VALUES (?,?,?,?,?,?,?,?)""",
        (candidate_id, dominant, happy, neutral, anxious, sad, angry, frame_count)
    )
    conn.commit()
    conn.close()


def save_hiring_score(candidate_id, final_score, hire_prob, recommendation, semantic_match):
    conn = get_connection()
    conn.execute(
        """INSERT INTO hiring_scores
           (candidate_id, final_score, hire_probability, recommendation, semantic_match)
           VALUES (?,?,?,?,?)""",
        (candidate_id, final_score, hire_prob, recommendation, semantic_match)
    )
    conn.commit()
    conn.close()


def save_fairness_report(candidate_id, gender, age_group, fairness_flag, bias_notes):
    conn = get_connection()
    conn.execute(
        """INSERT INTO fairness_reports
           (candidate_id, gender, age_group, fairness_flag, bias_notes)
           VALUES (?,?,?,?,?)""",
        (candidate_id, gender, age_group, fairness_flag, bias_notes)
    )
    conn.commit()
    conn.close()


def get_all_candidates():
    conn = get_connection()
    rows = conn.execute("""
        SELECT c.candidate_id, c.name, c.domain, c.created_at,
               h.final_score, h.recommendation
        FROM candidates c
        LEFT JOIN hiring_scores h ON c.candidate_id = h.candidate_id
        ORDER BY c.created_at DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_candidate_full_report(candidate_id: str):
    conn = get_connection()
    data = {}
    data["candidate"] = dict(conn.execute(
        "SELECT * FROM candidates WHERE candidate_id=?", (candidate_id,)).fetchone() or {})
    data["resume"] = dict(conn.execute(
        "SELECT * FROM resume_analysis WHERE candidate_id=? ORDER BY id DESC LIMIT 1",
        (candidate_id,)).fetchone() or {})
    data["speech"] = dict(conn.execute(
        "SELECT * FROM speech_analysis WHERE candidate_id=? ORDER BY id DESC LIMIT 1",
        (candidate_id,)).fetchone() or {})
    data["emotion"] = dict(conn.execute(
        "SELECT * FROM emotion_analysis WHERE candidate_id=? ORDER BY id DESC LIMIT 1",
        (candidate_id,)).fetchone() or {})
    data["hiring"] = dict(conn.execute(
        "SELECT * FROM hiring_scores WHERE candidate_id=? ORDER BY id DESC LIMIT 1",
        (candidate_id,)).fetchone() or {})
    data["fairness"] = dict(conn.execute(
        "SELECT * FROM fairness_reports WHERE candidate_id=? ORDER BY id DESC LIMIT 1",
        (candidate_id,)).fetchone() or {})
    conn.close()
    return data
