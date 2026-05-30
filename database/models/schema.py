"""
HireSense AI — SQLite Database Schema
"""
import sqlite3
import os

_default_db = os.path.join(os.path.dirname(__file__), "..", "..", "data", "hiresense.db")
DB_PATH = os.environ.get("HIRESENSE_DB_PATH", _default_db)


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.executescript("""
        CREATE TABLE IF NOT EXISTS candidates (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id    TEXT UNIQUE NOT NULL,
            name            TEXT,
            email           TEXT,
            domain          TEXT,
            created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS resume_analysis (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id    TEXT,
            raw_text        TEXT,
            skills          TEXT,
            experience_years REAL,
            education_level TEXT,
            skill_score     REAL,
            edu_score       INTEGER,
            created_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (candidate_id) REFERENCES candidates(candidate_id)
        );

        CREATE TABLE IF NOT EXISTS speech_analysis (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id    TEXT,
            transcript      TEXT,
            speech_clarity  REAL,
            speech_pace_wpm REAL,
            filler_word_rate REAL,
            confidence_score REAL,
            created_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (candidate_id) REFERENCES candidates(candidate_id)
        );

        CREATE TABLE IF NOT EXISTS emotion_analysis (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id    TEXT,
            dominant_emotion TEXT,
            emotion_happy   REAL,
            emotion_neutral REAL,
            emotion_anxious REAL,
            emotion_sad     REAL,
            emotion_angry   REAL,
            frame_count     INTEGER,
            created_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (candidate_id) REFERENCES candidates(candidate_id)
        );

        CREATE TABLE IF NOT EXISTS hiring_scores (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id    TEXT,
            final_score     REAL,
            hire_probability REAL,
            recommendation  TEXT,
            semantic_match  REAL,
            created_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (candidate_id) REFERENCES candidates(candidate_id)
        );

        CREATE TABLE IF NOT EXISTS fairness_reports (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id    TEXT,
            gender          TEXT,
            age_group       TEXT,
            fairness_flag   INTEGER DEFAULT 0,
            bias_notes      TEXT,
            created_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (candidate_id) REFERENCES candidates(candidate_id)
        );
    """)
    conn.commit()
    conn.close()
    print(f"[DB] Initialized at {DB_PATH}")


if __name__ == "__main__":
    init_db()
