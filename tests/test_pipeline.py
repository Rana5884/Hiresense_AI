"""
HireSense AI — Test Suite
Run with: pytest tests/ -v
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import numpy as np


# ─── Resume Parser Tests ─────────────────────────────────────────────────────

class TestResumeParser:
    def test_extract_skills_basic(self):
        from ml.resume_parser.parser import extract_skills
        text = "Expert in Python, Docker, and AWS. Proficient in React and SQL."
        skills = extract_skills(text)
        assert "Python" in skills
        assert "Docker" in skills
        assert "AWS" in skills
        assert "React" in skills
        assert "SQL" in skills

    def test_extract_experience_explicit(self):
        from ml.resume_parser.parser import extract_experience_years
        text = "I have 7 years of experience in software development."
        years = extract_experience_years(text)
        assert years == 7.0

    def test_extract_experience_date_range(self):
        from ml.resume_parser.parser import extract_experience_years
        text = "Software Engineer at ACME Corp, 2018 – 2022."
        years = extract_experience_years(text)
        assert years == 4.0

    def test_extract_education(self):
        from ml.resume_parser.parser import extract_education
        text = "Master of Science in Computer Science, MIT, 2020."
        label, score = extract_education(text)
        assert score == 3
        assert "Master" in label

    def test_extract_name_email(self):
        from ml.resume_parser.parser import extract_name_email
        text = "John Doe\njohn.doe@example.com\nSoftware Engineer"
        name, email = extract_name_email(text)
        assert "john.doe@example.com" == email

    def test_parse_from_text(self):
        from ml.resume_parser.parser import parse_resume_from_text
        text = """
        Alice Johnson
        alice@example.com
        5 years of experience in Machine Learning and Python.
        Master's degree in Data Science.
        Skills: Python, TensorFlow, SQL, Deep Learning
        """
        result = parse_resume_from_text(text)
        assert result["skill_score"] > 0
        assert result["experience_years"] == 5.0
        assert result["edu_score"] == 3
        assert len(result["skills"]) > 0


# ─── Speech Analysis Tests ───────────────────────────────────────────────────

class TestSpeechAnalysis:
    def test_clarity_score_high_quality(self):
        from ml.speech_analysis.analyzer import compute_clarity_score
        text = (
            "I have worked extensively on distributed systems and cloud infrastructure. "
            "My experience spans design, implementation, and production deployment. "
            "I am confident in my ability to deliver scalable solutions efficiently."
        )
        score = compute_clarity_score(text)
        assert 1.0 <= score <= 10.0

    def test_clarity_score_filler_heavy(self):
        from ml.speech_analysis.analyzer import compute_clarity_score
        text = "Um, so like, I um basically um you know kind of worked on um stuff basically."
        score = compute_clarity_score(text)
        assert score < 6.0  # should be penalised

    def test_filler_rate_detection(self):
        from ml.speech_analysis.analyzer import compute_filler_rate
        text = "Um I was like basically doing um you know some work."
        rate = compute_filler_rate(text)
        assert rate > 0.1

    def test_confidence_score_high(self):
        from ml.speech_analysis.analyzer import compute_confidence_score
        text = "I definitely built this system. I know this domain deeply. I led a team of 10."
        score = compute_confidence_score(text)
        assert score > 5.0

    def test_confidence_score_low(self):
        from ml.speech_analysis.analyzer import compute_confidence_score
        text = "Maybe I think I kind of did something possibly. I'm not sure if it was right."
        score = compute_confidence_score(text)
        assert score < 6.0

    def test_analyze_speech_transcript(self):
        from ml.speech_analysis.analyzer import analyze_speech
        result = analyze_speech(transcript="I have 5 years of Python experience and I built scalable APIs.")
        assert "transcript" in result
        assert "speech_clarity" in result
        assert "confidence_score" in result
        assert 0 < result["speech_clarity"] <= 10
        assert 0 < result["confidence_score"] <= 10


# ─── Emotion Detection Tests ─────────────────────────────────────────────────

class TestEmotionDetection:
    def test_aggregate_emotions(self):
        from ml.emotion_detection.detector import aggregate_emotions
        frames = [
            {"happy": 60.0, "neutral": 30.0, "fear": 5.0, "sad": 2.0, "angry": 2.0, "disgust": 1.0},
            {"happy": 40.0, "neutral": 50.0, "fear": 5.0, "sad": 2.0, "angry": 2.0, "disgust": 1.0},
        ]
        result = aggregate_emotions(frames)
        assert "happy" in result
        assert 0 <= result["happy"] <= 1

    def test_dominant_emotion(self):
        from ml.emotion_detection.detector import get_dominant_emotion
        agg = {"happy": 0.7, "neutral": 0.2, "fear": 0.05, "sad": 0.03, "angry": 0.02}
        dominant = get_dominant_emotion(agg)
        assert dominant == "happy"


# ─── Hiring Model Tests ──────────────────────────────────────────────────────

class TestHiringModel:
    @pytest.fixture(scope="class")
    def trained_model(self):
        """Train model once for all tests in this class."""
        from ml.hiring_model.model import train_model, load_model
        import os
        if not os.path.exists("ml/hiring_model/hiring_model.pkl"):
            train_model()
        return load_model()

    def test_train_model(self):
        from ml.hiring_model.model import train_model
        import os
        metrics = train_model()
        assert "accuracy" in metrics
        assert metrics["accuracy"] > 0.5
        assert metrics["roc_auc"] > 0.6
        assert os.path.exists("ml/hiring_model/hiring_model.pkl")

    def test_predict_strong_hire(self, trained_model):
        from ml.hiring_model.model import predict
        features = {
            "skill_score": 9.0, "experience_years": 10.0, "edu_score": 3,
            "speech_clarity": 9.0, "speech_pace_wpm": 145, "filler_word_rate": 0.01,
            "confidence_score": 9.0, "emotion_happy": 0.6, "emotion_neutral": 0.3,
            "emotion_anxious": 0.05, "semantic_match_score": 0.92,
        }
        score, prob, rec = predict(features, trained_model)
        assert prob > 0.5
        assert score > 7.0

    def test_predict_not_recommended(self, trained_model):
        from ml.hiring_model.model import predict
        features = {
            "skill_score": 1.0, "experience_years": 0.0, "edu_score": 1,
            "speech_clarity": 2.0, "speech_pace_wpm": 90, "filler_word_rate": 0.18,
            "confidence_score": 1.5, "emotion_happy": 0.05, "emotion_neutral": 0.2,
            "emotion_anxious": 0.6, "semantic_match_score": 0.15,
        }
        score, prob, rec = predict(features, trained_model)
        assert prob < 0.5

    def test_feature_importance(self, trained_model):
        from ml.hiring_model.model import get_feature_importance
        fi = get_feature_importance(trained_model)
        assert len(fi) == 11
        assert all(0 <= v <= 1 for v in fi.values())


# ─── Fairness Tests ──────────────────────────────────────────────────────────

class TestFairness:
    def test_demographic_parity(self):
        import pandas as pd
        from ml.fairness.fairness_analyzer import compute_demographic_parity

        df = pd.DataFrame({
            "gender": ["Male"] * 50 + ["Female"] * 50,
            "hired": [1] * 30 + [0] * 20 + [1] * 20 + [0] * 30,
        })
        result = compute_demographic_parity(df, group_col="gender")
        assert "rates" in result
        assert "Male" in result["rates"]
        assert "Female" in result["rates"]
        assert result["rates"]["Male"] == 0.6
        assert result["rates"]["Female"] == 0.4
        assert result["disparity"] == pytest.approx(0.2, abs=0.01)

    def test_single_candidate_flag(self):
        import pandas as pd
        from ml.fairness.fairness_analyzer import single_candidate_fairness_flag

        df = pd.DataFrame({
            "gender": ["Male"] * 100 + ["Female"] * 100,
            "age_group": (["26-35"] * 50 + ["46+"] * 50) * 2,
            "hired": [1] * 60 + [0] * 40 + [1] * 20 + [0] * 80,
        })
        result = single_candidate_fairness_flag("Female", "46+", 0.5, df)
        assert "fairness_flag" in result
        assert "bias_notes" in result


# ─── Database Tests ──────────────────────────────────────────────────────────

class TestDatabase:
    def test_init_db(self, tmp_path):
        import sqlite3
        from database.models.schema import get_connection, init_db
        init_db()
        conn = get_connection()
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        table_names = [t["name"] for t in tables]
        assert "candidates" in table_names
        assert "resume_analysis" in table_names
        assert "hiring_scores" in table_names
        conn.close()

    def test_upsert_and_query_candidate(self):
        from database.queries.crud import upsert_candidate, get_all_candidates
        cid = upsert_candidate("Test User", "test@example.com", "General")
        assert len(cid) > 0
        candidates = get_all_candidates()
        ids = [c["candidate_id"] for c in candidates]
        assert cid in ids


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
