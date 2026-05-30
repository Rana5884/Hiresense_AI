"""
HireSense AI — Prompt Templates for Recruiter AI Copilot
"""

CANDIDATE_SUMMARY_PROMPT = """You are HireSense AI, an expert recruiter assistant. Analyze the following candidate data and provide a concise, structured hiring recommendation.

CANDIDATE PROFILE:
- Name: {name}
- Domain: {domain}
- Skills: {skills}
- Experience: {experience_years} years
- Education: {education_level}

ASSESSMENT SCORES:
- Skill Match Score: {skill_score}/10
- Speech Clarity: {speech_clarity}/10
- Confidence Score: {confidence_score}/10
- Speaking Pace: {speech_pace_wpm} WPM
- Filler Word Rate: {filler_word_rate:.1%}
- Dominant Emotion: {dominant_emotion}
- JD Semantic Match: {semantic_match_score:.1%}

HIRING DECISION:
- Final Score: {final_score}/10
- Hire Probability: {hire_probability:.1%}
- Recommendation: {recommendation}

TOP SHAP INSIGHTS:
{shap_insights}

Please provide:
1. A 2-3 sentence executive summary of this candidate
2. Top 3 strengths
3. Top 2 areas of concern
4. A specific interview follow-up question to probe any gaps
5. Final verdict (one sentence)

Keep your response professional, unbiased, and evidence-based."""


SKILL_GAP_PROMPT = """You are a career development advisor. A candidate applied for a {domain} position.

Their current skills: {skills}

Missing skills for the role: {skill_gaps}

Provide:
1. Priority order for learning missing skills (most to least critical)
2. One resource recommendation per skill (free preferred)
3. Estimated time to bridge the gap

Keep it concise and actionable."""


INTERVIEW_QUESTIONS_PROMPT = """Based on this candidate profile, generate 5 targeted interview questions.

Domain: {domain}
Skills: {skills}
Experience: {experience_years} years
Weak areas identified: {weak_areas}
Dominant emotion during interview: {dominant_emotion}

Generate questions that:
- Probe the identified weak areas
- Verify claimed experience
- Test domain-specific knowledge
- Assess cultural fit

Format each question with: [Category] Question"""


BIAS_REVIEW_PROMPT = """As a responsible AI hiring system, review the following hiring decision for potential bias.

Candidate demographics: Gender={gender}, Age Group={age_group}
Hire Probability: {hire_probability:.1%}
Recommendation: {recommendation}
Fairness flags: {fairness_flags}

Provide:
1. Assessment of whether this decision appears fair and evidence-based
2. Any red flags to investigate
3. Recommendation for human reviewer attention (if needed)

Be direct and objective."""
