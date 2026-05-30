"""
HireSense AI — Recruiter AI Copilot (Ollama Backend)
Uses local Ollama with llama3 / mistral / any available model.
Falls back to a rule-based summary if Ollama is not running.
"""
import json
import urllib.request
import urllib.error
from typing import Dict, Optional
from llm.prompts.templates import (
    CANDIDATE_SUMMARY_PROMPT,
    SKILL_GAP_PROMPT,
    INTERVIEW_QUESTIONS_PROMPT,
    BIAS_REVIEW_PROMPT,
)

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3"  # Change to "mistral", "phi3", etc. based on what's pulled


def _call_ollama(prompt: str, model: str = DEFAULT_MODEL, stream: bool = False) -> str:
    """Make a request to local Ollama API."""
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result.get("response", "").strip()
    except urllib.error.URLError as e:
        raise ConnectionError(
            f"Could not connect to Ollama at {OLLAMA_URL}. "
            f"Please ensure Ollama is running: `ollama serve`. Error: {e}"
        )


def _rule_based_summary(candidate_data: Dict) -> str:
    """Fallback summary when Ollama is unavailable."""
    name = candidate_data.get("name", "The candidate")
    score = candidate_data.get("final_score", 0)
    rec = candidate_data.get("recommendation", "N/A")
    skills = candidate_data.get("skills", [])
    exp = candidate_data.get("experience_years", 0)

    strengths = []
    concerns = []

    if candidate_data.get("skill_score", 0) >= 6:
        strengths.append(f"strong technical skill match ({len(skills)} relevant skills)")
    else:
        concerns.append("limited skill overlap with job requirements")

    if exp >= 3:
        strengths.append(f"{exp:.0f} years of relevant experience")
    else:
        concerns.append(f"limited experience ({exp:.1f} years)")

    if candidate_data.get("speech_clarity", 0) >= 7:
        strengths.append("clear and articulate communication")
    else:
        concerns.append("speech clarity needs improvement")

    if candidate_data.get("confidence_score", 0) >= 7:
        strengths.append("high confidence during interview")
    else:
        concerns.append("low confidence indicators in speech")

    summary = f"""**Executive Summary**
{name} scored {score:.1f}/10 overall with recommendation: {rec}.

**Top Strengths**
{chr(10).join(f'- {s.capitalize()}' for s in strengths[:3]) if strengths else '- Requires further evaluation'}

**Areas of Concern**
{chr(10).join(f'- {c.capitalize()}' for c in concerns[:2]) if concerns else '- No major concerns identified'}

**Suggested Follow-up Question**
"Can you walk me through a specific project where you applied {skills[0] if skills else 'your core skills'} to solve a complex problem?"

**Final Verdict**
Based on the available data, this candidate {"appears to be a good fit" if score >= 7 else "may need additional screening"} for the role.

*Note: This is a rule-based summary. Start Ollama for AI-powered insights.*"""
    return summary


def generate_candidate_summary(candidate_data: Dict, shap_insights: list, model: str = DEFAULT_MODEL) -> str:
    """Generate AI-powered candidate summary using Ollama."""
    prompt = CANDIDATE_SUMMARY_PROMPT.format(
        name=candidate_data.get("name", "Unknown"),
        domain=candidate_data.get("domain", "General"),
        skills=", ".join(candidate_data.get("skills", [])),
        experience_years=candidate_data.get("experience_years", 0),
        education_level=candidate_data.get("education_level", "Not specified"),
        skill_score=candidate_data.get("skill_score", 0),
        speech_clarity=candidate_data.get("speech_clarity", 5),
        confidence_score=candidate_data.get("confidence_score", 5),
        speech_pace_wpm=candidate_data.get("speech_pace_wpm", 130),
        filler_word_rate=candidate_data.get("filler_word_rate", 0.05),
        dominant_emotion=candidate_data.get("dominant_emotion", "neutral"),
        semantic_match_score=candidate_data.get("semantic_match_score", 0.5),
        final_score=candidate_data.get("final_score", 5),
        hire_probability=candidate_data.get("hire_probability", 0.5),
        recommendation=candidate_data.get("recommendation", "N/A"),
        shap_insights="\n".join(f"- {i}" for i in shap_insights),
    )
    try:
        return _call_ollama(prompt, model)
    except ConnectionError:
        return _rule_based_summary(candidate_data)


def generate_skill_gap_analysis(domain: str, skills: list, skill_gaps: list, model: str = DEFAULT_MODEL) -> str:
    """Generate skill gap analysis and learning path."""
    prompt = SKILL_GAP_PROMPT.format(
        domain=domain,
        skills=", ".join(skills),
        skill_gaps=", ".join(skill_gaps),
    )
    try:
        return _call_ollama(prompt, model)
    except ConnectionError:
        if not skill_gaps:
            return "✅ No significant skill gaps detected. Candidate meets the core requirements."
        return (
            f"**Skill Gaps Identified:** {', '.join(skill_gaps)}\n\n"
            f"**Recommendation:** Prioritize learning the most domain-critical skills first.\n"
            f"*(Start Ollama for detailed learning paths)*"
        )


def generate_interview_questions(candidate_data: Dict, weak_areas: list, model: str = DEFAULT_MODEL) -> str:
    """Generate targeted interview questions."""
    prompt = INTERVIEW_QUESTIONS_PROMPT.format(
        domain=candidate_data.get("domain", "General"),
        skills=", ".join(candidate_data.get("skills", [])),
        experience_years=candidate_data.get("experience_years", 0),
        weak_areas=", ".join(weak_areas) if weak_areas else "None identified",
        dominant_emotion=candidate_data.get("dominant_emotion", "neutral"),
    )
    try:
        return _call_ollama(prompt, model)
    except ConnectionError:
        domain = candidate_data.get("domain", "General")
        return f"""**Suggested Interview Questions for {domain}:**

[Technical] Can you describe a complex problem you solved using {', '.join(candidate_data.get('skills', ['your skills'])[:2])}?
[Experience] Walk me through your most impactful project in the last 2 years.
[Behavioral] Tell me about a time you had to learn a new technology quickly under pressure.
[Domain] How do you stay current with developments in {domain}?
[Gap Probe] {"How are you addressing your experience with " + weak_areas[0] + "?" if weak_areas else "What's your greatest professional development goal this year?"}

*(Start Ollama for AI-personalized questions)*"""


def generate_bias_review(candidate_data: Dict, fairness_flags: list, model: str = DEFAULT_MODEL) -> str:
    """Generate bias review for the hiring decision."""
    prompt = BIAS_REVIEW_PROMPT.format(
        gender=candidate_data.get("gender", "Not specified"),
        age_group=candidate_data.get("age_group", "Not specified"),
        hire_probability=candidate_data.get("hire_probability", 0.5),
        recommendation=candidate_data.get("recommendation", "N/A"),
        fairness_flags="\n".join(fairness_flags) if fairness_flags else "No flags raised",
    )
    try:
        return _call_ollama(prompt, model)
    except ConnectionError:
        return (
            "**Bias Review (Rule-Based)**\n\n"
            "This decision was made based on assessed skills, experience, speech quality, "
            "and behavioral indicators. No demographic factors were used as direct inputs to the model.\n\n"
            f"**Fairness Flags:** {', '.join(fairness_flags) if fairness_flags else 'None'}\n\n"
            "**Recommendation:** Review flagged attributes with a human recruiter before finalizing.\n\n"
            "*(Start Ollama for AI-powered bias review)*"
        )


def check_ollama_status(model: str = DEFAULT_MODEL) -> Dict:
    """Check if Ollama is running and model is available."""
    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/tags",
            method="GET"
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m["name"] for m in data.get("models", [])]
            return {
                "running": True,
                "models": models,
                "requested_model_available": any(model in m for m in models),
            }
    except Exception as e:
        return {"running": False, "models": [], "error": str(e)}
