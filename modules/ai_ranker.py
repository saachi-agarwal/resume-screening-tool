"""
ai_ranker.py
-------------
Qualitative AI layer on top of the rule-based ATS score.
Sends the resume + job description to an LLM and asks for a short structured
verdict: strengths, gaps, and a fit verdict. This is the equivalent of the
`ask_ai(prompt)` function visible in the screenshot.

Uses the OpenAI SDK here as a stand-in because it's the most universally
compatible client (also works with Azure OpenAI, and OpenAI-compatible
endpoints like Groq/Together/local Ollama with base_url changed below).
Swap the client block out for google.genai / anthropic SDK if you prefer
a different provider -- the calling code (app.py) doesn't need to change.
"""

from __future__ import annotations

import json
from openai import OpenAI


def build_prompt(resume_text: str, job_description: str, ats_breakdown: dict) -> str:
    return f"""You are an expert technical recruiter. Evaluate this candidate for the role below.

JOB DESCRIPTION:
{job_description}

CANDIDATE RESUME:
{resume_text}

ATS DATA (already computed, for context only):
- Relevance score: {ats_breakdown['relevance']}%
- Keyword match: {ats_breakdown['keyword_match_pct']}%
- Missing keywords: {', '.join(ats_breakdown['missing_keywords'][:10]) or 'none'}

Respond ONLY with valid JSON in this exact shape, no markdown fences, no extra text:
{{
  "verdict": "Strong Fit" | "Moderate Fit" | "Weak Fit",
  "summary": "2-3 sentence overview of the candidate",
  "strengths": ["short bullet", "short bullet", "short bullet"],
  "gaps": ["short bullet", "short bullet"],
  "recommended_next_step": "one short sentence"
}}"""


def ask_ai(prompt: str, api_key: str, model: str = "gpt-4o-mini", base_url: str | None = None) -> str:
    """
    Thin wrapper around the chat completion call. Kept as a single-purpose
    function (same name/spirit as the ask_ai() in the screenshot) so it's
    easy to swap providers without touching the rest of the app.
    """
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return response.choices[0].message.content


def analyze_candidate(
    resume_text: str,
    job_description: str,
    ats_breakdown: dict,
    api_key: str,
    model: str = "gpt-4o-mini",
) -> dict:
    """
    Runs the AI evaluation and parses the JSON response.
    Falls back to a safe default structure if the model output isn't valid JSON.
    """
    prompt = build_prompt(resume_text, job_description, ats_breakdown)
    raw_output = ask_ai(prompt, api_key=api_key, model=model)

    cleaned = raw_output.strip().strip("`")
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {
            "verdict": "Unknown",
            "summary": "AI response could not be parsed. Raw output shown below.",
            "strengths": [],
            "gaps": [],
            "recommended_next_step": raw_output[:300],
        }
