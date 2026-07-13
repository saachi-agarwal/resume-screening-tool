"""
ats_scorer.py
--------------
Rule-based ATS scoring engine.
Combines:
  1. Semantic relevance (TF-IDF cosine similarity between resume & job description)
  2. Hard-skill keyword matching (explicit skills mentioned in the JD)
  3. Simple heuristics (years-of-experience mention, education keywords)

This mirrors the pattern in the screenshot (calculate_ats -> relevance, min/max
clamping) but is broken out into named, testable pieces instead of one giant function.
"""

from __future__ import annotations

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def compute_relevance_score(resume_text: str, job_description: str) -> float:
    """Cosine similarity between resume and JD via TF-IDF. Returns 0-1."""
    if not resume_text.strip() or not job_description.strip():
        return 0.0

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([resume_text, job_description])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return float(similarity)


def extract_keywords(job_description: str, extra_skills: list[str] | None = None) -> list[str]:
    """
    Pull candidate 'skill-like' tokens out of the JD: capitalized tech terms,
    comma-separated lists after 'skills:' etc., plus any manually supplied skills.
    This is intentionally simple/heuristic rather than a full NLP pipeline.
    """
    keywords = set()

    # Look for an explicit "skills" / "requirements" section
    match = re.search(r"(?:skills|requirements|qualifications)[:\-]\s*(.+)", job_description, re.IGNORECASE)
    if match:
        chunk = match.group(1)
        parts = re.split(r"[,;\n]", chunk)
        keywords.update(p.strip().lower() for p in parts if 2 < len(p.strip()) < 40)

    # Common tech/skill tokens (word-boundary, capitalized or camel-case-ish)
    tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9\+\#\.]{1,20}\b", job_description)
    keywords.update(t.lower() for t in tokens if t[0].isupper() and len(t) > 1)

    if extra_skills:
        keywords.update(s.strip().lower() for s in extra_skills if s.strip())

    return sorted(keywords)


def keyword_match_score(resume_text: str, keywords: list[str]) -> tuple[float, list[str], list[str]]:
    """
    Returns (match_ratio 0-1, matched_keywords, missing_keywords).
    """
    if not keywords:
        return 0.0, [], []

    resume_lower = resume_text.lower()
    matched = [kw for kw in keywords if kw in resume_lower]
    missing = [kw for kw in keywords if kw not in resume_lower]
    ratio = len(matched) / len(keywords)
    return ratio, matched, missing


def extract_years_experience(resume_text: str) -> int:
    """Best-effort extraction of the highest 'X years experience' mention."""
    matches = re.findall(r"(\d{1,2})\+?\s*(?:years|yrs)", resume_text.lower())
    years = [int(m) for m in matches]
    return max(years) if years else 0


def calculate_ats_score(
    resume_text: str,
    job_description: str,
    required_skills: list[str] | None = None,
    min_years_required: int = 0,
) -> dict:
    """
    Master scoring function. Weighting:
      - 50% semantic relevance (TF-IDF cosine similarity)
      - 35% keyword/skill match ratio
      - 15% experience requirement satisfied
    Returns a dict with the final score (0-100) plus supporting breakdown data.
    """
    relevance = compute_relevance_score(resume_text, job_description)
    keywords = extract_keywords(job_description, required_skills)
    match_ratio, matched, missing = keyword_match_score(resume_text, keywords)
    years_found = extract_years_experience(resume_text)

    experience_score = 1.0 if years_found >= min_years_required else (
        years_found / min_years_required if min_years_required > 0 else 1.0
    )

    weighted = (relevance * 0.50) + (match_ratio * 0.35) + (experience_score * 0.15)
    final_score = round(min(max(weighted * 100, 0), 100), 1)

    return {
        "score": final_score,
        "relevance": round(relevance * 100, 1),
        "keyword_match_pct": round(match_ratio * 100, 1),
        "matched_keywords": matched,
        "missing_keywords": missing,
        "years_experience_found": years_found,
    }
