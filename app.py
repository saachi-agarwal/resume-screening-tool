"""
app.py
-------
Smart Resume Screening and Candidate Ranking Tool
Run with:  streamlit run app.py

Flow:
  1. Recruiter pastes a job description + optional required skills.
  2. Recruiter uploads multiple resumes (PDF/DOCX/TXT).
  3. For each resume: extract text -> ATS score -> (optional) AI qualitative review.
  4. Results shown as a ranked, sortable, exportable table.
"""

import streamlit as st
import pandas as pd

from modules.resume_parser import extract_resume_text
from modules.ats_scorer import calculate_ats_score
from modules.ai_ranker import analyze_candidate

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(page_title="Smart Resume Screener", page_icon="📄", layout="wide")
st.title("📄 Smart Resume Screening & Candidate Ranking Tool")
st.caption("Upload resumes, paste a job description, and get an ATS score + AI-ranked shortlist.")

# ============================================================
# SIDEBAR — CONFIG
# ============================================================
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("LLM API Key", type="password", help="Needed only if AI Review is enabled below.")
    model_name = st.text_input("Model name", value="gpt-4o-mini")
    use_ai_review = st.checkbox("Enable AI qualitative review", value=False)
    min_years = st.number_input("Minimum years of experience required", min_value=0, max_value=30, value=0)
    st.divider()
    st.markdown(
        "**How scoring works**\n\n"
        "- 50% semantic relevance (resume vs JD)\n"
        "- 35% keyword/skill match\n"
        "- 15% years-of-experience match"
    )

# ============================================================
# MAIN INPUT
# ============================================================
col1, col2 = st.columns([2, 1])

with col1:
    job_description = st.text_area(
        "Job Description",
        height=220,
        placeholder="Paste the full job description here...",
    )

with col2:
    required_skills_raw = st.text_area(
        "Required Skills (comma-separated, optional)",
        height=220,
        placeholder="Python, SQL, AWS, React, ...",
    )

uploaded_files = st.file_uploader(
    "Upload resumes",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
)

run_button = st.button("🚀 Analyze Candidates", type="primary", use_container_width=True)

# ============================================================
# PROCESS
# ============================================================
if run_button:
    if not job_description.strip():
        st.error("Please paste a job description first.")
    elif not uploaded_files:
        st.error("Please upload at least one resume.")
    elif use_ai_review and not api_key:
        st.error("AI review is enabled but no API key was provided.")
    else:
        required_skills = [s.strip() for s in required_skills_raw.split(",") if s.strip()]
        results = []
        progress = st.progress(0.0, text="Starting...")

        for i, file in enumerate(uploaded_files):
            progress.progress((i) / len(uploaded_files), text=f"Processing {file.name}...")

            try:
                resume_text = extract_resume_text(file.name, file.read())
            except ValueError as e:
                st.warning(str(e))
                continue

            ats = calculate_ats_score(
                resume_text=resume_text,
                job_description=job_description,
                required_skills=required_skills,
                min_years_required=min_years,
            )

            row = {
                "Candidate": file.name,
                "ATS Score": ats["score"],
                "Relevance %": ats["relevance"],
                "Keyword Match %": ats["keyword_match_pct"],
                "Years Found": ats["years_experience_found"],
                "Missing Keywords": ", ".join(ats["missing_keywords"][:8]),
                "_resume_text": resume_text,
                "_ats": ats,
            }

            if use_ai_review:
                try:
                    ai_result = analyze_candidate(
                        resume_text=resume_text,
                        job_description=job_description,
                        ats_breakdown=ats,
                        api_key=api_key,
                        model=model_name,
                    )
                    row["AI Verdict"] = ai_result.get("verdict", "N/A")
                    row["_ai"] = ai_result
                except Exception as e:
                    row["AI Verdict"] = "Error"
                    row["_ai"] = {"summary": f"AI call failed: {e}", "strengths": [], "gaps": []}

            results.append(row)

        progress.progress(1.0, text="Done!")
        st.session_state["results"] = results

# ============================================================
# DISPLAY RESULTS
# ============================================================
if "results" in st.session_state and st.session_state["results"]:
    results = st.session_state["results"]
    df = pd.DataFrame(results).sort_values("ATS Score", ascending=False)

    st.subheader("🏆 Ranked Candidates")
    display_cols = ["Candidate", "ATS Score", "Relevance %", "Keyword Match %", "Years Found"]
    if use_ai_review:
        display_cols.append("AI Verdict")
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

    csv = df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download results as CSV", csv, "candidate_rankings.csv", "text/csv")

    st.divider()
    st.subheader("🔍 Candidate Detail")
    selected = st.selectbox("Select a candidate to inspect", df["Candidate"].tolist())
    row = df[df["Candidate"] == selected].iloc[0]

    c1, c2 = st.columns(2)
    with c1:
        st.metric("ATS Score", f"{row['ATS Score']}/100")
        st.write("**Missing keywords:**", row["Missing Keywords"] or "None 🎉")
    with c2:
        if use_ai_review and "_ai" in row:
            ai = row["_ai"]
            st.write(f"**AI Verdict:** {ai.get('verdict', 'N/A')}")
            st.write(ai.get("summary", ""))
            if ai.get("strengths"):
                st.write("**Strengths:**")
                for s in ai["strengths"]:
                    st.write(f"- {s}")
            if ai.get("gaps"):
                st.write("**Gaps:**")
                for g in ai["gaps"]:
                    st.write(f"- {g}")

    with st.expander("Raw extracted resume text"):
        st.text(row["_resume_text"])
