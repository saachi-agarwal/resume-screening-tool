# Smart Resume Screening & Candidate Ranking Tool

A Streamlit app that scores and ranks resumes against a job description,
combining a rule-based ATS score with optional AI-generated qualitative review.

##LIVE APP
TRY IT HERE: https://resume-screening-tool-ilvckxtopgwgse6mb7rrge.streamlit.app/
## Project structure

```
resume_screening_tool/
├── app.py                     # Streamlit UI — run this
├── requirements.txt
├── modules/
│   ├── resume_parser.py       # PDF/DOCX/TXT text extraction
│   ├── ats_scorer.py          # Relevance + keyword + experience scoring
│   └── ai_ranker.py           # LLM-based qualitative candidate review
```
## DEMO- INPUT & OUTPUT
<img width="1366" height="768" alt="Screenshot (791)" src="https://github.com/user-attachments/assets/866e38dc-fe9d-4dea-8b1d-fd1e14ec56f3" />
<img width="1366" height="768" alt="Screenshot (792)" src="https://github.com/user-attachments/assets/cce58e0e-3144-4c0a-b48a-35d092e51cf1" />
<img width="1366" height="768" alt="Screenshot (793)" src="https://github.com/user-attachments/assets/fe60966b-5b90-4f81-869f-68808aa61a4d" />

## Setup (Windows, same layout as your existing project)

1. Open the folder in VS Code (same as `AI_Resume_Analyzer` in your screenshot).
2. Create a virtual environment and activate it:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Run the app:
   ```
   streamlit run app.py
   ```
   This opens `http://localhost:8501` in your browser, same as the terminal
   output you had visible for your other app.

## Using an AI provider

`modules/ai_ranker.py` uses the OpenAI SDK by default. To use a different
provider:

- **Google Gemini** (like your existing project, but the *new* SDK, since
  `google.generativeai` is deprecated per the warning in your screenshot):
  install `google-genai`, and replace the `ask_ai()` body in `ai_ranker.py`
  with a call to `genai.Client(api_key=...).models.generate_content(...)`.
- **Anthropic Claude**: install `anthropic`, replace the client with
  `anthropic.Anthropic(api_key=...)` and use `.messages.create(...)`.
- **Local/open models** (Ollama, Groq, etc.): keep the OpenAI SDK, just pass
  `base_url` when calling `ask_ai()` — most of these expose an
  OpenAI-compatible endpoint.

Never hardcode API keys in `app.py` or commit them to git — the sidebar
text input keeps the key in memory only for the session. For a deployed
version, use `secrets.toml` (Streamlit) or a `.env` file with `python-dotenv`.

## How the score is calculated

| Component | Weight | What it measures |
|---|---|---|
| Semantic relevance | 50% | TF-IDF cosine similarity between resume and JD |
| Keyword match | 35% | % of JD-derived skill keywords found in the resume |
| Experience match | 15% | Whether resume mentions enough years of experience |

Final score is 0–100. AI review (if enabled) adds a verdict, strengths,
and gaps on top of this score — it doesn't change the numeric score itself,
so the ranking stays reproducible even if the AI call fails or is skipped.

## Extending it

- Add a "batch folder" mode instead of drag-and-drop upload.
- Persist results to a database (SQLite/Postgres) instead of session state.
- Add authentication if multiple recruiters will share the tool.
- Swap TF-IDF for embeddings (e.g. `sentence-transformers`) for better
  semantic matching on resumes with unusual formatting.
