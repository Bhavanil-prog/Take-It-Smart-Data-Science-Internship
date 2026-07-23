AI SQL Data Analyst Agent (CSV → SQL → Insights)

Overview

- Streamlit app that uploads a CSV, stores it into SQLite, uses an LLM to generate SQL, executes the SQL, and visualizes results.

Quick start

1. Create a virtual environment and install requirements:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Configure an LLM provider:

- Preferred: Groq LLM (set `GROQ_API_KEY` and optionally `GROQ_MODEL` and `GROQ_API_URL`).
- Fallback: OpenAI (set `OPENAI_API_KEY` and optionally `OPENAI_MODEL`).

3. Run the app:
4. Try the app again:

* Paste your new API key into the sidebar `API key` field (do not paste keys into chat).
* Select provider `groq`.
* Upload CSV and run a query.

```bash
streamlit run app.py
```

Notes

- The `app.py` contains a lightweight `GroqLLM` HTTP wrapper—adjust the endpoint/payload to match the Groq API or replace with the official SDK.
- This project intentionally keeps the LLM interface simple so you can plug in Groq, OpenAI, or any other provider.
- For production, secure API keys and validate generated SQL before executing.
