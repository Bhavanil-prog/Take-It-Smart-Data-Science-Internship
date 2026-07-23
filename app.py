import os
import io
import sqlite3
import datetime
import re

import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="AI SQL Data Analyst Agent", layout="wide")
st.title("AI SQL Data Analyst Agent (CSV → SQL → Insights)")

# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def save_df_to_sqlite(df: pd.DataFrame, db_path: str, table_name: str = "data"):
    conn = sqlite3.connect(db_path)
    try:
        df.to_sql(table_name, con=conn, if_exists="replace", index=False)
    finally:
        conn.close()


def get_table_schema(db_path: str, table_name: str) -> str:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(f"PRAGMA table_info('{table_name}')")
    rows = cur.fetchall()
    conn.close()
    return ", ".join(f"{r[1]} {r[2]}" for r in rows)


def run_sql(db_path: str, sql: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()

# ---------------------------------------------------------------------------
# LLM — LangChain + Groq
# ---------------------------------------------------------------------------

def get_sql_from_llm(question: str, schema: str, table_name: str, api_key: str, model: str) -> str:
    from langchain_groq import ChatGroq
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = ChatGroq(api_key=api_key, model_name=model, temperature=0)
    system = (
        "You are a SQLite SQL expert. Given a table schema and a user question, "
        "output ONLY a single valid SQLite SELECT query with no explanation, "
        "no markdown, no code fences."
    )
    user = (
        f"Table name: {table_name}\n"
        f"Schema: {schema}\n"
        f"Question: {question}\n"
        "SQL query:"
    )
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return response.content.strip().strip("`").strip()

# ---------------------------------------------------------------------------
# Demo-mode SQL generator (no LLM needed)
# ---------------------------------------------------------------------------

def demo_sql(question: str, table_name: str, df: pd.DataFrame) -> str:
    q = question.lower()
    cols = [c.lower() for c in df.columns]

    # find numeric and categorical columns mentioned in the question
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    # try to match "average/avg of <col> by <col>"
    m = re.search(r"(?:average|avg)\s+(?:of\s+)?(\w+)\s+by\s+(\w+)", q)
    if m:
        x, y = m.group(1), m.group(2)
        # resolve to real column names (case-insensitive)
        real_x = next((c for c in df.columns if c.lower() == x), x)
        real_y = next((c for c in df.columns if c.lower() == y), y)
        return f'SELECT "{real_y}", AVG("{real_x}") AS avg_{real_x} FROM {table_name} GROUP BY "{real_y}";'

    # count by category
    m = re.search(r"count\s+(?:by\s+)?(\w+)", q)
    if m:
        y = m.group(1)
        real_y = next((c for c in df.columns if c.lower() == y), y)
        return f'SELECT "{real_y}", COUNT(*) AS count FROM {table_name} GROUP BY "{real_y}";'

    # sum of col by col
    m = re.search(r"(?:sum|total)\s+(?:of\s+)?(\w+)\s+by\s+(\w+)", q)
    if m:
        x, y = m.group(1), m.group(2)
        real_x = next((c for c in df.columns if c.lower() == x), x)
        real_y = next((c for c in df.columns if c.lower() == y), y)
        return f'SELECT "{real_y}", SUM("{real_x}") AS sum_{real_x} FROM {table_name} GROUP BY "{real_y}";'

    # fallback
    return f"SELECT * FROM {table_name} LIMIT 10;"

# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_dataframe(df: pd.DataFrame):
    if df.empty:
        st.info("Query returned no rows to visualize.")
        return
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    if not num_cols:
        st.dataframe(df)
        return

    if len(num_cols) == 1 and cat_cols:
        fig = px.bar(df, x=cat_cols[0], y=num_cols[0], title=f"{num_cols[0]} by {cat_cols[0]}")
    elif len(num_cols) >= 2:
        fig = px.scatter(df, x=num_cols[0], y=num_cols[1], title=f"{num_cols[0]} vs {num_cols[1]}")
    else:
        fig = px.histogram(df, x=num_cols[0], title=f"Distribution of {num_cols[0]}")

    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

def main():
    # ---- Sidebar ----
    st.sidebar.header("📂 Upload CSV")
    uploaded = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    table_name = st.sidebar.text_input("Table name", value="data")
    db_path = st.sidebar.text_input("SQLite DB path", value=os.path.join(os.getcwd(), "agent_data.db"))

    st.sidebar.markdown("---")
    st.sidebar.header("🤖 LLM Settings (Groq)")
    api_key_input = st.sidebar.text_input("Groq API Key", type="password", placeholder="gsk_...")
    model_input = st.sidebar.selectbox(
        "Model",
        ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "gemma2-9b-it", "mixtral-8x7b-32768"],
        index=0,
    )
    demo_mode = st.sidebar.checkbox("Demo mode (no LLM required)", value=False)

    # ---- Load data ----
    df = None
    SAMPLE_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_data.csv")

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception:
            uploaded.seek(0)
            df = pd.read_csv(io.StringIO(uploaded.getvalue().decode("utf-8")))
        st.success(f"Loaded `{uploaded.name}` — {df.shape[0]} rows × {df.shape[1]} columns")
    elif os.path.exists(SAMPLE_CSV):
        df = pd.read_csv(SAMPLE_CSV)
        st.info(f"Using built-in sample data — {df.shape[0]} rows × {df.shape[1]} columns")

    if df is None:
        st.warning("Upload a CSV file from the sidebar to get started.")
        return

    st.dataframe(df.head(), use_container_width=True)
    save_df_to_sqlite(df, db_path, table_name=table_name)

    # ---- Question input ----
    st.header("💬 Ask a question about your data")
    question = st.text_input("Natural language question", placeholder="e.g. Show average Age by Sex")

    if not question:
        st.info("Type a question above and click **Generate & Run SQL**.")
        return

    if st.button("Generate & Run SQL", type="primary"):
        schema = get_table_schema(db_path, table_name)

        # Generate SQL
        with st.spinner("Generating SQL..."):
            if demo_mode:
                sql = demo_sql(question, table_name, df)
                st.caption("⚙️ Demo mode — SQL generated by built-in heuristic (no LLM)")
            else:
                groq_key = api_key_input or os.getenv("GROQ_API_KEY", "")
                if not groq_key:
                    st.error("No Groq API key found. Enter it in the sidebar or set the GROQ_API_KEY environment variable.")
                    return
                try:
                    sql = get_sql_from_llm(question, schema, table_name, groq_key, model_input)
                except Exception as e:
                    st.error(f"LLM error: {e}")
                    return

        st.subheader("Generated SQL")
        st.code(sql, language="sql")

        # Validate
        if not re.search(r"\b(select|with)\b", sql, re.I):
            st.error("Generated output doesn't look like a SELECT query. Aborting.")
            return

        # Execute
        try:
            result_df = run_sql(db_path, sql)
        except Exception as e:
            st.error(f"SQL execution error: {e}")
            return

        st.subheader("Result")
        st.dataframe(result_df, use_container_width=True)

        # Download
        csv_bytes = result_df.to_csv(index=False).encode()
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        st.download_button("⬇️ Download results as CSV", data=csv_bytes, file_name=f"result_{timestamp}.csv", mime="text/csv")

        # Visualize
        st.subheader("Visualization")
        plot_dataframe(result_df)


if __name__ == "__main__":
    main()
