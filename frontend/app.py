import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make the project root accessible
BASE_DIR = Path(__file__).resolve().parents[1]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.inference import load_model
from backend.main import process_question
from database.database import fetch_all_employees, get_schema


@st.cache_resource
def init_model() -> bool:
    """Load the custom PyTorch SQL-GPT model once per server process."""
    load_model()
    return True


@st.cache_data(ttl="5m")
def load_employees_summary() -> list[dict]:
    """Load cached employee records for sidebar status metrics."""
    return fetch_all_employees()


@st.cache_data
def load_schema_text() -> str:
    """Load the SQLite schema string."""
    return get_schema()


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="SQL-GPT | AI database assistant",
    page_icon=":material/database:",
    layout="wide",
)


# ---------------- SESSION STATE ----------------

st.session_state.setdefault("history", [])
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("show_schema", False)
st.session_state.setdefault("question_input", "")
st.session_state.setdefault("example_picker", "Choose an example...")


def apply_selected_example() -> None:
    """Populate the question input when a user picks a sample prompt."""
    chosen = st.session_state.example_picker
    if chosen != "Choose an example...":
        st.session_state.question_input = chosen


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("SQL-GPT")
    st.caption("Hybrid natural-language SQL assistant")

    st.divider()
    st.subheader("Database status")

    try:
        employees = load_employees_summary()
        st.success("SQLite connected")
        st.metric("Total employees", len(employees))
    except Exception as error:
        st.error(f"Database error: {error}")

    st.divider()
    st.subheader("Available tables")
    st.code("employees", language="text")

    schema_label = "Hide database schema" if st.session_state.show_schema else "View database schema"
    if st.button(schema_label, icon=":material/schema:", width="stretch", key="schema_toggle_btn"):
        st.session_state.show_schema = not st.session_state.show_schema
        st.rerun()

    st.divider()
    st.subheader("Engine architecture")
    st.write("Neural model: SQL-GPT (4.28M PyTorch)")
    st.write("Pre-flight: Typo, unit & multilingual normalizer")
    st.write("Safety: Schema guard & read-only authorizer")
    st.write("Fallback: Compositional semantic SQL planner")
    st.caption("100% local execution. No external LLM API.")


# ---------------- MAIN HEADER ----------------

st.title("Ask your database")
st.caption(
    "Retrieve information using English, conversational phrases, or Hinglish/Marathi instead of writing SQL."
)

# Warm up model resource
init_model()

# ---------------- SCHEMA VIEW ----------------

if st.session_state.show_schema:
    st.subheader("Database schema")
    try:
        st.code(load_schema_text(), language="sql")
    except Exception as error:
        st.error(str(error))


# ---------------- QUESTION INPUT ----------------

st.subheader("Enter your question")

examples = [
    "Show all employees",
    "Find employees from the IT department",
    "What is the average salary?",
    "Count employees in each department.",
    "Find employees earning more than their department's average salary.",
    "Rank employees by salary within each department.",
    "Give me the names of people making more than 1 lakh.",
    "80 hazaar se jyada salary wale employees dikhao.",
    "Show employee phone numbers.",
]

st.selectbox(
    "Try an example question",
    ["Choose an example..."] + examples,
    key="example_picker",
    on_change=apply_selected_example,
)

question = st.text_area(
    "Natural language question",
    placeholder="Example: Show employees earning more than 50000",
    height=100,
    key="question_input",
)

generate_button = st.button(
    "Generate SQL",
    icon=":material/play_arrow:",
    type="primary",
    width="stretch",
    key="generate_btn",
)


# ---------------- PROCESS QUESTION ----------------

if generate_button:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Analyzing question and generating SQL..."):
            result = process_question(question)

        st.session_state.last_result = result
        st.session_state.history.insert(
            0,
            {
                "question": question,
                "sql": result.get("sql"),
                "success": result.get("success", False),
                "engine": result.get("engine"),
            },
        )


# ---------------- DISPLAY RESULTS ----------------

result = st.session_state.last_result

if result:
    st.divider()

    engine_labels = {
        "neural_sql_gpt": "Neural SQL-GPT",
        "semantic_planner": "Semantic SQL Planner",
        "schema_guard": "Schema & Ambiguity Guard",
    }
    engine_name = engine_labels.get(result.get("engine", ""), "SQL-GPT")
    st.caption(f"Handled by: {engine_name}")

    if result.get("normalized_question"):
        st.info(
            f"Interpreted as: {result['normalized_question']}",
            icon=":material/translate:",
        )

    if result.get("engine") == "schema_guard":
        st.warning(
            result.get("error", "Question cannot be answered with the current schema."),
            title="Question outside schema or ambiguous",
            icon=":material/warning:",
        )
    else:
        st.subheader("Generated SQL")

        if result.get("sql"):
            st.code(result["sql"], language="sql")
        else:
            st.warning("The model did not generate SQL.")

        if result.get("success"):
            st.success("SQL query executed successfully.")

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Rows returned", result.get("row_count", 0))
            with col2:
                st.metric("Execution time", f'{result.get("execution_time", 0)} sec')

            st.subheader("Query results")

            rows = result.get("results", [])
            columns = result.get("columns", [])

            if rows:
                df = pd.DataFrame(rows, columns=columns)
                st.dataframe(
                    df,
                    hide_index=True,
                    alt="Query results returned from the employees SQLite database",
                )

                if result.get("truncated"):
                    st.warning("Only the first 100 rows are displayed.")

                csv = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download results as CSV",
                    data=csv,
                    file_name="sql_gpt_results.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )
            else:
                st.info("Query executed successfully. No matching records.")
        else:
            st.error(
                result.get("error", "Unknown error"),
                title="SQL execution failed",
            )


# ---------------- QUERY HISTORY ----------------

st.divider()
st.subheader("Recent query history")

if st.session_state.history:
    for item in st.session_state.history[:5]:
        with st.expander(item["question"]):
            st.code(item["sql"] or "No SQL generated", language="sql")
            if item["success"]:
                st.success("Executed successfully")
            elif item.get("engine") == "schema_guard":
                st.warning("Blocked by schema guard")
            else:
                st.error("Execution failed")
else:
    st.caption("Your recent questions will appear here.")


# ---------------- FOOTER ----------------

st.divider()
st.caption("SQL-GPT | Hybrid PyTorch GPT + Semantic SQL Planner | SQLite + Streamlit")
