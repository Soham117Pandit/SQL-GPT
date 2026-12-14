
import time

from backend.inference import generate_sql
from backend.query_preprocessor import load_schema_context, preprocess_question
from backend.schema_guard import check_schema_and_ambiguity
from backend.sql_planner import is_neural_sql_faithful, plan_sql
from backend.sql_validator import execute_readonly_query
from database.database import get_schema


def process_question(question: str):
    """
    Complete upgraded SQL-GPT pipeline:
    Question -> Preprocess -> Schema Guard -> Neural SQL-GPT + Verifier / Semantic Planner -> Read-only SQLite
    """

    if not question or not question.strip():
        return {
            "success": False,
            "error": "Please enter a question.",
        }

    start_time = time.perf_counter()

    try:
        schema_ctx = load_schema_context()
        prep = preprocess_question(question, schema_ctx=schema_ctx)

        # Step 1: Pre-flight schema and ambiguity check
        guard = check_schema_and_ambiguity(prep.normalized, schema_ctx=schema_ctx)
        if not guard.allowed:
            return {
                "success": False,
                "question": question,
                "normalized_question": prep.normalized if prep.was_modified else None,
                "preprocessing_notes": prep.notes,
                "sql": None,
                "engine": "schema_guard",
                "error_type": guard.error_type,
                "error": guard.reason,
                "execution_time": round(time.perf_counter() - start_time, 3),
            }

        # Step 2: Plan structured SQL and try Neural SQL-GPT for in-distribution queries
        planned_sql = plan_sql(prep.normalized, schema_ctx=schema_ctx)
        chosen_sql = planned_sql
        engine = "semantic_planner"

        neural_sql = generate_sql(prep.normalized)
        if is_neural_sql_faithful(
            prep.normalized, neural_sql, planned_sql, schema_ctx=schema_ctx
        ):
            chosen_sql = neural_sql
            engine = "neural_sql_gpt"

        if not chosen_sql or not chosen_sql.strip():
            return {
                "success": False,
                "question": question,
                "error": "The model did not generate a SQL query.",
            }

        # Step 3: Execute through the read-only SQL validator
        result = execute_readonly_query(chosen_sql)

        execution_time = round(time.perf_counter() - start_time, 3)

        # Step 4: Return complete response
        return {
            "success": result["success"],
            "question": question,
            "normalized_question": prep.normalized if prep.was_modified else None,
            "preprocessing_notes": prep.notes,
            "sql": chosen_sql,
            "engine": engine,
            "columns": result.get("columns", []),
            "results": result.get("rows", []),
            "row_count": result.get("row_count", 0),
            "truncated": result.get("truncated", False),
            "execution_time": execution_time,
            "error": result.get("error"),
        }

    except Exception as error:
        return {
            "success": False,
            "question": question,
            "error": str(error),
            "sql": None,
        }


def check_backend():
    """Check whether the database schema is accessible."""

    try:
        schema = get_schema()

        return {
            "status": "ready",
            "schema": schema
        }

    except Exception as error:
        return {
            "status": "error",
            "message": str(error)
        }


if __name__ == "__main__":

    print("================================")
    print("       SQL-GPT BACKEND")
    print("================================")

    status = check_backend()
    print("\nBackend Status:", status["status"])

    question = input("\nEnter your question: ")

    response = process_question(question)

    print("\nGenerated SQL:")
    print(response.get("sql"))

    if response["success"]:
        print("\nQuery executed successfully!")
        print("Rows returned:", response["row_count"])
        print("Execution time:", response["execution_time"], "seconds")

        print("\nResults:")
        for row in response["results"]:
            print(row)

    else:
        print("\nQuery failed:")
        print(response.get("error"))
