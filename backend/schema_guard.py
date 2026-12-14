"""Pre-flight schema and ambiguity validation for natural language questions."""

from dataclasses import dataclass
import re
from typing import Optional

from backend.query_preprocessor import SchemaContext, load_schema_context

# Attributes frequently asked about that do not exist in the employees table
_MISSING_COLUMN_RULES = (
    (
        re.compile(r"\b(phone|mobile|cell|contact\s+number|telephone)\b", re.IGNORECASE),
        "phone number",
    ),
    (
        re.compile(r"\b(e-?mail|mail\s+id|email\s+address(?:es)?)\b", re.IGNORECASE),
        "email address",
    ),
    (
        re.compile(
            r"\b(age|older\s+than|younger\s+than|birth\s*date|dob|date\s+of\s+birth)\b",
            re.IGNORECASE,
        ),
        "age / birth date",
    ),
    (
        re.compile(
            r"\b(hired|hire\s+date|joined|joining\s+date|date\s+of\s+joining|recruit(?:ed|ment))\b",
            re.IGNORECASE,
        ),
        "hire date",
    ),
    (
        re.compile(r"\b(home\s+address|street|pincode|zip\s*code)\b", re.IGNORECASE),
        "street address",
    ),
    (
        re.compile(r"\b(gender|sex)\b", re.IGNORECASE),
        "gender",
    ),
    (
        re.compile(r"\b(bonus|commission|tax|deduction)\b", re.IGNORECASE),
        "bonus / tax",
    ),
    (
        re.compile(r"\b(manager|supervisor|boss|reports\s+to)\b", re.IGNORECASE),
        "manager",
    ),
    (
        re.compile(r"\b(performance\s+rating|rating|appraisal|kpi|review\s+score)\b", re.IGNORECASE),
        "performance rating",
    ),
)

_UNKNOWN_TABLE_RE = re.compile(
    r"\b(?:show|list|display|get|find|fetch|count|all)\b.*\b"
    r"(products?|orders|customers?|invoices?|sales\s+records?|projects?|tasks?|users?|students?)\b",
    re.IGNORECASE,
)

_AMBIGUOUS_PATTERNS = (
    re.compile(r"^\s*(?:show|find|get|who\s+is)\s+(?:the\s+)?best\s+employee\s*[?.!]*\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:show|find|get|who\s+is)\s+(?:the\s+)?worst\s+employee\s*[?.!]*\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:show|find|get|who\s+is)\s+(?:the\s+)?top\s+performer\s*[?.!]*\s*$", re.IGNORECASE),
)


@dataclass
class GuardResult:
    """Result of checking whether a question is answerable by the current schema."""

    allowed: bool
    reason: Optional[str] = None
    error_type: Optional[str] = None


def check_schema_and_ambiguity(
    question: str,
    schema_ctx: Optional[SchemaContext] = None,
) -> GuardResult:
    """Reject out-of-schema or subjective/ambiguous questions with clear guidance."""
    if schema_ctx is None:
        schema_ctx = load_schema_context()

    cols_str = ", ".join(schema_ctx.columns)
    tables_str = ", ".join(schema_ctx.tables)

    for pattern, missing_label in _MISSING_COLUMN_RULES:
        if pattern.search(question):
            return GuardResult(
                allowed=False,
                error_type="out_of_schema_column",
                reason=(
                    f"Cannot answer: the database does not have a '{missing_label}' column. "
                    f"Available columns in `employees`: {cols_str}."
                ),
            )

    table_match = _UNKNOWN_TABLE_RE.search(question)
    if table_match:
        entity = table_match.group(1)
        if entity.lower().rstrip("s") not in {t.lower().rstrip("s") for t in schema_ctx.tables}:
            return GuardResult(
                allowed=False,
                error_type="out_of_schema_table",
                reason=(
                    f"Cannot answer: no '{entity}' table exists in the database. "
                    f"Available table(s): {tables_str} (columns: {cols_str})."
                ),
            )

    for pattern in _AMBIGUOUS_PATTERNS:
        if pattern.search(question):
            return GuardResult(
                allowed=False,
                error_type="ambiguous_question",
                reason=(
                    "Ambiguous request: the database has no performance or rating column to define 'best' or 'worst'. "
                    "Please specify a metric such as 'highest salary' or 'most experience'."
                ),
            )

    return GuardResult(allowed=True)
