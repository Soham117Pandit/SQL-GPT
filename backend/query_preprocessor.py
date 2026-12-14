"""Query preprocessing: typo correction, number normalization, and multilingual mapping."""

from dataclasses import dataclass, field
from difflib import get_close_matches
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "database" / "employees.db"

_DOMAIN_VOCAB = (
    "employees",
    "employee",
    "names",
    "name",
    "salaries",
    "salary",
    "departments",
    "department",
    "experience",
    "experienced",
    "years",
    "cities",
    "city",
    "average",
    "highest",
    "lowest",
    "minimum",
    "maximum",
    "total",
    "count",
    "unique",
    "distinct",
    "different",
    "duplicates",
    "between",
    "range",
    "through",
    "including",
    "bounds",
    "greater",
    "above",
    "below",
    "under",
    "exceeds",
    "ordered",
    "order",
    "orders",
    "descending",
    "ascending",
    "alphabetically",
    "show",
    "display",
    "list",
    "find",
    "records",
    "working",
    "earning",
    "details",
    "every",
    "paid",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "tenth",
    "categorize",
    "increment",
    "percentage",
    "contribution",
    "difference",
    "uppercase",
    "lowercase",
    "surname",
    "length",
    "combine",
    "extract",
    "running",
    "moving",
    "company",
    "overall",
    "excluding",
    "neither",
    "outside",
    "without",
    "having",
    "least",
    "equal",
    "equals",
    "exactly",
)

# Explicit short/common typos that edit-distance alone might miss (e.g. "sho" -> "show")
_TYPO_OVERRIDES: Dict[str, str] = {
    "sho": "show",
    "shw": "show",
    "employes": "employees",
    "employe": "employee",
    "emplyees": "employees",
    "salry": "salary",
    "salery": "salary",
    "salries": "salaries",
    "avrage": "average",
    "averge": "average",
    "avrg": "average",
    "departmnt": "department",
    "dept": "department",
    "depts": "departments",
    "higest": "highest",
    "heighest": "highest",
    "lowst": "lowest",
    "experince": "experience",
    "exprience": "experience",
    "exp": "experience",
}

# Hindi / Marathi / Hinglish phrase & word replacements (longest phrases first)
_MULTILINGUAL_PHRASES: Tuple[Tuple[str, str], ...] = (
    ("sabse jyada", "highest"),
    ("sabse zyada", "highest"),
    ("sabse jast", "highest"),
    ("saglyat jast", "highest"),
    ("saglyat jaast", "highest"),
    ("sabse kam", "lowest"),
    ("saglyat kami", "lowest"),
    ("se jyada", "greater than"),
    ("se zyada", "greater than"),
    ("peksha jast", "greater than"),
    ("peksha jaast", "greater than"),
    ("se kam", "less than"),
    ("peksha kami", "less than"),
    ("konala aahe", "who has"),
    ("kiski hai", "who has"),
    ("kiska hai", "who has"),
    ("kitne", "how many"),
    ("kitna", "how much"),
    ("kiti", "how many"),
    ("dikhao", "show"),
    ("dikhaao", "show"),
    ("dakhav", "show"),
    ("dakhava", "show"),
    ("batao", "show"),
    ("saare", "all"),
    ("sare", "all"),
    ("sagle", "all"),
    ("sagale", "all"),
    ("madhle", "from"),
    ("madhla", "from"),
    ("madhye", "in"),
    ("madhe", "in"),
    ("mein", "in"),
    ("ke", "from"),
    ("ki", "of"),
    ("ka", "of"),
    ("wale", "with"),
    ("waale", "with"),
    ("hai", ""),
    ("aahe", ""),
    ("aahet", ""),
)

_NUMBER_WORDS: Dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "fifteen": "15",
    "twenty": "20",
}

_ORDINAL_WORDS: Dict[str, int] = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "sixth": 6,
    "6th": 6,
    "seventh": 7,
    "7th": 7,
    "eighth": 8,
    "8th": 8,
    "ninth": 9,
    "9th": 9,
    "tenth": 10,
    "10th": 10,
}


@dataclass
class SchemaContext:
    """Live metadata loaded from the SQLite database."""

    tables: List[str] = field(default_factory=lambda: ["employees"])
    columns: List[str] = field(
        default_factory=lambda: ["id", "name", "department", "salary", "experience", "city"]
    )
    departments: List[str] = field(
        default_factory=lambda: ["IT", "HR", "Finance", "Marketing", "Operations"]
    )
    cities: List[str] = field(
        default_factory=lambda: [
            "Pune",
            "Mumbai",
            "Delhi",
            "Nagpur",
            "Bangalore",
            "Chennai",
            "Hyderabad",
        ]
    )
    names: List[str] = field(default_factory=list)


def load_schema_context(db_path: Path = DB_PATH) -> SchemaContext:
    """Inspect the SQLite database for live tables, columns, and distinct values."""
    ctx = SchemaContext()
    if not db_path.exists():
        return ctx

    conn = None
    try:
        conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        if tables:
            ctx.tables = tables

        if "employees" in ctx.tables:
            cols = [r[1] for r in conn.execute("PRAGMA table_info(employees)").fetchall()]
            if cols:
                ctx.columns = cols
            depts = [
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT department FROM employees WHERE department IS NOT NULL"
                ).fetchall()
            ]
            if depts:
                ctx.departments = depts
            cities = [
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT city FROM employees WHERE city IS NOT NULL"
                ).fetchall()
            ]
            if cities:
                ctx.cities = cities
            names = [
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT name FROM employees WHERE name IS NOT NULL"
                ).fetchall()
            ]
            if names:
                ctx.names = names
    except sqlite3.Error:
        pass
    finally:
        if conn is not None:
            conn.close()

    return ctx


@dataclass
class PreprocessedQuery:
    """Normalized representation of a user's natural-language question."""

    original: str
    normalized: str
    was_modified: bool
    detected_language: str
    notes: List[str] = field(default_factory=list)


def _normalize_numbers(text: str) -> str:
    """Convert commas, k/hazaar/lakh units, and written small numbers into digits."""
    # Remove thousands commas inside numbers: 50,000 -> 50000
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)

    # Convert Indian & shorthand multipliers: "1.5 lakh", "80 hazaar", "50k"
    def _mult(factor: int):
        def _repl(match: re.Match[str]) -> str:
            val = float(match.group(1))
            return str(int(round(val * factor)))

        return _repl

    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?)\b", _mult(100000), text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:hazaar|hajar)\b", _mult(1000), text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*k\b", _mult(1000), text, flags=re.IGNORECASE)

    # Convert standalone number words ("five" -> "5"), preserving "someone", etc.
    def _word_num(match: re.Match[str]) -> str:
        word = match.group(0)
        return _NUMBER_WORDS.get(word.lower(), word)

    pattern = r"\b(" + "|".join(_NUMBER_WORDS.keys()) + r")\b"
    text = re.sub(pattern, _word_num, text, flags=re.IGNORECASE)
    return text


def _normalize_multilingual(text: str) -> Tuple[str, bool]:
    """Translate common Hindi/Marathi/Hinglish keywords into English query terms."""
    changed = False
    updated = text

    # Handle post-positional comparisons like "80000 se jyada" -> "greater than 80000"
    postpos_patterns = (
        (r"\b(\d+)\s+(?:se\s+jyada|se\s+zyada|peksha\s+jast|peksha\s+jaast)\b", r"greater than \1"),
        (r"\b(\d+)\s+(?:se\s+kam|peksha\s+kami)\b", r"less than \1"),
    )
    for pat, repl in postpos_patterns:
        new_text = re.sub(pat, repl, updated, flags=re.IGNORECASE)
        if new_text != updated:
            updated = new_text
            changed = True

    for src, dst in _MULTILINGUAL_PHRASES:
        pattern = re.compile(r"\b" + re.escape(src) + r"\b", flags=re.IGNORECASE)
        if pattern.search(updated):
            updated = pattern.sub(dst, updated)
            changed = True
    updated = re.sub(r"\s+", " ", updated).strip()
    return updated, changed


def _correct_typos(text: str, protected_tokens: set[str]) -> Tuple[str, bool]:
    """Fix spelling mistakes on domain words while leaving entity names untouched."""
    changed = False
    tokens = re.findall(r"[A-Za-z0-9_'-]+|[^\w\s]|\s+", text)
    out: List[str] = []

    for tok in tokens:
        if not tok.isalpha() or len(tok) < 3:
            out.append(tok)
            continue

        low = tok.lower()
        if low in protected_tokens or low in _DOMAIN_VOCAB:
            out.append(tok)
            continue

        if low in _TYPO_OVERRIDES:
            out.append(_TYPO_OVERRIDES[low])
            changed = True
            continue

        # Fuzzy-match only longer words (len >= 5) to avoid corrupting short words
        if len(low) >= 5 and tok[0].islower():
            matches = get_close_matches(low, _DOMAIN_VOCAB, n=1, cutoff=0.86)
            if matches and matches[0] != low:
                out.append(matches[0])
                changed = True
                continue

        out.append(tok)

    return "".join(out), changed


def preprocess_question(question: str, schema_ctx: Optional[SchemaContext] = None) -> PreprocessedQuery:
    """Normalize numbers, multilingual phrases, and typos in a user question."""
    if schema_ctx is None:
        schema_ctx = load_schema_context()

    original = question.strip()
    notes: List[str] = []

    # Protect known entity values (departments, cities, employee names) from typo rewriting
    protected = {
        *(d.lower() for d in schema_ctx.departments),
        *(c.lower() for c in schema_ctx.cities),
        "bengaluru",
        "sales",
        "dubai",
        "ntile",
        "lead",
        "lag",
        "sql",
    }
    for full_name in schema_ctx.names:
        for part in full_name.split():
            protected.add(part.lower())

    step1 = _normalize_numbers(original)
    if step1 != original:
        notes.append("Normalized numeric expressions")

    step2, is_multilingual = _normalize_multilingual(step1)
    if is_multilingual:
        notes.append("Normalized Hindi/Marathi/Hinglish terms")

    step3, fixed_typos = _correct_typos(step2, protected)
    if fixed_typos:
        notes.append("Corrected domain spelling mistakes")

    step3 = re.sub(r"\s+", " ", step3).strip()
    detected_language = "hindi_marathi_hinglish" if is_multilingual else "english"

    return PreprocessedQuery(
        original=original,
        normalized=step3,
        was_modified=(step3.lower() != original.lower()),
        detected_language=detected_language,
        notes=notes,
    )


def parse_ordinal(token: str) -> Optional[int]:
    """Convert ordinal words like 'second', '6th' to an integer."""
    return _ORDINAL_WORDS.get(token.lower())
