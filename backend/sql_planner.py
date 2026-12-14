"""Compositional schema-aware semantic SQL planner and neural SQL verifier."""

import re
import sqlite3
from typing import Dict, List, Optional, Tuple

from backend.query_preprocessor import SchemaContext, load_schema_context, parse_ordinal

_KNOWN_EXTRA_CITIES = ("Bengaluru", "Dubai")
_KNOWN_EXTRA_DEPTS = ("Sales",)


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _extract_departments(q: str, ctx: SchemaContext) -> List[str]:
    candidates = list(dict.fromkeys(list(ctx.departments) + list(_KNOWN_EXTRA_DEPTS)))
    found: List[Tuple[int, str]] = []
    for dept in candidates:
        m = re.search(rf"\b{re.escape(dept)}\b", q, flags=re.IGNORECASE)
        if m:
            found.append((m.start(), dept))
    found.sort(key=lambda x: x[0])
    return [d for _, d in found]


def _extract_cities(q: str, ctx: SchemaContext) -> List[str]:
    candidates = list(dict.fromkeys(list(ctx.cities) + list(_KNOWN_EXTRA_CITIES)))
    found: List[Tuple[int, str]] = []
    for city in candidates:
        m = re.search(rf"\b{re.escape(city)}\b", q, flags=re.IGNORECASE)
        if m:
            found.append((m.start(), city))
    if not found:
        # Match unseen capitalized city names after "from <City>" or "outside <City>"
        m_unseen = re.search(r"\b(?:from|outside)\s+([A-Z][a-zA-Z]+)\b", q)
        if m_unseen:
            cand = m_unseen.group(1)
            known_depts = {d.lower() for d in list(ctx.departments) + list(_KNOWN_EXTRA_DEPTS)}
            if cand.lower() not in known_depts:
                found.append((m_unseen.start(), cand))
    found.sort(key=lambda x: x[0])
    return [c for _, c in found]


def _extract_names(q: str, ctx: SchemaContext) -> List[str]:
    found: List[Tuple[int, str]] = []
    for full_name in ctx.names:
        m = re.search(rf"\b{re.escape(full_name)}\b", q, flags=re.IGNORECASE)
        if m:
            found.append((m.start(), full_name))
    found.sort(key=lambda x: x[0])
    return [n for _, n in found]


def _extract_numeric_condition(clause_text: str, column: str) -> Optional[str]:
    """Parse comparison or BETWEEN conditions on a numeric column from a text span."""
    low = clause_text.lower()

    # BETWEEN A and B / from A to|through B / in the range A to B
    m_between = re.search(
        r"(?:between|from|in\s+the\s+range(?:\s+of)?)\s+(\d+)\s+(?:and|to|through|-)\s+(\d+)",
        low,
    )
    if m_between:
        a, b = m_between.group(1), m_between.group(2)
        return f"{column} BETWEEN {a} AND {b}"

    # >= / <= / > / < / =
    patterns: Tuple[Tuple[str, str], ...] = (
        (r"(?:greater\s+than\s+or\s+equal\s+to|>=|at\s+least)\s*(\d+)", ">="),
        (r"(?:less\s+than\s+or\s+equal\s+to|<=|at\s+most)\s*(\d+)", "<="),
        (
            r"(?:greater\s+than|more\s+than|above|over|exceeds?|higher\s+than|>)\s*(\d+)",
            ">",
        ),
        (r"(?:less\s+than|below|under|lower\s+than|<)\s*(\d+)", "<"),
        (r"(?:exactly|equals?|=)\s*(\d+)", "="),
    )
    for pat, op in patterns:
        m = re.search(pat, low)
        if m:
            return f"{column} {op} {m.group(1)}"
    return None


def _plan_window(q: str) -> Optional[str]:
    """Handle window functions and analytical ranking queries."""
    low = q.lower()

    # Running total
    if "running total" in low or "cumulative sum" in low:
        order_col = "id" if "id" in low else "salary"
        return (
            "SELECT id, name, salary, "
            f"SUM(salary) OVER (ORDER BY {order_col} ASC) AS running_total_salary "
            "FROM employees;"
        )

    # Moving average
    if "moving average" in low or "rolling average" in low:
        m_prev = re.search(r"previous\s+(\d+)", low)
        preceding = int(m_prev.group(1)) if m_prev else 2
        order_col = "id" if "id" in low else "salary"
        return (
            "SELECT id, name, salary, "
            f"ROUND(AVG(salary) OVER (ORDER BY {order_col} ASC ROWS BETWEEN {preceding} PRECEDING AND CURRENT ROW), 2) "
            "AS moving_avg_salary FROM employees;"
        )

    # NTILE
    if "ntile" in low or ("divide" in low and "salary groups" in low):
        m_n = re.search(r"ntile\s*\(?\s*(\d+)|into\s+(\d+)\s+salary\s+groups", low)
        buckets = int(next(g for g in m_n.groups() if g)) if m_n else 4
        return (
            "SELECT id, name, salary, "
            f"NTILE({buckets}) OVER (ORDER BY salary DESC) AS salary_group "
            "FROM employees;"
        )

    # LEAD / next lower salary
    if "lead" in low or "next lower salary" in low:
        return (
            "SELECT id, name, salary, "
            "LEAD(salary) OVER (ORDER BY salary DESC, id ASC) AS next_lower_salary "
            "FROM employees;"
        )

    # Percentage contribution to total salary
    if "percentage contribution" in low or ("contribution" in low and "total salary" in low):
        return (
            "SELECT id, name, salary, "
            "ROUND(salary * 100.0 / SUM(salary) OVER (), 2) AS salary_percentage "
            "FROM employees;"
        )

    # Difference between each employee's salary and their department's average
    if "difference" in low and "department" in low and "average" in low:
        return (
            "SELECT id, name, department, salary, "
            "ROUND(salary - AVG(salary) OVER (PARTITION BY department), 2) AS diff_from_dept_avg "
            "FROM employees;"
        )

    # Top N or Nth highest-paid in each department/city
    if "each department" in low or "each city" in low or "within each" in low:
        part_col = "city" if "city" in low else "department"

        m_top = re.search(r"\btop\s+(\d+)\b", low)
        if m_top:
            k = int(m_top.group(1))
            return (
                "WITH ranked AS ("
                f"SELECT *, ROW_NUMBER() OVER (PARTITION BY {part_col} ORDER BY salary DESC, id ASC) AS rnk "
                "FROM employees) "
                f"SELECT id, name, department, salary, experience, city FROM ranked WHERE rnk <= {k};"
            )

        m_ord = re.search(r"\b(second|2nd|third|3rd|fourth|4th|fifth|5th)\s+highest", low)
        if m_ord:
            rank_n = parse_ordinal(m_ord.group(1)) or 2
            return (
                "WITH ranked AS ("
                f"SELECT *, DENSE_RANK() OVER (PARTITION BY {part_col} ORDER BY salary DESC) AS rnk "
                "FROM employees) "
                f"SELECT id, name, department, salary, experience, city FROM ranked WHERE rnk = {rank_n};"
            )

    # Explicit ranking
    if re.search(r"\brank\b", low) and "salary" in low:
        if "within each department" in low or "by department" in low or "each department" in low:
            return (
                "SELECT id, name, department, salary, "
                "RANK() OVER (PARTITION BY department ORDER BY salary DESC) AS dept_rank "
                "FROM employees;"
            )
        direction = "ASC" if "lowest to highest" in low or "ascending" in low else "DESC"
        return (
            "SELECT id, name, department, salary, "
            f"RANK() OVER (ORDER BY salary {direction}) AS salary_rank "
            "FROM employees;"
        )

    return None


def _plan_bi(q: str, ctx: SchemaContext) -> Optional[str]:
    """Handle BI queries: CASE categorization, hypothetical increments, reports, ratios."""
    low = q.lower()

    # Department-wise comprehensive report
    if "department-wise report" in low or (
        "employee count" in low and "average salary" in low and "average experience" in low
    ):
        return (
            "SELECT department, "
            "COUNT(*) AS employee_count, "
            "ROUND(AVG(salary), 2) AS average_salary, "
            "MAX(salary) AS max_salary, "
            "MIN(salary) AS min_salary, "
            "ROUND(AVG(experience), 2) AS average_experience "
            "FROM employees "
            "GROUP BY department "
            "ORDER BY average_salary DESC;"
        )

    # Percentage of employees in each department / city
    if "percentage of employees" in low:
        group_col = "city" if "city" in low else "department"
        return (
            f"SELECT {group_col}, COUNT(*) AS employee_count, "
            "ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM employees), 2) AS percentage "
            f"FROM employees GROUP BY {group_col};"
        )

    # CASE categorization by experience (Junior / Mid-Level / Senior)
    if "categorize" in low and "experience" in low:
        return (
            "SELECT id, name, experience, "
            "CASE "
            "WHEN experience < 3 THEN 'Junior' "
            "WHEN experience <= 6 THEN 'Mid-Level' "
            "ELSE 'Senior' "
            "END AS seniority_level "
            "FROM employees;"
        )

    # CASE categorization by salary (Low / Medium / High)
    if "categorize" in low and "salar" in low:
        nums = re.findall(r"\b\d+\b", low)
        low_bound = nums[0] if len(nums) >= 1 else "60000"
        high_bound = nums[2] if len(nums) >= 3 else (nums[1] if len(nums) >= 2 else "90000")
        return (
            "SELECT id, name, salary, "
            "CASE "
            f"WHEN salary < {low_bound} THEN 'Low' "
            f"WHEN salary <= {high_bound} THEN 'Medium' "
            "ELSE 'High' "
            "END AS salary_category "
            "FROM employees;"
        )

    # Hypothetical X% increment
    m_inc = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:increment|raise|hike|increase)", low)
    if m_inc:
        pct = float(m_inc.group(1))
        factor = round(1.0 + pct / 100.0, 4)
        return (
            "SELECT id, name, salary AS current_salary, "
            f"ROUND(salary * {factor}, 2) AS incremented_salary "
            "FROM employees;"
        )

    # Highest salary per year of experience
    if "salary per year of experience" in low or "salary per experience" in low:
        return (
            "SELECT id, name, department, salary, experience, "
            "ROUND(salary * 1.0 / NULLIF(experience, 0), 2) AS salary_per_year "
            "FROM employees "
            "ORDER BY salary_per_year DESC LIMIT 1;"
        )

    # Only employee in their department in their city
    if "only employee" in low and "department" in low and "city" in low:
        return (
            "SELECT * FROM employees e "
            "WHERE (SELECT COUNT(*) FROM employees "
            "WHERE department = e.department AND city = e.city) = 1;"
        )

    # Which department/city spends the most or has highest/lowest average salary
    if ("which department" in low or "department with" in low) and (
        "spends the most" in low or "highest total" in low
    ):
        return (
            "SELECT department, SUM(salary) AS total_salary "
            "FROM employees GROUP BY department ORDER BY total_salary DESC LIMIT 1;"
        )

    if (
        ("which department" in low or "department with" in low or "which city" in low or "city with" in low)
        and ("highest average" in low or "pays its employees the best on average" in low or "best on average" in low)
    ):
        group_col = "city" if "city" in low else "department"
        return (
            f"SELECT {group_col}, ROUND(AVG(salary), 2) AS average_salary "
            f"FROM employees GROUP BY {group_col} ORDER BY average_salary DESC LIMIT 1;"
        )

    return None


def _plan_subquery(q: str, ctx: SchemaContext) -> Optional[str]:
    """Handle scalar and correlated subqueries."""
    low = q.lower()
    names = _extract_names(q, ctx)
    depts = _extract_departments(q, ctx)

    # Departments whose average salary > overall company average salary
    if "departments" in low and "average salary" in low and ("overall" in low or "company average" in low):
        op = "<" if ("less than" in low or "below" in low) else ">"
        return (
            "SELECT department, ROUND(AVG(salary), 2) AS average_salary "
            "FROM employees GROUP BY department "
            f"HAVING AVG(salary) {op} (SELECT AVG(salary) FROM employees);"
        )

    # Same department/city as <Person>, excluding <Person>
    if "same department as" in low and names:
        person = names[0]
        return (
            "SELECT * FROM employees "
            f"WHERE department = (SELECT department FROM employees WHERE name = {_sql_quote(person)}) "
            f"AND name != {_sql_quote(person)};"
        )
    if "same city as" in low and names:
        person = names[0]
        return (
            "SELECT * FROM employees "
            f"WHERE city = (SELECT city FROM employees WHERE name = {_sql_quote(person)}) "
            f"AND name != {_sql_quote(person)};"
        )

    # Earning more/less than <Person>
    if names and ("earn more than" in low or "salary" in low and ("more than" in low or "less than" in low)):
        person = names[0]
        op = "<" if "less than" in low else ">"
        return (
            "SELECT * FROM employees "
            f"WHERE salary {op} (SELECT salary FROM employees WHERE name = {_sql_quote(person)});"
        )

    # Earning more/less than every/all employee(s) in <Department>
    if depts and re.search(
        r"(?:more|greater|higher|less|lower)\s+than\s+(?:every|all)\s+employees?\s+in\b",
        low,
    ):
        dept = depts[0]
        op = "<" if any(w in low for w in ("less", "lower")) else ">"
        agg = "MIN" if op == "<" else "MAX"
        return (
            "SELECT * FROM employees "
            f"WHERE salary {op} (SELECT {agg}(salary) FROM employees WHERE department = {_sql_quote(dept)});"
        )

    # Correlated: department's / city's average salary
    if "department's average" in low or "their department" in low and "average" in low:
        op = "<" if ("less than" in low or "below" in low) else ">"
        return (
            "SELECT * FROM employees e "
            f"WHERE salary {op} (SELECT AVG(salary) FROM employees WHERE department = e.department);"
        )

    # Highest-paid / lowest-paid employee in each department or city
    if ("highest-paid employee in each" in low or "highest paid employee in each" in low
            or "lowest-paid employee in each" in low or "lowest paid employee in each" in low):
        group_col = "city" if "city" in low else "department"
        agg = "MIN" if "lowest" in low else "MAX"
        return (
            "SELECT * FROM employees e "
            f"WHERE salary = (SELECT {agg}(salary) FROM employees WHERE {group_col} = e.{group_col});"
        )

    # Company average salary / experience
    if "company average" in low or "average salary" in low and ("more than" in low or "less than" in low):
        col = "experience" if "experience" in low else "salary"
        op = "<" if ("less than" in low or "below" in low) else ">"
        return f"SELECT * FROM employees WHERE {col} {op} (SELECT AVG({col}) FROM employees);"

    return None


def _plan_string(q: str) -> Optional[str]:
    """Handle string functions and LIKE pattern matching."""
    low = q.lower()

    # Starts with / ends with / contains letter
    m_start = re.search(r"names?\s+starts?\s+with\s+['\"]?([A-Za-z]+)['\"]?", q, flags=re.IGNORECASE)
    if m_start:
        prefix = m_start.group(1)
        return f"SELECT * FROM employees WHERE name LIKE {_sql_quote(prefix + '%')};"

    m_end = re.search(r"names?\s+ends?\s+with\s+['\"]?([A-Za-z]+)['\"]?", q, flags=re.IGNORECASE)
    if m_end:
        suffix = m_end.group(1)
        return f"SELECT * FROM employees WHERE name LIKE {_sql_quote('%' + suffix)};"

    # Name length & filter by character count (check before general "contain" substring)
    if "length" in low and "name" in low:
        return "SELECT name, LENGTH(name) AS name_length FROM employees;"
    m_chars = re.search(r"names?\s+contain\s+(?:more\s+than|over|>)\s+(\d+)\s+characters", low)
    if m_chars:
        n = m_chars.group(1)
        return f"SELECT * FROM employees WHERE LENGTH(name) > {n};"

    m_contain = re.search(
        r"names?\s+contain(?:s)?\s+(?:the\s+letter\s+)?['\"]?([A-Za-z]+)['\"]?",
        q,
        flags=re.IGNORECASE,
    )
    if m_contain:
        sub = m_contain.group(1).lower()
        return f"SELECT * FROM employees WHERE LOWER(name) LIKE {_sql_quote('%' + sub + '%')};"

    # Surname
    m_surname = re.search(r"surname\s+is\s+['\"]?([A-Za-z]+)['\"]?", q, flags=re.IGNORECASE)
    if m_surname:
        surname = m_surname.group(1)
        return f"SELECT * FROM employees WHERE name LIKE {_sql_quote('% ' + surname)};"

    # Uppercase / Lowercase
    if "uppercase" in low:
        col = "department" if "department" in low else ("city" if "city" in low else "name")
        return f"SELECT UPPER({col}) AS {col}_upper FROM employees;"
    if "lowercase" in low:
        col = "department" if "department" in low else ("city" if "city" in low else "name")
        if "department" in low or "city" in low:
            return f"SELECT DISTINCT LOWER({col}) AS {col}_lower FROM employees;"
        return f"SELECT LOWER({col}) AS {col}_lower FROM employees;"

    # Combine name and department
    if "combine" in low and "name" in low and "department" in low:
        return "SELECT name || ' (' || department || ')' AS employee_department FROM employees;"

    # Extract first name
    if "extract" in low and "first name" in low:
        return (
            "SELECT name, "
            "CASE WHEN INSTR(name, ' ') > 0 "
            "THEN SUBSTR(name, 1, INSTR(name, ' ') - 1) "
            "ELSE name END AS first_name "
            "FROM employees;"
        )

    return None


def _plan_groupby(q: str) -> Optional[str]:
    """Handle GROUP BY and HAVING aggregations."""
    low = q.lower()
    if not any(kw in low for kw in ("each department", "each city", "by department", "by city", "having")):
        if not re.search(r"\b(departments?|cities)\s+(?:having|with)\b", low):
            return None

    group_col = "city" if "city" in low or "cities" in low else "department"

    # HAVING count filter (e.g. "departments having more than 3 employees", "cities having at least 3 employees")
    m_cnt = re.search(
        r"(?:having|with)\s+(more\s+than|greater\s+than|at\s+least|less\s+than|fewer\s+than)\s+(\d+)\s+employees",
        low,
    )
    if m_cnt:
        op_phrase, num = m_cnt.group(1), m_cnt.group(2)
        op = ">=" if "at least" in op_phrase else ("<" if ("less" in op_phrase or "fewer" in op_phrase) else ">")
        return (
            f"SELECT {group_col}, COUNT(*) AS employee_count "
            f"FROM employees GROUP BY {group_col} HAVING COUNT(*) {op} {num};"
        )

    # HAVING average salary filter
    m_avg = re.search(
        r"average\s+salary\s+(?:greater\s+than|more\s+than|above|at\s+least|less\s+than|below)\s+(\d+)",
        low,
    )
    if m_avg and ("having" in low or "departments with" in low or "cities with" in low):
        num = m_avg.group(1)
        op = "<" if ("less" in low or "below" in low) else (">=" if "at least" in low else ">")
        return (
            f"SELECT {group_col}, ROUND(AVG(salary), 2) AS average_salary "
            f"FROM employees GROUP BY {group_col} HAVING AVG(salary) {op} {num};"
        )

    # Plain GROUP BY aggregations
    if "count" in low or "how many" in low:
        return f"SELECT {group_col}, COUNT(*) AS employee_count FROM employees GROUP BY {group_col};"
    if "average" in low:
        target = "experience" if "experience" in low else "salary"
        return (
            f"SELECT {group_col}, ROUND(AVG({target}), 2) AS average_{target} "
            f"FROM employees GROUP BY {group_col};"
        )
    if "total" in low or "sum" in low:
        return f"SELECT {group_col}, SUM(salary) AS total_salary FROM employees GROUP BY {group_col};"
    if "highest" in low or "maximum" in low:
        return f"SELECT {group_col}, MAX(salary) AS highest_salary FROM employees GROUP BY {group_col};"
    if "lowest" in low or "minimum" in low:
        return f"SELECT {group_col}, MIN(salary) AS lowest_salary FROM employees GROUP BY {group_col};"

    return None


def _build_where_clauses(q: str, ctx: SchemaContext) -> Tuple[List[str], str]:
    """Extract WHERE predicates and boolean joiner ('AND' or 'OR')."""
    low = q.lower()
    clauses: List[str] = []

    depts = _extract_departments(q, ctx)
    cities = _extract_cities(q, ctx)
    names = _extract_names(q, ctx)

    # Department filters
    if depts:
        is_negated = bool(re.search(r"\b(neither|not\s+in|excluding|outside)\b", low))
        if len(depts) == 1:
            op = "!=" if is_negated else "="
            clauses.append(f"department {op} {_sql_quote(depts[0])}")
        else:
            vals = ", ".join(_sql_quote(d) for d in depts)
            op = "NOT IN" if is_negated else "IN"
            clauses.append(f"department {op} ({vals})")

    # City filters
    if cities:
        is_negated = bool(re.search(r"\b(not\s+from|outside|not\s+in|excluding)\b", low))
        if len(cities) == 1:
            op = "!=" if is_negated else "="
            clauses.append(f"city {op} {_sql_quote(cities[0])}")
        else:
            vals = ", ".join(_sql_quote(c) for c in cities)
            op = "NOT IN" if is_negated else "IN"
            clauses.append(f"city {op} ({vals})")

    # Name filter (e.g. "Display details of Rahul Sharma.")
    if names and "excluding" not in low:
        clauses.append(f"name = {_sql_quote(names[0])}")

    # Numeric filters: split on 'or'/'and' if both salary and experience appear
    has_salary_ref = bool(re.search(r"\b(salary|salaries|pay|earning|making|exceeds?)\b", low))
    has_exp_ref = bool(re.search(r"\b(experience|years)\b", low))

    # Detect explicit OR joining two numeric predicates (e.g. "earning less than 60000 or having more than 8 years")
    use_or = False
    if has_salary_ref and has_exp_ref:
        parts = re.split(r"\b(?:and|or|with|having)\b", q, flags=re.IGNORECASE)
        if re.search(r"\bor\b", q, flags=re.IGNORECASE):
            use_or = True
        for part in parts:
            p_low = part.lower()
            if re.search(r"\b(experience|years)\b", p_low):
                cond = _extract_numeric_condition(part, "experience")
                if cond:
                    clauses.append(cond)
            elif re.search(r"\b(salary|pay|earning|making|exceeds?|than)\b", p_low):
                cond = _extract_numeric_condition(part, "salary")
                if cond:
                    clauses.append(cond)
    elif has_salary_ref:
        cond = _extract_numeric_condition(q, "salary")
        if cond:
            clauses.append(cond)
    elif has_exp_ref:
        cond = _extract_numeric_condition(q, "experience")
        if cond:
            clauses.append(cond)

    joiner = " OR " if use_or else " AND "
    return clauses, joiner


def _plan_aggregate(q: str, where_sql: str) -> Optional[str]:
    """Handle single-row aggregate queries (COUNT, AVG, MAX, MIN, SUM, MAX-MIN)."""
    low = q.lower()

    # Difference between highest and lowest salary
    if "difference" in low and ("highest" in low or "max" in low) and ("lowest" in low or "min" in low):
        return f"SELECT MAX(salary) - MIN(salary) AS salary_difference FROM employees{where_sql};"

    # Count distinct departments / cities
    if ("how many" in low or "count" in low) and ("unique" in low or "distinct" in low or "different" in low):
        if "department" in low:
            return f"SELECT COUNT(DISTINCT department) AS unique_departments FROM employees{where_sql};"
        if "cit" in low:
            return f"SELECT COUNT(DISTINCT city) AS unique_cities FROM employees{where_sql};"

    # Count employees
    if re.search(r"\b(how many|count|number of)\b", low) and ("employee" in low or "staff" in low or "people" in low or where_sql):
        return f"SELECT COUNT(*) AS employee_count FROM employees{where_sql};"

    # Total salary / company spend on salaries
    if ("total salary" in low or "sum of salary" in low or "spend on salaries" in low) and "each" not in low:
        return f"SELECT SUM(salary) AS total_salary FROM employees{where_sql};"

    # Average salary / experience
    if "average" in low:
        col = "experience" if "experience" in low else "salary"
        return f"SELECT ROUND(AVG({col}), 2) AS average_{col} FROM employees{where_sql};"

    # Pure scalar MAX / MIN salary when asking for the salary figure (not "who" / ranking)
    if not re.search(r"\b(who|top|bottom|highest-paid|highest paid|lowest-paid|lowest paid|most\s+experienced)\b", low):
        if any(w in low for w in ("highest salary", "maximum salary", "max salary", "largest salary")):
            return f"SELECT MAX(salary) AS highest_salary FROM employees{where_sql};"
        if any(w in low for w in ("lowest salary", "minimum salary", "min salary", "smallest salary")):
            return f"SELECT MIN(salary) AS lowest_salary FROM employees{where_sql};"

    return None


def _extract_projections(q: str) -> Tuple[bool, List[str]]:
    """Determine DISTINCT flag and explicit SELECT columns from the question."""
    low = q.lower()

    # Distinct cities / departments / salaries
    if any(w in low for w in ("without duplicates", "unique", "distinct")):
        if "department" in low:
            return True, ["department"]
        if "cit" in low:
            return True, ["city"]
        if "salary" in low:
            return True, ["salary"]

    # Explicit projection phrases before filter/sort clauses
    head = re.split(
        r"\b(?:where|with|whose|which|is|are|in|by|ranked|who|earning|making|from|working|ordered|sorted|having|greater|less|above|below|under|between|exceeds)\b",
        low,
        maxsplit=1,
    )[0]

    # When asking "who ..." without explicit column list (or asking for "employees" plural), return all columns (*)
    if re.search(r"\bwho\b", low) and not re.search(r"\b(names?|ids?)\b", head):
        return False, []
    if re.search(r"\bemployees\b", head) and "names" not in head and "ids" not in head:
        return False, []

    cols: List[str] = []
    if re.search(r"\bids?\b", head):
        cols.append("id")
    if re.search(r"\bnames?\b", head):
        cols.append("name")
    if re.search(r"\bdepartments?\b", head):
        cols.append("department")
    if re.search(r"\bsalar(?:y|ies)\b", head):
        cols.append("salary")
    if re.search(r"\bexperience\b", head):
        cols.append("experience")
    if re.search(r"\bcit(?:y|ies)\b", head):
        cols.append("city")

    if not cols and "names of people" in low:
        cols = ["name"]
    if not cols and re.search(r"\breturn\s+names\s+and\s+salaries\b", low):
        cols = ["name", "salary"]

    return False, cols


def _extract_order_limit(q: str) -> Tuple[Optional[str], Optional[int], Optional[int]]:
    """Extract ORDER BY, LIMIT, and OFFSET clauses."""
    low = q.lower()
    order_parts: List[str] = []
    limit: Optional[int] = None
    offset: Optional[int] = None

    # Ranked A to B (e.g. "ranked 6th to 10th by salary, highest first")
    m_range = re.search(r"ranked\s+(\d+)(?:st|nd|rd|th)?\s+to\s+(\d+)(?:st|nd|rd|th)?", low)
    if m_range:
        start_rank = int(m_range.group(1))
        end_rank = int(m_range.group(2))
        limit = max(1, end_rank - start_rank + 1)
        offset = max(0, start_rank - 1)
        order_parts.append("salary DESC")
        return ", ".join(order_parts), limit, offset

    # Nth highest-paid / Nth highest distinct salary
    m_nth = re.search(r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th)\s+(highest|lowest)", low)
    if m_nth:
        n = parse_ordinal(m_nth.group(1)) or 1
        direction = "DESC" if m_nth.group(2) == "highest" else "ASC"
        order_parts.append(f"salary {direction}")
        limit = 1
        offset = max(0, n - 1)
        return ", ".join(order_parts), limit, offset

    # Top N / Bottom N / First N / "the N employees with the highest|lowest" / "of the N highest|lowest"
    m_top = re.search(r"\b(top|first|bottom|last)\s+(\d+)\b", low)
    if m_top:
        kind, n_val = m_top.group(1), int(m_top.group(2))
        limit = n_val
        if kind in ("bottom", "last") or "lowest" in low:
            order_parts.append("salary ASC")
        elif "highest" in low or "paid" in low:
            order_parts.append("salary DESC")
    else:
        m_num_rank = re.search(
            r"\b(?:the\s+)?(\d+)\s+(?:employees?\s+with\s+the\s+|(?:highest|lowest)[\s-]+paid)\b|\b(?:the\s+)?(\d+)\s+(highest|lowest)\b",
            low,
        )
        if m_num_rank:
            n_val = int(m_num_rank.group(1) or m_num_rank.group(2))
            limit = n_val
            if "lowest" in low:
                order_parts.append("salary ASC")
            elif "highest" in low:
                order_parts.append("salary DESC")

    # Multi-column sort: "by department and then by salary in descending order"
    if "by department" in low and "by salary" in low:
        dept_dir = "DESC" if "department descending" in low else "ASC"
        sal_dir = "ASC" if ("ascending" in low or "lowest" in low) else "DESC"
        order_parts = [f"department {dept_dir}", f"salary {sal_dir}"]
        return ", ".join(order_parts), limit, offset

    # Single-column sorting
    if not order_parts:
        if "most experienced" in low:
            order_parts.append("experience DESC")
            limit = 1
        elif "lowest to highest" in low or "lowest pay to highest pay" in low or "lowest salary first" in low:
            order_parts.append("salary ASC")
        elif "highest to lowest" in low or "highest pay to lowest pay" in low or "highest salary first" in low or "highest first" in low:
            order_parts.append("salary DESC")
        elif any(p in low for p in ("most money", "highest-paid", "highest paid", "highest salary", "highest")):
            if any(w in low for w in ("who", "employee", "employees")):
                order_parts.append("salary DESC")
                if limit is None and not re.search(r"\b(all|sort|arrange|order|descending|employees)\b", low):
                    limit = 1
        elif any(p in low for p in ("paid the least", "lowest-paid", "lowest paid")):
            order_parts.append("salary ASC")
            if limit is None and not re.search(r"\b(all|sort|arrange|order|ascending|employees)\b", low):
                limit = 1
        elif "ordered by id" in low or "order by id" in low or "by id" in low:
            order_parts.append("id DESC" if "descending" in low else "id ASC")
        elif "by name" in low or "alphabetically" in low:
            order_parts.append("name DESC" if "descending" in low else "name ASC")
        elif "by experience" in low or "according to experience" in low:
            order_parts.append("experience ASC" if "ascending" in low else "experience DESC")
        elif "salary" in low and any(w in low for w in ("order", "sort", "arrange", "descending", "ascending")):
            direction = "ASC" if ("ascending" in low or "lowest" in low) else "DESC"
            order_parts.append(f"salary {direction}")

    return (", ".join(order_parts) if order_parts else None), limit, offset


def plan_sql(question: str, schema_ctx: Optional[SchemaContext] = None) -> Optional[str]:
    """Compile a normalized natural-language question into a SQLite SELECT query."""
    if schema_ctx is None:
        schema_ctx = load_schema_context()

    # Check specialized query families in priority order
    for planner in (_plan_window, lambda q: _plan_bi(q, schema_ctx), lambda q: _plan_subquery(q, schema_ctx), _plan_string, _plan_groupby):
        sql = planner(question)
        if sql:
            return sql

    clauses, joiner = _build_where_clauses(question, schema_ctx)
    where_sql = f" WHERE {joiner.join(clauses)}" if clauses else ""

    agg_sql = _plan_aggregate(question, where_sql)
    if agg_sql:
        return agg_sql

    distinct, cols = _extract_projections(question)
    select_prefix = "SELECT DISTINCT " if distinct else "SELECT "
    col_str = ", ".join(cols) if cols else "*"

    order_by, limit, offset = _extract_order_limit(question)
    order_sql = f" ORDER BY {order_by}" if order_by else ""
    limit_sql = f" LIMIT {limit}" if limit is not None else ""
    offset_sql = f" OFFSET {offset}" if offset is not None else ""

    return f"{select_prefix}{col_str} FROM employees{where_sql}{order_sql}{limit_sql}{offset_sql};"


def is_neural_sql_faithful(
    question: str,
    neural_sql: str,
    planned_sql: Optional[str],
    schema_ctx: Optional[SchemaContext] = None,
) -> bool:
    """Verify that neural SQL-GPT output executes cleanly and matches key query intent."""
    if not neural_sql or not neural_sql.strip():
        return False

    low_q = question.lower()
    low_n = neural_sql.lower()

    # Reject neural output if the question needs features outside SQL-GPT's vocabulary
    unsupported_markers = (
        "distinct", "without duplicates", "unique", "ids and", "employee names",
        "group", "each department", "each city", "having", "average experience",
        "like", "start with", "end with", "contain", "surname", "uppercase", "lowercase",
        "length", "combine", "extract", "rank", "ntile", "lead", "running total", "moving average",
        "percentage", "categorize", "increment", "per year", "report", "only employee",
        "same department", "company average", "every employee in", "neither", "outside", "not from",
        " or ", ">=", "<=", "exactly", "offset", "ranked", "second", "third",
        "alphabetically", "by name", "by experience", "by department",
    )
    if any(m in low_q for m in unsupported_markers):
        return False

    # Prevent spurious LIMIT 1 / ORDER BY / wrong column / wrong filter hallucinations
    if "limit 1" in low_n and not re.search(r"\b(top 1|bottom 1|1st|first|most|least|highest-paid|lowest-paid)\b", low_q):
        return False
    if "order by" in low_n and not re.search(r"\b(order|sort|arrange|top|bottom|highest|lowest|first|rank)\b", low_q):
        return False
    if "where" in low_n and ("all employees" in low_q and not _extract_departments(question, schema_ctx or load_schema_context()) and not _extract_cities(question, schema_ctx or load_schema_context())):
        return False

    # Compare planned SQL clauses if available: reject if a filter, aggregate, or sort column is missing/wrong
    if planned_sql:
        low_p = planned_sql.lower()
        for kw in ("where", "between", "avg(", "max(", "min(", "sum(", "count(", "order by", "limit"):
            if (kw in low_p) != (kw in low_n):
                return False
        m_ord_p = re.search(r"order\s+by\s+(\w+)\s+(asc|desc)", low_p)
        m_ord_n = re.search(r"order\s+by\s+(\w+)\s+(asc|desc)", low_n)
        if m_ord_p and m_ord_n and m_ord_p.groups() != m_ord_n.groups():
            return False
        # Verify literal entities (departments/cities) match
        for lit in re.findall(r"'([^']+)'", low_p):
            if f"'{lit}'" not in low_n:
                return False
        # Verify numeric thresholds match (strip ROUND(..., 2) precision digit from planned SQL)
        low_p_no_round = re.sub(r"round\(([^,]+),\s*\d+\)", r"\1", low_p)
        nums_p = re.findall(r"\b\d+\b", low_p_no_round)
        nums_n = re.findall(r"\b\d+\b", low_n)
        if nums_p != nums_n:
            return False

    # Confirm valid SQLite syntax via in-memory parse check
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute(
            "CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, department TEXT, salary INTEGER, experience INTEGER, city TEXT);"
        )
        conn.execute(f"EXPLAIN {neural_sql}")
        conn.close()
    except sqlite3.Error:
        return False

    return True
