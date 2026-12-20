import re
import sqlite3
import pandas as pd

FORBIDDEN_KEYWORDS = (
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "attach",
    "detach",
    "pragma",
    "vacuum",
    "replace",
    "truncate",
)


def validate_select_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty SQL string.")

    cleaned = query.strip()
    lowered = cleaned.lower()

    if not (lowered.startswith("select") or lowered.startswith("with")):
        raise ValueError("Only SELECT or CTE queries are allowed.")

    without_trailing_semicolon = cleaned[:-1].strip() if cleaned.endswith(";") else cleaned
    if ";" in without_trailing_semicolon:
        raise ValueError("Only a single SQL statement is allowed.")

    if re.search(rf"\b({'|'.join(FORBIDDEN_KEYWORDS)})\b", lowered):
        raise ValueError("Query contains forbidden SQL keywords.")

    if not re.search(r"\bfrom\s+sales\b", lowered):
        raise ValueError("Query must target the sales table.")

    return without_trailing_semicolon


def run_query(conn: sqlite3.Connection, query: str, max_rows: int = 500) -> pd.DataFrame:
    validated = validate_select_query(query)

    if not re.search(r"\blimit\b", validated.lower()):
        validated = f"{validated} LIMIT {int(max_rows)}"

    return pd.read_sql_query(f"{validated};", conn)
