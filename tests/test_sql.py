import sqlite3
import pandas as pd
import pytest

from src.sql_tools import run_query, validate_select_query


@pytest.fixture
def mem_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    df = pd.DataFrame(
        [
            {"order_id": "CA-1", "category": "Technology", "region": "West", "sales": 500.0, "profit": 100.0},
            {"order_id": "CA-2", "category": "Furniture", "region": "East", "sales": 200.0, "profit": -20.0},
        ]
    )
    df.to_sql("sales", conn, index=False)
    return conn


def test_valid_select_query(mem_conn: sqlite3.Connection) -> None:
    result = run_query(mem_conn, "SELECT category, SUM(sales) AS total_sales FROM sales GROUP BY category;")
    assert len(result) == 2
    assert set(result["category"]) == {"Technology", "Furniture"}


@pytest.mark.parametrize(
    "bad_query",
    [
        "DROP TABLE sales;",
        "DELETE FROM sales;",
        "UPDATE sales SET sales = 0;",
        "SELECT * FROM sales; DROP TABLE sales;",
        "SELECT * FROM sqlite_master;",
        "PRAGMA table_info(sales);",
    ],
)
def test_rejects_unsafe_queries(bad_query: str) -> None:
    with pytest.raises(ValueError):
        validate_select_query(bad_query)


def test_enforces_row_limit(mem_conn: sqlite3.Connection) -> None:
    result = run_query(mem_conn, "SELECT order_id FROM sales", max_rows=1)
    assert len(result) == 1
