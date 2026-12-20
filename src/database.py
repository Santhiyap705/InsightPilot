import sqlite3
import pandas as pd
from src.config import get_settings


def create_database(df: pd.DataFrame, db_path: str | None = None) -> sqlite3.Connection:
    resolved_path = db_path or get_settings()["db_path"] or "sales.db"
    conn = sqlite3.connect(resolved_path, check_same_thread=False)

    df_to_store = df.copy()
    for col in df_to_store.columns:
        if pd.api.types.is_datetime64_any_dtype(df_to_store[col]):
            df_to_store[col] = df_to_store[col].dt.strftime("%Y-%m-%d")

    df_to_store.to_sql("sales", conn, if_exists="replace", index=False)
    return conn


def get_schema_summary(conn: sqlite3.Connection, table_name: str = "sales") -> str:
    cursor = conn.execute(f"PRAGMA table_info({table_name})")
    columns = [f"{row[1]} ({row[2]})" for row in cursor.fetchall()]
    return f"Table {table_name}: " + ", ".join(columns)
