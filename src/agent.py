import os
import re
import sqlite3
from typing import Any, TypedDict

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph

from src.config import get_settings
from src.database import get_schema_summary
from src.sql_tools import run_query


class AgentState(TypedDict, total=False):
    question: str
    schema: str
    sql: str
    error: str | None
    retries: int
    result_df: pd.DataFrame
    answer: str


def _get_llm() -> ChatGoogleGenerativeAI:
    api_key = get_settings().get("gemini_api_key")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing in your .env file.")

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
    )


def _message_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def _extract_sql(raw_text: str) -> str:
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", raw_text, flags=re.IGNORECASE | re.DOTALL)
    sql = fenced.group(1) if fenced else raw_text
    return sql.strip()


def build_analyst_graph(conn: sqlite3.Connection, max_retries: int = 2):
    llm = _get_llm()

    def generate_sql_node(state: AgentState) -> dict[str, Any]:
        schema = state.get("schema") or get_schema_summary(conn)
        prior_error = state.get("error")
        prior_sql = state.get("sql", "")

        system_prompt = (
            "You are a senior SQLite data analyst. Generate ONE valid SQLite SELECT query "
            "using ONLY the table and columns in the provided schema.\n"
            "Rules:\n"
            "- Output ONLY the raw SQL query (no explanation, no markdown).\n"
            "- Query only the `sales` table.\n"
            "- Never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, or PRAGMA.\n"
            "- Use strftime('%Y-%m', order_date) when grouping by month.\n"
            "- Always include clear column aliases and a sensible LIMIT (<= 100) for rankings."
        )

        if prior_error:
            user_prompt = (
                f"Schema:\n{schema}\n\n"
                f"User Question: {state['question']}\n\n"
                f"Previous SQL failed:\n{prior_sql}\n"
                f"SQLite Error: {prior_error}\n\n"
                "Fix the SQL query and return ONLY the corrected SELECT statement."
            )
        else:
            user_prompt = f"Schema:\n{schema}\n\nUser Question: {state['question']}"

        response = llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        cleaned_sql = _extract_sql(_message_to_text(response.content))
        return {"schema": schema, "sql": cleaned_sql}

    def execute_sql_node(state: AgentState) -> dict[str, Any]:
        retries = state.get("retries", 0)
        try:
            df = run_query(conn, state["sql"], max_rows=200)
            return {"result_df": df, "error": None}
        except Exception as exc:
            return {"error": str(exc), "retries": retries + 1}

    def summarize_node(state: AgentState) -> dict[str, Any]:
        if state.get("error"):
            return {
                "answer": (
                    f"I could not complete a valid SQL query after {state.get('retries', 0)} attempts. "
                    f"Last error: {state['error']}"
                )
            }

        df = state.get("result_df", pd.DataFrame())
        if df.empty:
            return {"answer": "The query ran successfully, but no matching rows were found."}

        preview_csv = df.head(25).to_csv(index=False)
        prompt = (
            f"User Question: {state['question']}\n\n"
            f"Executed SQL:\n{state['sql']}\n\n"
            f"Query Results (CSV):\n{preview_csv}\n\n"
            "Provide a clear, concise executive summary answering the user's question based strictly "
            "on these numbers. Format currency with $ and percentages to 1-2 decimal places."
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        return {"answer": _message_to_text(response.content)}

    def route_after_execution(state: AgentState) -> str:
        if state.get("error") and state.get("retries", 0) <= max_retries:
            return "generate_sql"
        return "summarize"

    graph = StateGraph(AgentState)
    graph.add_node("generate_sql", generate_sql_node)
    graph.add_node("execute_sql", execute_sql_node)
    graph.add_node("summarize", summarize_node)

    graph.set_entry_point("generate_sql")
    graph.add_edge("generate_sql", "execute_sql")
    graph.add_conditional_edges(
        "execute_sql",
        route_after_execution,
        {"generate_sql": "generate_sql", "summarize": "summarize"},
    )
    graph.add_edge("summarize", END)

    return graph.compile()


def ask_analyst(conn: sqlite3.Connection, question: str) -> dict[str, Any]:
    app = build_analyst_graph(conn)
    final_state = app.invoke({"question": question, "retries": 0})
    return {
        "question": question,
        "sql": final_state.get("sql", ""),
        "data": final_state.get("result_df", pd.DataFrame()),
        "answer": final_state.get("answer", ""),
        "error": final_state.get("error"),
    }
