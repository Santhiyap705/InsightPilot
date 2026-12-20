import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from src.agent import ask_analyst
from src.analysis import calculate_kpis, lowest_profit_products
from src.config import get_settings
from src.data_loader import load_data
from src.database import create_database
from src.visualization import lowest_profit_chart, region_chart, sales_chart

st.set_page_config(
    page_title="InsightPilot — AI Data Analyst",
    page_icon="🪻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Violet Executive Light Palette
PALETTE = {
    "bg": "#F9F6FF",
    "sidebar_bg": "#EFE8FF",
    "surface": "#FFFFFF",
    "border": "#DDD2F7",
    "violet_deep": "#4C1D95",
    "violet_primary": "#6D28D9",
    "violet_vivid": "#7C3AED",
    "violet_soft": "#A78BFA",
    "violet_tint": "#F3EEFF",
    "text": "#2E1065",
    "muted": "#5B4B8A",
}

st.markdown(
    f"""
    <style>
        .stApp {{
            background: linear-gradient(180deg, #FDFBFF 0%, {PALETTE["bg"]} 100%);
            color: {PALETTE["text"]};
        }}
        .hero-banner {{
            background: linear-gradient(120deg, {PALETTE["violet_deep"]} 0%, {PALETTE["violet_primary"]} 55%, {PALETTE["violet_soft"]} 100%);
            border-radius: 16px;
            padding: 1.4rem 1.7rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 10px 26px rgba(76, 29, 149, 0.16);
        }}
        .hero-title {{
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
            color: #FFFFFF;
        }}
        .hero-sub {{
            color: #EDE9FE;
            margin: 0.35rem 0 0 0;
            font-size: 0.96rem;
        }}
        .kpi-card {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 5px solid var(--kpi-accent, {PALETTE["violet_primary"]});
            border-radius: 14px;
            padding: 1rem 1.2rem;
            box-shadow: 0 4px 14px rgba(76, 29, 149, 0.06);
        }}
        .kpi-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {PALETTE["muted"]};
            font-weight: 700;
        }}
        .kpi-value {{
            font-size: 1.6rem;
            font-weight: 700;
            color: {PALETTE["text"]};
            margin-top: 0.25rem;
        }}
        .stButton > button {{
            background: {PALETTE["surface"]};
            color: {PALETTE["text"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["violet_vivid"]};
            border-radius: 10px;
            text-align: left;
            font-weight: 500;
            transition: all 0.14s ease;
        }}
        .stButton > button:hover {{
            background: {PALETTE["violet_tint"]};
            border-color: {PALETTE["violet_soft"]};
            border-left-color: {PALETTE["violet_deep"]};
            color: {PALETTE["violet_deep"]};
        }}
        [data-testid="stSidebar"] {{
            background: {PALETTE["sidebar_bg"]};
            border-right: 1px solid {PALETTE["border"]};
        }}
        [data-testid="stSidebar"] * {{
            color: {PALETTE["text"]};
        }}
        .stChatMessage {{
            border-radius: 12px;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi_card(label: str, value: str, accent: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="--kpi-accent: {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig, line_color: str = "#6D28D9", palette: list[str] | None = None):
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF7FF",
        font={"color": "#2E1065", "family": "Inter, sans-serif"},
        title={"font": {"color": "#2E1065", "size": 16}},
        margin={"l": 24, "r": 24, "t": 54, "b": 24},
        xaxis={"gridcolor": "#EDE9FE", "zerolinecolor": "#DDD2F7"},
        yaxis={"gridcolor": "#EDE9FE", "zerolinecolor": "#DDD2F7"},
    )
    if fig.data:
        trace_type = getattr(fig.data[0], "type", "")
        if trace_type == "scatter":
            fig.update_traces(
                line={"color": line_color, "width": 3},
                marker={"color": "#8B5CF6", "size": 7, "line": {"color": "#FFFFFF", "width": 1.5}},
            )
        elif trace_type == "bar":
            colors = palette or ["#4C1D95", "#6D28D9", "#7C3AED", "#8B5CF6", "#A78BFA"]
            fig.update_traces(marker={"color": colors, "line": {"width": 0}})
    return fig


st.markdown(
    """
    <div class="hero-banner">
        <h1 class="hero-title">InsightPilot — Autonomous AI Data Analyst</h1>
        <p class="hero-sub">Guarded SQLite • LangGraph + Gemini • Interactive Business Telemetry</p>
    </div>
    """,
    unsafe_allow_html=True,
)

settings = get_settings()
db_path = settings.get("db_path") or "sales.db"

with st.sidebar:
    st.markdown("### Control Center")
    uploaded = st.file_uploader("Upload CSV dataset", type=["csv"])

    if uploaded is not None:
        upload_path = Path("data") / "uploaded_sales.csv"
        upload_path.parent.mkdir(parents=True, exist_ok=True)
        upload_path.write_bytes(uploaded.getvalue())
        df_uploaded = load_data(upload_path)
        conn_tmp = create_database(df_uploaded, db_path=db_path)
        conn_tmp.close()
        st.cache_data.clear()
        st.success(f"Loaded {len(df_uploaded):,} rows into `{db_path}`")

    st.caption(f"Active DB: `{db_path}`")
    st.divider()

    st.markdown("### Quick Prompts")
    examples = [
        "Which region has the highest total sales and profit?",
        "What are the top 5 sub-categories by sales?",
        "Which month had the highest sales?",
        "What is the average discount by category?",
    ]
    for q in examples:
        if st.button(q, use_container_width=True):
            st.session_state["pending_question"] = q

if not Path(db_path).exists():
    st.error(f"Database `{db_path}` not found. Run your data loader smoke test first.")
    st.stop()

conn = sqlite3.connect(db_path, check_same_thread=False)


@st.cache_data(show_spinner=False)
def load_sales_table(path: str) -> pd.DataFrame:
    with sqlite3.connect(path) as c:
        return pd.read_sql_query("SELECT * FROM sales", c)


sales_df = load_sales_table(db_path)
kpis = calculate_kpis(sales_df)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Total Revenue", f"${kpis['total_revenue']:,.2f}", PALETTE["violet_deep"])
with c2:
    render_kpi_card("Total Profit", f"${kpis['total_profit']:,.2f}", PALETTE["violet_primary"])
with c3:
    render_kpi_card("Total Orders", f"{kpis['total_orders']:,}", PALETTE["violet_vivid"])
with c4:
    render_kpi_card("Profit Margin", f"{kpis['profit_margin_pct']:.2f}%", PALETTE["violet_soft"])

st.write("")
tab_chat, tab_charts = st.tabs(["💬 Ask the Analyst", "📊 Visual Overview"])

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    question = st.chat_input("Ask about sales, profit, regions, discounts, or products...")
    if "pending_question" in st.session_state:
        question = st.session_state.pop("pending_question")

    if question:
        with st.spinner("Generating guarded SQL and analyzing results..."):
            result = ask_analyst(conn, question)
        st.session_state["messages"].append({"question": question, "result": result})

    for item in st.session_state["messages"]:
        q = item["question"]
        res = item["result"]

        with st.chat_message("user"):
            st.write(q)

        with st.chat_message("assistant"):
            st.write(res["answer"])
            if res.get("sql"):
                with st.expander("View Guarded SQL"):
                    st.code(res["sql"], language="sql")
            result_df = res.get("data")
            if isinstance(result_df, pd.DataFrame) and not result_df.empty:
                st.dataframe(result_df, use_container_width=True)

with tab_charts:
    left, right = st.columns(2)
    with left:
        fig_sales = style_plotly_fig(sales_chart(sales_df), line_color="#6D28D9")
        st.plotly_chart(fig_sales, use_container_width=True)
    with right:
        fig_region = style_plotly_fig(
            region_chart(sales_df),
            palette=["#4C1D95", "#6D28D9", "#8B5CF6", "#C4B5FD"],
        )
        st.plotly_chart(fig_region, use_container_width=True)

    worst_df = lowest_profit_products(sales_df, top_n=10)
    fig_worst = style_plotly_fig(
        lowest_profit_chart(worst_df),
        palette=["#3B0764", "#4C1D95", "#6D28D9", "#7C3AED", "#A78BFA"],
    )
    st.plotly_chart(fig_worst, use_container_width=True)

conn.close()