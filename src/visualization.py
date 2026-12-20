import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _empty_chart(title: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=title,
        annotations=[
            {
                "text": "No data available for this chart.",
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
            }
        ],
    )
    return fig


def sales_chart(df: pd.DataFrame) -> go.Figure:
    if df.empty or "sales" not in df.columns:
        return _empty_chart("Monthly Sales Trend")

    working = df.copy()
    if "month" not in working.columns:
        if "order_date" not in working.columns:
            return _empty_chart("Monthly Sales Trend")
        working["order_date"] = pd.to_datetime(working["order_date"], errors="coerce")
        working = working.dropna(subset=["order_date"])
        working["month"] = working["order_date"].dt.to_period("M").astype(str)
        monthly = (
            working.groupby("month", as_index=False)["sales"]
            .sum()
            .sort_values("month")
        )
    else:
        monthly = (
            working.groupby("month", as_index=False)["sales"]
            .sum()
            .sort_values("month")
        )

    if monthly.empty:
        return _empty_chart("Monthly Sales Trend")

    fig = px.line(
        monthly,
        x="month",
        y="sales",
        markers=True,
        title="Monthly Sales Trend",
        labels={"month": "Month", "sales": "Sales ($)"},
    )
    fig.update_layout(xaxis_type="category")
    return fig


def region_chart(df: pd.DataFrame) -> go.Figure:
    if df.empty or "region" not in df.columns or "sales" not in df.columns:
        return _empty_chart("Sales by Region")

    grouped = (
        df.groupby("region", as_index=False)["sales"]
        .sum()
        .sort_values("sales", ascending=False)
    )
    return px.bar(
        grouped,
        x="region",
        y="sales",
        title="Sales by Region",
        labels={"region": "Region", "sales": "Sales ($)"},
    )


def lowest_profit_chart(df: pd.DataFrame) -> go.Figure:
    if df.empty or "product_name" not in df.columns or "profit" not in df.columns:
        return _empty_chart("Lowest Profit Products")

    ordered = df.sort_values("profit", ascending=True).head(10)
    return px.bar(
        ordered,
        x="profit",
        y="product_name",
        orientation="h",
        title="Lowest Profit Products",
        labels={"profit": "Profit ($)", "product_name": "Product"},
    )
