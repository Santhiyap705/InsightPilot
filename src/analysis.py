import pandas as pd


def calculate_kpis(df: pd.DataFrame) -> dict[str, float | int]:
    revenue = float(df["sales"].sum()) if "sales" in df.columns else 0.0
    profit = float(df["profit"].sum()) if "profit" in df.columns else 0.0
    orders = int(df["order_id"].nunique()) if "order_id" in df.columns else int(len(df))
    margin_pct = round((profit / revenue) * 100, 2) if revenue else 0.0

    return {
        "total_revenue": round(revenue, 2),
        "total_profit": round(profit, 2),
        "total_orders": orders,
        "profit_margin_pct": margin_pct,
    }


def monthly_revenue_trend(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    working["order_date"] = pd.to_datetime(working["order_date"], errors="coerce")
    working = working.dropna(subset=["order_date"])
    working["month"] = working["order_date"].dt.to_period("M").astype(str)

    monthly = (
        working.groupby("month", as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("month")
        .reset_index(drop=True)
    )
    monthly["mom_growth_pct"] = monthly["sales"].pct_change().mul(100).round(2)
    return monthly


def category_performance(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("category", as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"), orders=("order_id", "nunique"))
        .sort_values("sales", ascending=False)
        .reset_index(drop=True)
    )
    grouped["margin_pct"] = (grouped["profit"] / grouped["sales"].replace(0, pd.NA) * 100).round(2)
    return grouped


def regional_comparison(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("region", as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("sales", ascending=False)
        .reset_index(drop=True)
    )


def lowest_profit_products(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    return (
        df.groupby(["product_name", "category"], as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"))
        .sort_values("profit", ascending=True)
        .head(top_n)
        .reset_index(drop=True)
    )
