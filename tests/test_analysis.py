import pandas as pd

from src.analysis import (
    calculate_kpis,
    category_performance,
    lowest_profit_products,
    monthly_revenue_trend,
)


def sample_sales_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "order_id": "O-1",
                "order_date": "2024-08-10",
                "category": "Technology",
                "region": "West",
                "product_name": "Router",
                "sales": 1000.0,
                "profit": 200.0,
            },
            {
                "order_id": "O-2",
                "order_date": "2024-09-15",
                "category": "Technology",
                "region": "West",
                "product_name": "Router",
                "sales": 500.0,
                "profit": -50.0,
            },
            {
                "order_id": "O-3",
                "order_date": "2024-09-20",
                "category": "Furniture",
                "region": "East",
                "product_name": "Chair",
                "sales": 500.0,
                "profit": -100.0,
            },
        ]
    )


def test_calculate_kpis() -> None:
    kpis = calculate_kpis(sample_sales_df())
    assert kpis["total_revenue"] == 2000.0
    assert kpis["total_profit"] == 50.0
    assert kpis["total_orders"] == 3
    assert kpis["profit_margin_pct"] == 2.5


def test_monthly_trend_sorts_chronologically_and_computes_mom() -> None:
    trend = monthly_revenue_trend(sample_sales_df())
    assert list(trend["month"]) == ["2024-08", "2024-09"]
    assert trend.loc[1, "mom_growth_pct"] == 0.0


def test_category_and_lowest_profit_products() -> None:
    cats = category_performance(sample_sales_df())
    assert cats.loc[0, "category"] == "Technology"

    worst = lowest_profit_products(sample_sales_df(), top_n=1)
    assert worst.loc[0, "product_name"] == "Chair"
