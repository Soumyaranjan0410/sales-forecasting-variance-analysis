"""Actual vs Budget vs Forecast variance analysis (price / volume / mix).

Definitions (A = actual, B = budget, Q = units, P = average price, R = revenue):
    total variance  = AR - BR
    volume variance = (AQ - BQ) x BP          -- what the unit change was worth at budget price
    price variance  = (AP - BP) x AQ          -- price realised on the units actually sold
    volume + price  = total variance          (exact identity)

Across segments the volume variance is split further:
    quantity variance = (sum AQ - sum BQ) x (sum BR / sum BQ)   -- total units at budget avg price
    mix variance      = volume variance - quantity variance     -- shift toward higher/lower priced segments
"""
from __future__ import annotations

import pandas as pd

KEYS = ["region", "category"]


def build_monthly_report(actuals: pd.DataFrame, budget: pd.DataFrame, forecast: pd.DataFrame,
                         year: int) -> pd.DataFrame:
    """Segment x month table for `year` with budget and forecast variances.

    `forecast` must have columns date, region, category, forecast (e.g. the back-test
    forecast of the selected model, produced before the year started).
    """
    a = actuals[actuals["date"].dt.year == year]
    df = (a.merge(budget, on=["date", *KEYS], how="inner")
           .merge(forecast[["date", *KEYS, "forecast"]], on=["date", *KEYS], how="left"))
    df = df.rename(columns={"units": "actual_units", "avg_price": "actual_price",
                            "revenue": "actual_revenue", "forecast": "forecast_revenue"})
    df["var_vs_budget"] = df["actual_revenue"] - df["budget_revenue"]
    df["var_vs_budget_pct"] = df["var_vs_budget"] / df["budget_revenue"] * 100
    df["volume_variance"] = (df["actual_units"] - df["budget_units"]) * df["budget_price"]
    df["price_variance"] = (df["actual_price"] - df["budget_price"]) * df["actual_units"]
    df["var_vs_forecast"] = df["actual_revenue"] - df["forecast_revenue"]
    df["var_vs_forecast_pct"] = df["var_vs_forecast"] / df["forecast_revenue"] * 100
    df["forecast_vs_budget"] = df["forecast_revenue"] - df["budget_revenue"]
    cols = ["date", *KEYS, "actual_units", "budget_units", "actual_price", "budget_price",
            "actual_revenue", "budget_revenue", "forecast_revenue",
            "var_vs_budget", "var_vs_budget_pct", "volume_variance", "price_variance",
            "var_vs_forecast", "var_vs_forecast_pct", "forecast_vs_budget"]
    return df[cols].sort_values(["date", *KEYS]).reset_index(drop=True)


def summarise(report: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Aggregate the monthly report to `by` (e.g. ['region']) and recompute price/volume
    on aggregated quantities so the identity volume + price = total still holds."""
    g = report.groupby(by, as_index=False)[
        ["actual_units", "budget_units", "actual_revenue", "budget_revenue", "forecast_revenue"]].sum()
    out = g.copy()
    out["var_vs_budget"] = g["actual_revenue"] - g["budget_revenue"]
    out["var_vs_budget_pct"] = out["var_vs_budget"] / g["budget_revenue"] * 100
    out["var_vs_forecast"] = g["actual_revenue"] - g["forecast_revenue"]
    out["var_vs_forecast_pct"] = out["var_vs_forecast"] / g["forecast_revenue"] * 100
    # Price/volume at the finest grain (segment x month), then summed: additive and exact.
    pv = report.groupby(by, as_index=False)[["volume_variance", "price_variance"]].sum()
    return out.merge(pv, on=by)


def revenue_bridge(report: pd.DataFrame) -> pd.DataFrame:
    """Budget -> quantity -> mix -> price -> actual bridge for the whole report."""
    bq, aq = report["budget_units"].sum(), report["actual_units"].sum()
    br, ar = report["budget_revenue"].sum(), report["actual_revenue"].sum()
    volume = report["volume_variance"].sum()
    price = report["price_variance"].sum()
    quantity = (aq - bq) * (br / bq)
    mix = volume - quantity
    return pd.DataFrame({
        "step": ["Budget revenue", "Quantity variance", "Mix variance", "Price variance", "Actual revenue"],
        "kind": ["total", "delta", "delta", "delta", "total"],
        "value": [br, quantity, mix, price, ar],
    })
