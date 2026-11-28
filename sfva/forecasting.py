"""Time-based back-test, model comparison and forward forecast."""
from __future__ import annotations

import pandas as pd

from . import config as C
from .metrics import interval_coverage, mae, mape, rmse
from .models import MODELS

KEYS = ["region", "category"]


def _series(df: pd.DataFrame, value: str = "revenue") -> pd.Series:
    return df.set_index("date")[value].sort_index().asfreq("MS")


def iter_series(actuals: pd.DataFrame, include_total: bool = False):
    """Yield (region, category, monthly revenue series)."""
    for (region, category), g in actuals.groupby(KEYS, sort=True):
        yield region, category, _series(g)
    if include_total:
        total = actuals.groupby("date", as_index=False)["revenue"].sum()
        yield "All", "All", _series(total)


def backtest(actuals: pd.DataFrame, test_months: int = C.TEST_MONTHS,
             alpha: float = C.INTERVAL_ALPHA, models=None) -> pd.DataFrame:
    """Train on everything before the last `test_months`, forecast the hold-out.

    No information from the test window is used for fitting (strict time split).
    Returns one row per segment x model x test month.
    """
    models = models or MODELS
    rows = []
    for region, category, y in iter_series(actuals):
        train, test = y.iloc[:-test_months], y.iloc[-test_months:]
        for name, fn in models.items():
            fc = fn(train, test_months, alpha)
            rows.append(pd.DataFrame({
                "date": test.index, "region": region, "category": category, "model": name,
                "actual": test.to_numpy(), "forecast": fc["forecast"].to_numpy(),
                "lower": fc["lower"].to_numpy(), "upper": fc["upper"].to_numpy(),
            }))
    return pd.concat(rows, ignore_index=True)


def compare_models(bt: pd.DataFrame) -> pd.DataFrame:
    """Accuracy table: mean of per-segment metrics + metrics on the company total."""
    seg = bt.groupby(["model", *KEYS])[["actual", "forecast", "lower", "upper"]].apply(
        lambda g: pd.Series({
            "MAE": mae(g["actual"], g["forecast"]),
            "RMSE": rmse(g["actual"], g["forecast"]),
            "MAPE_pct": mape(g["actual"], g["forecast"]),
            "PI_coverage_pct": interval_coverage(g["actual"], g["lower"], g["upper"]),
        })
    ).groupby("model").mean()
    tot = bt.groupby(["model", "date"])[["actual", "forecast"]].sum().groupby("model").apply(
        lambda g: pd.Series({
            "total_MAE": mae(g["actual"], g["forecast"]),
            "total_RMSE": rmse(g["actual"], g["forecast"]),
            "total_MAPE_pct": mape(g["actual"], g["forecast"]),
        })
    )
    table = seg.rename(columns={"MAE": "segment_MAE", "RMSE": "segment_RMSE",
                                "MAPE_pct": "segment_MAPE_pct"}).join(tot)
    table = table.sort_values("segment_MAPE_pct")
    table.insert(0, "rank", range(1, len(table) + 1))
    return table.reset_index()


def forward_forecast(actuals: pd.DataFrame, budget: pd.DataFrame, model_name: str,
                     horizon: int = C.HORIZON, alpha: float = C.INTERVAL_ALPHA) -> pd.DataFrame:
    """Refit `model_name` on all actuals and forecast `horizon` months per segment and total.

    The company total is modelled directly (summing segment intervals is not valid).
    """
    fn = MODELS[model_name]
    b = budget.copy()
    b_total = b.groupby("date", as_index=False)["budget_revenue"].sum().assign(region="All", category="All")
    b = pd.concat([b[["date", *KEYS, "budget_revenue"]], b_total], ignore_index=True)
    rows = []
    for region, category, y in iter_series(actuals, include_total=True):
        fc = fn(y, horizon, alpha).rename_axis("date").reset_index()
        rows.append(fc.assign(region=region, category=category))
    out = pd.concat(rows, ignore_index=True).merge(b, on=["date", *KEYS], how="left")
    out["model"] = model_name
    out["forecast_vs_budget"] = out["forecast"] - out["budget_revenue"]
    out["forecast_vs_budget_pct"] = out["forecast_vs_budget"] / out["budget_revenue"] * 100
    cols = ["date", *KEYS, "model", "forecast", "lower", "upper", "budget_revenue",
            "forecast_vs_budget", "forecast_vs_budget_pct"]
    return out[cols].rename(columns={"lower": "lower_95", "upper": "upper_95"})
