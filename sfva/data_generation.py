"""Seeded, reproducible synthetic monthly sales actuals and budget."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _event_multiplier(region: str, category: str, dates: pd.DatetimeIndex, field: str) -> np.ndarray:
    mult = np.ones(len(dates))
    for ev in C.SCENARIO_EVENTS:
        if ev["region"] == region and ev["category"] == category:
            mask = (dates >= pd.Timestamp(ev["start"])) & (dates <= pd.Timestamp(ev["end"]))
            mult[mask] *= ev[field]
    return mult


def generate_actuals(seed: int = C.SEED, start: str = C.START_DATE, n_months: int = C.N_MONTHS) -> pd.DataFrame:
    """Monthly units, average selling price and revenue per region x category.

    units = base x region scale x growth trend x seasonality x lognormal noise x events
    price = base x inflation trend x small noise x events
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_months, freq="MS")
    t = np.arange(n_months)
    frames = []
    for region, r in C.REGIONS.items():
        for category, c in C.CATEGORIES.items():
            season = np.asarray(c["season"], dtype=float)
            season = season / season.mean()
            units = (
                c["base_units"] * r["scale"] * (1 + r["growth"]) ** (t / 12)
                * season[dates.month - 1]
                * rng.lognormal(0.0, C.NOISE_SIGMA_UNITS, n_months)
                * _event_multiplier(region, category, dates, "units")
            )
            price = (
                c["base_price"] * (1 + c["price_inflation"]) ** (t / 12)
                * (1 + rng.normal(0.0, C.NOISE_SIGMA_PRICE, n_months))
                * _event_multiplier(region, category, dates, "price")
            )
            units = np.round(units).astype(int)
            price = np.round(price, 2)
            frames.append(pd.DataFrame({
                "date": dates, "region": region, "category": category,
                "units": units, "avg_price": price, "revenue": np.round(units * price, 2),
            }))
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["date", "region", "category"]).reset_index(drop=True)


def generate_budget(actuals: pd.DataFrame) -> pd.DataFrame:
    """Budget for every year after the first actuals year, up to last year + 1.

    Volume budget = same month prior-year units x (1 + region growth + stretch).
    Price budget  = prior-year average price x (1 + category inflation + stretch).
    """
    a = actuals.assign(year=actuals["date"].dt.year, month=actuals["date"].dt.month)
    first, last = a["year"].min(), a["year"].max()
    frames = []
    for year in range(first + 1, last + 2):
        prev = a[a["year"] == year - 1]
        sums = prev.groupby(["region", "category"], as_index=False)[["revenue", "units"]].sum()
        sums["prev_avg_price"] = sums["revenue"] / sums["units"]
        b = prev.merge(sums[["region", "category", "prev_avg_price"]], on=["region", "category"])
        vol_growth = b["region"].map(lambda r: C.REGIONS[r]["growth"]) + C.BUDGET_VOLUME_STRETCH
        price_growth = b["category"].map(lambda c: C.CATEGORIES[c]["price_inflation"]) + C.BUDGET_PRICE_STRETCH
        b["budget_units"] = np.round(b["units"] * (1 + vol_growth)).astype(int)
        b["budget_price"] = np.round(b["prev_avg_price"] * (1 + price_growth), 2)
        b["budget_revenue"] = np.round(b["budget_units"] * b["budget_price"], 2)
        b["date"] = pd.to_datetime(dict(year=year, month=b["month"], day=1))
        frames.append(b[["date", "region", "category", "budget_units", "budget_price", "budget_revenue"]])
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["date", "region", "category"]).reset_index(drop=True)


def write_data(actuals: pd.DataFrame, budget: pd.DataFrame, data_dir=C.DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    actuals.to_csv(data_dir / "sales_actuals.csv", index=False, date_format="%Y-%m-%d")
    budget.to_csv(data_dir / "budget.csv", index=False, date_format="%Y-%m-%d")


def load_data(data_dir=C.DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    actuals = pd.read_csv(data_dir / "sales_actuals.csv", parse_dates=["date"])
    budget = pd.read_csv(data_dir / "budget.csv", parse_dates=["date"])
    return actuals, budget
