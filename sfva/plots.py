"""Matplotlib charts. Each function returns the Figure and optionally saves a PNG."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import pandas as pd  # noqa: E402

from .models import MODELS  # noqa: E402

# Validated categorical order (light surface) + chart chrome.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
POSITIVE, NEGATIVE, NEUTRAL = "#257de0", "#ec4647", "#8c8c8c"   # diverging blue <-> red, gray totals

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def money(x: float, _pos=None) -> str:
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e6:
        return f"{sign}${x / 1e6:.1f}M"
    if x >= 1e3:
        return f"{sign}${x / 1e3:.0f}K"
    return f"{sign}${x:.0f}"


def _finish(fig, ax, title: str, subtitle: str | None, path: Path | None):
    ax.set_title(title, pad=24 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9.5, va="bottom")
    fig.tight_layout()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
    return fig


def revenue_history(actuals: pd.DataFrame, path: Path | None = None):
    df = actuals.pivot_table(index="date", columns="category", values="revenue", aggfunc="sum")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, col in enumerate(df.columns):
        ax.plot(df.index, df[col], color=SERIES[i], label=col)
        ax.annotate(col, (df.index[-1], df[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(money))
    ax.set_xlim(df.index[0], df.index[-1] + pd.DateOffset(months=9))
    ax.legend(loc="upper left", ncol=3)
    return _finish(fig, ax, "Monthly revenue by category",
                   "Synthetic data, all regions, Jan 2021 - Dec 2025", path)


def backtest_total(actuals: pd.DataFrame, bt: pd.DataFrame, path: Path | None = None):
    hist = actuals.groupby("date")["revenue"].sum()
    hist = hist[hist.index >= bt["date"].min() - pd.DateOffset(months=24)]
    fc = bt.groupby(["date", "model"])["forecast"].sum().unstack("model")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(hist.index, hist.values, color=INK, label="Actual", linewidth=2.2)
    for i, m in enumerate(MODELS):          # fixed order => a model keeps its colour
        if m in fc.columns:
            ax.plot(fc.index, fc[m], color=SERIES[i], label=m, linewidth=1.8, marker="o", markersize=3.5)
    ax.axvline(bt["date"].min(), color=AXIS, linewidth=1, linestyle="--")
    ax.text(bt["date"].min(), ax.get_ylim()[1], "  test period", color=INK_2, fontsize=9, va="top")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(money))
    ax.legend(loc="upper left", ncol=3)
    return _finish(fig, ax, "Back-test: company revenue, actual vs model forecasts",
                   "Models trained on 2021-2024, forecasting 2025 (sum of 12 segment forecasts)", path)


def model_mape(table: pd.DataFrame, path: Path | None = None):
    t = table.sort_values("segment_MAPE_pct", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(t["model"], t["segment_MAPE_pct"], color=SERIES[0], height=0.55)
    for y, v in enumerate(t["segment_MAPE_pct"]):
        ax.text(v, y, f" {v:.1f}%", va="center", color=INK, fontsize=9.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_xlim(0, t["segment_MAPE_pct"].max() * 1.18)
    return _finish(fig, ax, "Back-test accuracy: MAPE by model (lower is better)",
                   "Mean of 12 region x category series, 2025 hold-out", path)


def forward_total(actuals: pd.DataFrame, fwd: pd.DataFrame, path: Path | None = None):
    hist = actuals.groupby("date")["revenue"].sum()
    hist = hist[hist.index >= hist.index[-1] - pd.DateOffset(months=35)]
    f = fwd[(fwd["region"] == "All")].set_index("date")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(hist.index, hist.values, color=INK, label="Actual")
    ax.fill_between(f.index, f["lower_95"], f["upper_95"], color=SERIES[0], alpha=0.18, linewidth=0,
                    label="95% prediction interval")
    ax.plot(f.index, f["forecast"], color=SERIES[0], label=f"Forecast ({f['model'].iloc[0]})")
    ax.plot(f.index, f["budget_revenue"], color=SERIES[1], linestyle="--", label="Budget")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(money))
    ax.legend(loc="upper left", ncol=2)
    return _finish(fig, ax, "12-month forward forecast vs budget (company total)",
                   "Synthetic data; forecast for 2026 refitted on all 60 months of actuals", path)


def bridge(bridge_df: pd.DataFrame, year: int, path: Path | None = None):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    running = 0.0
    tops = []
    for i, row in bridge_df.reset_index(drop=True).iterrows():
        v = row["value"]
        if row["kind"] == "total":
            bottom, height, color, label = 0.0, v, NEUTRAL, money(v)
            running = v
        else:
            bottom = running if v >= 0 else running + v
            height, color = abs(v), (POSITIVE if v >= 0 else NEGATIVE)
            label = ("+" if v >= 0 else "") + money(v)
            running += v
        ax.bar(i, height, bottom=bottom, color=color, width=0.6)
        ax.text(i, bottom + height, label, ha="center", va="bottom", fontsize=9.5, color=INK)
        tops.append(running)
    for i in range(len(tops) - 1):
        ax.plot([i + 0.3, i + 0.7], [tops[i], tops[i]], color=AXIS, linewidth=1)
    vals = bridge_df["value"]
    totals = vals[bridge_df["kind"] == "total"]
    lo = min(totals.min(), min(tops)) - vals[bridge_df["kind"] == "delta"].abs().sum() * 1.2
    ax.set_ylim(lo, max(max(tops), totals.max()) + vals[bridge_df["kind"] == "delta"].abs().sum() * 0.6)
    ax.set_xticks(range(len(bridge_df)), [s.replace(" ", "\n", 1) for s in bridge_df["step"]])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(money))
    return _finish(fig, ax, f"Revenue bridge {year}: budget to actual",
                   "Blue = favourable, red = adverse. Y-axis does not start at zero.", path)


def variance_by_region(summary: pd.DataFrame, path: Path | None = None):
    s = summary.sort_values("var_vs_budget")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = range(len(s))
    h = 0.36
    ax.barh([i + h / 2 for i in y], s["volume_variance"], height=h, color=SERIES[0], label="Volume variance")
    ax.barh([i - h / 2 for i in y], s["price_variance"], height=h, color=SERIES[1], label="Price variance")
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(list(y), s["region"])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(money))
    for i, tot in zip(y, s["var_vs_budget"]):
        ax.text(1.01, i, f"Total {'+' if tot >= 0 else ''}{money(tot)}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=9, color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    return _finish(fig, ax, "Actual vs budget by region: volume and price variance",
                   "Full year 2025, synthetic data", path)
