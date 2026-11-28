"""Run the full pipeline end to end: data -> back-test -> forecast -> variance -> charts.

Usage:  python run_all.py
All inputs are synthetic and generated locally with a fixed seed (no network needed).
"""
from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import pandas as pd

from sfva import config as C
from sfva import plots
from sfva.data_generation import generate_actuals, generate_budget, write_data
from sfva.forecasting import backtest, compare_models, forward_forecast
from sfva.variance import build_monthly_report, revenue_bridge, summarise

CSV_KW = dict(index=False, float_format="%.2f", date_format="%Y-%m-%d", encoding="utf-8-sig")


def main() -> dict:
    t_start = time.time()
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    C.CHART_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 Generating synthetic actuals and budget ...")
    actuals = generate_actuals()
    budget = generate_budget(actuals)
    write_data(actuals, budget)
    test_year = actuals["date"].max().year
    fwd_year = test_year + 1
    print(f"    actuals: {len(actuals)} rows ({actuals['date'].min():%Y-%m} to {actuals['date'].max():%Y-%m}), "
          f"budget: {len(budget)} rows")

    print(f"2/5 Back-testing models (train <= {test_year - 1}, test = {test_year}) ...")
    bt = backtest(actuals)
    table = compare_models(bt)
    best = table.iloc[0]["model"]
    bt.to_csv(C.OUTPUT_DIR / "backtest_forecasts.csv", **CSV_KW)
    table.to_csv(C.OUTPUT_DIR / "model_comparison.csv", **CSV_KW)
    with pd.option_context("display.width", 160, "display.float_format", "{:,.2f}".format):
        print(table.to_string(index=False))
    print(f"    selected model (lowest mean segment MAPE): {best}")

    print(f"3/5 Forward forecast for {fwd_year} with 95% intervals ...")
    fwd = forward_forecast(actuals, budget, best)
    fwd.to_csv(C.OUTPUT_DIR / f"forecast_{fwd_year}.csv", **CSV_KW)

    print(f"4/5 Variance analysis for {test_year} (actual vs budget vs forecast) ...")
    bt_best = bt[bt["model"] == best]
    report = build_monthly_report(actuals, budget, bt_best, test_year)
    by_region = summarise(report, ["region"])
    by_category = summarise(report, ["category"])
    br = revenue_bridge(report)
    report.to_csv(C.OUTPUT_DIR / f"variance_report_{test_year}.csv", **CSV_KW)
    by_region.to_csv(C.OUTPUT_DIR / f"variance_by_region_{test_year}.csv", **CSV_KW)
    by_category.to_csv(C.OUTPUT_DIR / f"variance_by_category_{test_year}.csv", **CSV_KW)
    br.to_csv(C.OUTPUT_DIR / f"revenue_bridge_{test_year}.csv", **CSV_KW)

    print("5/5 Rendering charts ...")
    charts = {
        "01_revenue_history.png": lambda p: plots.revenue_history(actuals, p),
        "02_backtest_total.png": lambda p: plots.backtest_total(actuals, bt, p),
        "03_model_mape.png": lambda p: plots.model_mape(table, p),
        "04_forecast_vs_budget.png": lambda p: plots.forward_total(actuals, fwd, p),
        "05_revenue_bridge.png": lambda p: plots.bridge(br, test_year, p),
        "06_variance_by_region.png": lambda p: plots.variance_by_region(by_region, p),
    }
    for name, fn in charts.items():
        plt.close(fn(C.CHART_DIR / name))

    total_fwd = fwd[fwd["region"] == "All"]
    summary = {
        "note": "All figures are computed from SYNTHETIC data generated with seed "
                f"{C.SEED}; they are not real business results.",
        "test_year": int(test_year),
        "selected_model": best,
        "model_comparison": table.round(2).to_dict(orient="records"),
        "variance": {
            "budget_revenue": round(float(report["budget_revenue"].sum()), 2),
            "actual_revenue": round(float(report["actual_revenue"].sum()), 2),
            "forecast_revenue": round(float(report["forecast_revenue"].sum()), 2),
            "var_vs_budget": round(float(report["var_vs_budget"].sum()), 2),
            "var_vs_budget_pct": round(float(report["var_vs_budget"].sum() / report["budget_revenue"].sum() * 100), 2),
            "var_vs_forecast": round(float(report["var_vs_forecast"].sum()), 2),
            "var_vs_forecast_pct": round(float(report["var_vs_forecast"].sum() / report["forecast_revenue"].sum() * 100), 2),
            "bridge": br.round(2).to_dict(orient="records"),
            "by_region": by_region[["region", "var_vs_budget", "var_vs_budget_pct",
                                    "volume_variance", "price_variance"]].round(2).to_dict(orient="records"),
        },
        "forward_forecast": {
            "year": int(fwd_year),
            "forecast_total": round(float(total_fwd["forecast"].sum()), 2),
            "budget_total": round(float(total_fwd["budget_revenue"].sum()), 2),
            "gap_vs_budget": round(float(total_fwd["forecast_vs_budget"].sum()), 2),
            "gap_vs_budget_pct": round(float(total_fwd["forecast_vs_budget"].sum()
                                             / total_fwd["budget_revenue"].sum() * 100), 2),
        },
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    (C.OUTPUT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    v, f = summary["variance"], summary["forward_forecast"]
    print("\n=== Key results (synthetic data) ===")
    print(f"{test_year} revenue: actual {plots.money(v['actual_revenue'])} vs budget "
          f"{plots.money(v['budget_revenue'])} -> {v['var_vs_budget_pct']:+.2f}% "
          f"| vs forecast {v['var_vs_forecast_pct']:+.2f}%")
    for row in v["bridge"]:
        print(f"    {row['step']:<20} {plots.money(row['value']):>10}")
    print(f"{fwd_year} forecast ({best}): {plots.money(f['forecast_total'])} vs budget "
          f"{plots.money(f['budget_total'])} -> gap {f['gap_vs_budget_pct']:+.2f}%")
    print(f"Outputs written to {C.OUTPUT_DIR} in {summary['runtime_seconds']}s")
    return summary


if __name__ == "__main__":
    main()
