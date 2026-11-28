"""Unit tests (stdlib unittest). Run with:  python -m unittest discover -s tests -v"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sfva import config as C  # noqa: E402
from sfva.data_generation import generate_actuals, generate_budget  # noqa: E402
from sfva.forecasting import backtest, compare_models  # noqa: E402
from sfva.metrics import interval_coverage, mae, mape, rmse  # noqa: E402
from sfva.models import MODELS  # noqa: E402
from sfva.variance import build_monthly_report, revenue_bridge, summarise  # noqa: E402


class TestDataGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actuals = generate_actuals()
        cls.budget = generate_budget(cls.actuals)

    def test_reproducible(self):
        pd.testing.assert_frame_equal(self.actuals, generate_actuals())
        self.assertFalse(self.actuals.equals(generate_actuals(seed=7)))

    def test_shape_and_values(self):
        n_seg = len(C.REGIONS) * len(C.CATEGORIES)
        self.assertEqual(len(self.actuals), n_seg * C.N_MONTHS)
        self.assertTrue((self.actuals[["units", "avg_price", "revenue"]] > 0).all().all())
        np.testing.assert_allclose(self.actuals["revenue"], self.actuals["units"] * self.actuals["avg_price"],
                                   atol=0.01)

    def test_budget_covers_next_year(self):
        years = sorted(self.budget["date"].dt.year.unique())
        self.assertEqual(years[0], self.actuals["date"].dt.year.min() + 1)
        self.assertEqual(years[-1], self.actuals["date"].dt.year.max() + 1)


class TestMetrics(unittest.TestCase):
    def test_known_values(self):
        a, f = [100, 200, 400], [110, 180, 400]
        self.assertAlmostEqual(mae(a, f), 10.0)
        self.assertAlmostEqual(rmse(a, f), np.sqrt((100 + 400) / 3))
        self.assertAlmostEqual(mape(a, f), (10 + 10 + 0) / 3)
        self.assertAlmostEqual(interval_coverage(a, [90, 190, 300], [105, 250, 350]), 200 / 3)

    def test_mape_zero_actual_raises(self):
        with self.assertRaises(ValueError):
            mape([0, 1], [1, 1])


class TestModels(unittest.TestCase):
    def test_forecast_shape_and_intervals(self):
        idx = pd.date_range("2020-01-01", periods=48, freq="MS")
        t = np.arange(48)
        rng = np.random.default_rng(0)
        y = pd.Series(1000 * 1.01 ** t * (1 + 0.2 * np.sin(2 * np.pi * t / 12)) * rng.lognormal(0, 0.02, 48), idx)
        for name, fn in MODELS.items():
            with self.subTest(model=name):
                fc = fn(y, 12, 0.05)
                self.assertEqual(len(fc), 12)
                self.assertEqual(fc.index[0], pd.Timestamp("2024-01-01"))
                self.assertTrue((fc["lower"] <= fc["forecast"]).all())
                self.assertTrue((fc["forecast"] <= fc["upper"]).all())
                self.assertLess(mape(y.iloc[-12:].to_numpy() * 1.01 ** 12, fc["forecast"]), 15)


class TestBacktestAndVariance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        actuals = generate_actuals()
        cls.actuals = actuals
        cls.budget = generate_budget(actuals)
        fast = {"Seasonal Naive": MODELS["Seasonal Naive"], "Linear Regression": MODELS["Linear Regression"]}
        cls.bt = backtest(actuals, models=fast)
        cls.year = actuals["date"].dt.year.max()

    def test_time_split_has_no_leakage(self):
        self.assertEqual(self.bt["date"].min().year, self.year)
        self.assertEqual(self.bt["date"].nunique(), C.TEST_MONTHS)

    def test_comparison_table(self):
        table = compare_models(self.bt)
        self.assertEqual(list(table["rank"]), [1, 2])
        self.assertTrue(table["segment_MAPE_pct"].is_monotonic_increasing)

    def test_variance_identities(self):
        bt = self.bt[self.bt["model"] == "Linear Regression"]
        rep = build_monthly_report(self.actuals, self.budget, bt, self.year)
        np.testing.assert_allclose(rep["volume_variance"] + rep["price_variance"], rep["var_vs_budget"], atol=0.01)
        reg = summarise(rep, ["region"])
        np.testing.assert_allclose(reg["volume_variance"] + reg["price_variance"], reg["var_vs_budget"], atol=0.05)
        br = revenue_bridge(rep).set_index("step")["value"]
        self.assertAlmostEqual(br.iloc[0] + br.iloc[1:4].sum(), br.iloc[4], places=2)


class TestNotebook(unittest.TestCase):
    def test_notebook_is_valid_json(self):
        nb = json.loads((ROOT / "analysis.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreater(len(code), 5)
        for c in code:
            compile("".join(c["source"]), "<cell>", "exec")


if __name__ == "__main__":
    unittest.main()
