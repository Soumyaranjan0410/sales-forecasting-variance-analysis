"""Forecasting models with a common interface.

Every model takes a monthly revenue series (DatetimeIndex, freq "MS"), a horizon
and an interval alpha, and returns a DataFrame indexed by future month with
columns ``forecast``, ``lower`` and ``upper`` on the original revenue scale.

ETS, SARIMA and the regression are fitted on log(revenue): this turns the
multiplicative trend x seasonality into an additive structure and keeps the
intervals positive. Back-transformed point forecasts are the median, not the
mean, of the forecast distribution (a small, documented downward bias).
"""
from __future__ import annotations

import warnings
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .config import SEASONAL_PERIOD

M = SEASONAL_PERIOD


def _z(alpha: float) -> float:
    return NormalDist().inv_cdf(1 - alpha / 2)


def _future_index(y: pd.Series, h: int) -> pd.DatetimeIndex:
    return pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")


def _frame(idx, fc, lo, hi) -> pd.DataFrame:
    return pd.DataFrame({"forecast": np.asarray(fc, float), "lower": np.asarray(lo, float),
                         "upper": np.asarray(hi, float)}, index=idx)


def _prep(y: pd.Series) -> pd.Series:
    y = y.astype(float).asfreq("MS")
    if y.isna().any() or (y <= 0).any():
        raise ValueError("series must be complete and strictly positive")
    return y


def seasonal_naive(y: pd.Series, h: int, alpha: float) -> pd.DataFrame:
    """Benchmark: next year repeats the same month last year."""
    y = _prep(y)
    idx = _future_index(y, h)
    fc = np.resize(y.iloc[-M:].to_numpy(), h)
    sd = (y - y.shift(M)).dropna().std(ddof=1)
    k = np.floor(np.arange(h) / M) + 1           # seasons ahead
    half = _z(alpha) * sd * np.sqrt(k)
    return _frame(idx, fc, np.maximum(fc - half, 0), fc + half)


def holt_winters_ets(y: pd.Series, h: int, alpha: float) -> pd.DataFrame:
    """Holt-Winters as an ETS(A,Ad,A) state-space model on log revenue."""
    y = _prep(y)
    ly = np.log(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ETSModel(ly, error="add", trend="add", damped_trend=True,
                       seasonal="add", seasonal_periods=M).fit(disp=False)
        sf = res.get_prediction(start=len(ly), end=len(ly) + h - 1).summary_frame(alpha=alpha)
    idx = _future_index(y, h)
    return _frame(idx, np.exp(sf["mean"]), np.exp(sf["pi_lower"]), np.exp(sf["pi_upper"]))


def sarima(y: pd.Series, h: int, alpha: float, order=(1, 1, 1), seasonal_order=(0, 1, 1, M)) -> pd.DataFrame:
    """SARIMA(1,1,1)(0,1,1)12 on log revenue (the classic 'airline'-style model)."""
    y = _prep(y)
    ly = np.log(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(ly, order=order, seasonal_order=seasonal_order,
                      enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        fc = res.get_forecast(steps=h)
        ci = fc.conf_int(alpha=alpha)
    idx = _future_index(y, h)
    return _frame(idx, np.exp(fc.predicted_mean), np.exp(ci.iloc[:, 0]), np.exp(ci.iloc[:, 1]))


def _design(index: pd.DatetimeIndex, t0: pd.Timestamp) -> np.ndarray:
    t = ((index.year - t0.year) * 12 + (index.month - t0.month)).to_numpy(float)
    months = np.zeros((len(index), M - 1))
    for i, m in enumerate(index.month):
        if m > 1:
            months[i, m - 2] = 1.0
    return np.column_stack([t, months])


def linear_regression(y: pd.Series, h: int, alpha: float) -> pd.DataFrame:
    """scikit-learn baseline: log revenue ~ linear trend + month-of-year dummies."""
    y = _prep(y)
    ly = np.log(y.to_numpy())
    t0 = y.index[0]
    X = _design(y.index, t0)
    model = LinearRegression().fit(X, ly)
    resid = ly - model.predict(X)
    sd = np.sqrt(np.sum(resid ** 2) / (len(ly) - X.shape[1] - 1))
    idx = _future_index(y, h)
    pred = model.predict(_design(idx, t0))
    half = _z(alpha) * sd
    return _frame(idx, np.exp(pred), np.exp(pred - half), np.exp(pred + half))


MODELS = {
    "Seasonal Naive": seasonal_naive,
    "Holt-Winters (ETS)": holt_winters_ets,
    "SARIMA": sarima,
    "Linear Regression": linear_regression,
}
