"""Forecast accuracy metrics."""
import numpy as np


def mae(actual, forecast) -> float:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.mean(np.abs(a - f)))


def rmse(actual, forecast) -> float:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.sqrt(np.mean((a - f) ** 2)))


def mape(actual, forecast) -> float:
    """Mean absolute percentage error, in percent. Actuals must be non-zero."""
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    if np.any(a == 0):
        raise ValueError("MAPE is undefined when an actual value is zero")
    return float(np.mean(np.abs((a - f) / a)) * 100)


def interval_coverage(actual, lower, upper) -> float:
    """Share of actuals inside [lower, upper], in percent."""
    a = np.asarray(actual, float)
    return float(np.mean((a >= np.asarray(lower, float)) & (a <= np.asarray(upper, float))) * 100)
