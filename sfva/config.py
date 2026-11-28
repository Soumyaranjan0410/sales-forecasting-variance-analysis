"""Central configuration: paths, calendar, and the synthetic business definition."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"

SEED = 42
START_DATE = "2021-01-01"
N_MONTHS = 60            # Jan-2021 .. Dec-2025 of actuals
SEASONAL_PERIOD = 12
TEST_MONTHS = 12         # hold out the final year (2025) for back-testing
HORIZON = 12             # forward forecast (2026)
INTERVAL_ALPHA = 0.05    # 95% prediction intervals

# Region-level demand scale and annual volume growth.
REGIONS = {
    "North": {"scale": 1.00, "growth": 0.06},
    "South": {"scale": 0.80, "growth": 0.09},
    "East":  {"scale": 1.15, "growth": 0.03},
    "West":  {"scale": 0.90, "growth": 0.05},
}

# Category base volume (units / month / region), price, price inflation and
# a multiplicative monthly seasonal profile (Jan..Dec, normalised in code).
CATEGORIES = {
    "Electronics": {
        "base_units": 1800, "base_price": 240.0, "price_inflation": 0.015,
        "season": [0.85, 0.78, 0.88, 0.90, 0.92, 0.95, 0.97, 1.00, 0.98, 1.02, 1.30, 1.45],
    },
    "Home & Kitchen": {
        "base_units": 3200, "base_price": 65.0, "price_inflation": 0.035,
        "season": [0.92, 0.88, 0.97, 1.00, 1.03, 1.00, 0.97, 1.00, 1.02, 1.03, 1.08, 1.10],
    },
    "Outdoor & Garden": {
        "base_units": 2100, "base_price": 90.0, "price_inflation": 0.030,
        "season": [0.55, 0.60, 0.85, 1.15, 1.40, 1.50, 1.45, 1.25, 1.00, 0.80, 0.60, 0.55],
    },
}

# Injected events in the final actuals year so the variance analysis has
# something to explain. Multipliers apply to units and/or price.
SCENARIO_EVENTS = [
    {"name": "Supply constraint", "region": "South", "category": "Electronics",
     "start": "2025-06-01", "end": "2025-09-01", "units": 0.80, "price": 1.00},
    {"name": "Q4 promotion", "region": "East", "category": "Home & Kitchen",
     "start": "2025-10-01", "end": "2025-12-01", "units": 1.12, "price": 0.93},
    {"name": "Hot summer", "region": "West", "category": "Outdoor & Garden",
     "start": "2025-05-01", "end": "2025-08-01", "units": 1.12, "price": 1.00},
]

# Budget = prior-year actuals x (1 + expected growth + stretch).
BUDGET_VOLUME_STRETCH = 0.01
BUDGET_PRICE_STRETCH = 0.005

NOISE_SIGMA_UNITS = 0.05
NOISE_SIGMA_PRICE = 0.01
