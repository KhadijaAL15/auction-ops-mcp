"""Generate synthetic inspection orders: the inventory process before the auction (demo data only).

Every vehicle in data/auctions.csv gets a finished order (registered -> scheduled -> inspected
-> listed), whose time to inspection matches its `inspection_hours`. On top come open orders
that are still waiting for an inspection on the demo date (`as_of` in config.toml).

Run after generate_data.py: uv run generate_inventory_data.py
"""
import tomllib

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
with open("config.toml", "rb") as f:
    AS_OF = pd.Timestamp(tomllib.load(f)["inventory"]["as_of"])

auctions = pd.read_csv("data/auctions.csv")

# Regions: Germany is split into four, other countries are one region each.
de_regions, de_p = ["DE-North", "DE-West", "DE-South", "DE-East"], [0.25, 0.35, 0.25, 0.15]
# Evaluators per region. DE-West has the most vehicles per evaluator on purpose (a pattern to find).
EVALUATORS = {"DE-North": 2, "DE-West": 2, "DE-South": 2, "DE-East": 1,
              "FR": 1, "IT": 1, "NL": 1, "AT": 1, "PL": 1}
# Typical one-way travel per visit in minutes: rural regions drive longer.
TRAVEL = {"DE-North": 45, "DE-West": 30, "DE-South": 40, "DE-East": 65,
          "FR": 50, "IT": 50, "NL": 30, "AT": 45, "PL": 70}


def region_for(country: np.ndarray) -> np.ndarray:
    return np.where(country == "DE", rng.choice(de_regions, len(country), p=de_p), country)


def evaluator_for(region: np.ndarray) -> np.ndarray:
    return np.array([f"EV-{r}-{rng.integers(1, EVALUATORS[r] + 1)}" for r in region])


def hours(h) -> pd.TimedeltaIndex:
    return pd.to_timedelta(np.asarray(h, dtype=float), unit="h")


def working_hours(ts) -> pd.Series:
    """Move a planned time into the 08:00-17:00 window of its day."""
    ts = pd.Series(ts)
    return ts.dt.normalize() + hours(8 + ts.dt.hour % 9) + pd.to_timedelta(ts.dt.minute, unit="min")


# 1) Finished orders, one per auction vehicle, consistent with auctions.csv.
n = len(auctions)
region = region_for(auctions["seller_country"].to_numpy())
# Inspections happen on working days between 08:00 and 16:30, 0-2 days before the listing,
# which goes live at 17:00 on the listing date.
listed_day = pd.to_datetime(auctions["listed_date"])
listed_at = listed_day + pd.Timedelta(hours=17)
days_before = rng.choice([0, 1, 2], n, p=[.3, .5, .2])
inspected_at = listed_day - pd.to_timedelta(days_before, unit="D") + hours(8 + rng.uniform(0, 8.5, n))
registered_at = inspected_at - hours(auctions["inspection_hours"])
scheduled_at = registered_at + hours(auctions["inspection_hours"] * rng.uniform(0.1, 0.5, n))
done = pd.DataFrame({
    "order_id": [f"O{200000 + i}" for i in range(n)],
    "vehicle_id": auctions["vehicle_id"],
    "region": region,
    "make": auctions["make"],
    "status": "listed",
    "registered_at": registered_at.dt.round("min"),
    "scheduled_at": scheduled_at.dt.round("min"),
    "planned_inspection_at": inspected_at.dt.round("min"),
    "evaluator_id": evaluator_for(region),
    "inspected_at": inspected_at.dt.round("min"),
    "listed_at": listed_at,
    "inspection_minutes": rng.normal(50, 10, n).clip(25).round().astype(int),
    "travel_minutes": np.array([rng.gamma(4, TRAVEL[r] / 4) for r in region]).round().astype(int),
})

# 2) Open orders on the demo date: not yet scheduled, or scheduled but not yet inspected.
m = 160
country = rng.choice(["DE", "FR", "IT", "NL", "AT", "PL"], m, p=[.62, .1, .08, .08, .06, .06])
o_region = region_for(country)
age_h = rng.gamma(1.6, 18, m)                                  # hours since registration
age_h[o_region == "DE-West"] *= 1.8                            # the stretched region waits longest
age_h = age_h.clip(0.5, 140).round(1)
o_registered = AS_OF - hours(age_h)
is_scheduled = rng.random(m) < np.clip(0.35 + age_h / 100, 0, 0.9)
plan_after_h = rng.gamma(2.0, 14, m)
plan_after_h[o_region == "DE-West"] *= 1.6
o_planned = working_hours(o_registered + hours(age_h * 0.6 + plan_after_h))  # some planned too late
o_evaluator = evaluator_for(o_region)
open_ = pd.DataFrame({
    "order_id": [f"O{200000 + n + i}" for i in range(m)],
    "vehicle_id": [f"V{100000 + n + i}" for i in range(m)],
    "region": o_region,
    "make": rng.choice(sorted(auctions["make"].unique()), m),
    "status": np.where(is_scheduled, "scheduled", "registered"),
    "registered_at": o_registered.round("min"),
    "scheduled_at": pd.Series(o_registered + hours(age_h * 0.5)).where(is_scheduled).dt.round("min"),
    "planned_inspection_at": pd.Series(o_planned).where(is_scheduled).dt.round("min"),
    "evaluator_id": pd.Series(o_evaluator).where(is_scheduled),
    "inspected_at": pd.NaT,
    "listed_at": pd.NaT,
    "inspection_minutes": pd.NA,
    "travel_minutes": pd.NA,
})

orders = pd.concat([done, open_], ignore_index=True)
orders.to_csv("data/inspection_orders.csv", index=False)
print(orders.shape, orders["status"].value_counts().to_dict())
