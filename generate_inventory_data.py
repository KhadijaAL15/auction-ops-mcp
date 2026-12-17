"""Generate synthetic inspection orders: the inventory process before the auction (demo data only).

Every vehicle in data/auctions.csv gets a finished order (registered -> scheduled -> inspected
-> QA -> listed), whose time to inspection matches its `inspection_hours`. On top come orders
that are still open on the demo date (`as_of` in config.toml): waiting for an inspection, or
inspected and waiting for QA, in rework, or ready to list.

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
# Moving a time into working hours can make it earlier than the booking itself: then take the next day.
o_scheduled = pd.Series(o_registered + hours(age_h * 0.5))
o_planned = o_planned.where(o_planned >= o_scheduled, o_planned + pd.Timedelta(days=1))
o_evaluator = evaluator_for(o_region)
open_ = pd.DataFrame({
    "order_id": [f"O{200000 + n + i}" for i in range(m)],
    "vehicle_id": [f"V{100000 + n + i}" for i in range(m)],
    "region": o_region,
    "make": rng.choice(sorted(auctions["make"].unique()), m),
    "status": np.where(is_scheduled, "scheduled", "registered"),
    "registered_at": o_registered.round("min"),
    "scheduled_at": o_scheduled.where(is_scheduled).dt.round("min"),
    "planned_inspection_at": pd.Series(o_planned).where(is_scheduled).dt.round("min"),
    "evaluator_id": pd.Series(o_evaluator).where(is_scheduled),
    "inspected_at": pd.NaT,
    "listed_at": pd.NaT,
    "inspection_minutes": pd.NA,
    "travel_minutes": pd.NA,
})

# 3) Phase 2 fields. A separate random generator keeps the orders above exactly as before.
rng2 = np.random.default_rng(11)
REWORK_REASONS = ["Photos incomplete", "Damage not documented", "Mileage implausible", "Equipment wrong"]
MAKES = sorted(auctions["make"].unique())

# Finished orders: intake was complete, report and QA data come from the auction listing.
done["age_years"] = auctions["age_years"]
done["mileage_km"] = auctions["mileage_km"].astype(float)
done["registration_doc"] = True
done["vin_decoded"] = True
done["dealer_photos"] = rng2.integers(4, 13, n)
done["visit_logged_at"] = (done["inspected_at"] - pd.to_timedelta(done["inspection_minutes"], unit="min")).dt.round("min")
done["dealer_cancelled"] = False
# Listings that went out with incomplete photos had too few photos in the report: QA let them through.
done["report_photos"] = np.where(auctions["photos_complete"], rng2.integers(30, 46, n), rng2.integers(14, 30, n))
done["vin_check_ok"] = rng2.random(n) > 0.02
rework_p = np.where(done["evaluator_id"] == "EV-DE-South-2", 0.28, 0.10)   # one evaluator needs more rework
rework = rng2.random(n) < rework_p
done["qa_first_pass"] = ~rework
done["rework_reason"] = pd.Series(rng2.choice(REWORK_REASONS, n, p=[.45, .3, .1, .15])).where(rework)

# Open orders: intake data from the dealer, sometimes incomplete; visit log for past appointments.
open_["age_years"] = rng2.integers(1, 12, m)
open_["mileage_km"] = (open_["age_years"] * rng2.normal(17000, 5000, m)).clip(3000).round(-2)
open_.loc[rng2.random(m) < 0.06, "mileage_km"] = np.nan
open_["registration_doc"] = rng2.random(m) > 0.08
open_["vin_decoded"] = rng2.random(m) > 0.08
open_["dealer_photos"] = np.where(rng2.random(m) < 0.10, rng2.integers(0, 4, m), rng2.integers(4, 13, m))
past = (open_["status"] == "scheduled") & (open_["planned_inspection_at"] < AS_OF)
roll = rng2.random(m)
visited = past & (roll < 0.45)       # evaluator was there, report not uploaded yet
open_["dealer_cancelled"] = past & (roll >= 0.45) & (roll < 0.65)
open_["visit_logged_at"] = (open_["planned_inspection_at"] + pd.Timedelta(minutes=5)).where(visited)
for col in ["report_photos", "vin_check_ok", "qa_first_pass", "rework_reason"]:
    open_[col] = pd.NA

# 4) Orders after the inspection that are not listed yet: waiting for QA, in rework, or ready.
k = 90
status = rng2.choice(["inspected", "rework", "ready"], k, p=[.4, .2, .4])
country = rng2.choice(["DE", "FR", "IT", "NL", "AT", "PL"], k, p=[.62, .1, .08, .08, .06, .06])
p_region = region_for(country)
since_insp_h = rng2.gamma(1.5, 14, k).clip(0.5, 120).round(1)
since_insp_h[status == "rework"] += 12                         # rework takes extra rounds
p_inspected = working_hours(AS_OF - hours(since_insp_h)).dt.round("min").to_numpy()
wait_h = rng2.gamma(2.0, 12, k)
p_registered = (p_inspected - hours(wait_h)).round("min")
p_age = rng2.integers(1, 12, k)
p_km = (p_age * rng2.normal(17000, 5000, k)).clip(3000).round(-2)
odd = rng2.random(k) < 0.06                                   # typos in the mileage, e.g. a missing digit
p_km[odd] = (p_km[odd] / 10).round(-2).clip(100)
p_eval = evaluator_for(p_region)
inspect_min = rng2.normal(50, 10, k).clip(25).round()
pipeline = pd.DataFrame({
    "order_id": [f"O{200000 + n + m + i}" for i in range(k)],
    "vehicle_id": [f"V{100000 + n + m + i}" for i in range(k)],
    "region": p_region,
    "make": rng2.choice(MAKES, k),
    "status": status,
    "registered_at": p_registered,
    "scheduled_at": (p_registered + hours(wait_h * rng2.uniform(0.1, 0.5, k))).round("min"),
    "planned_inspection_at": p_inspected,
    "evaluator_id": p_eval,
    "inspected_at": p_inspected,
    "listed_at": pd.NaT,
    "inspection_minutes": inspect_min.astype(int),
    "travel_minutes": np.array([rng2.gamma(4, TRAVEL[r] / 4) for r in p_region]).round().astype(int),
    "age_years": p_age,
    "mileage_km": p_km,
    "registration_doc": True,
    "vin_decoded": True,
    "dealer_photos": rng2.integers(4, 13, k),
    "visit_logged_at": (p_inspected - pd.to_timedelta(inspect_min, unit="min")).round("min"),
    "dealer_cancelled": False,
    "report_photos": np.where(rng2.random(k) < 0.2, rng2.integers(12, 30, k), rng2.integers(30, 46, k)),
    "vin_check_ok": rng2.random(k) > 0.04,
    "qa_first_pass": pd.Series(np.where(status == "rework", False, True)).where(status != "inspected"),
    "rework_reason": pd.Series(rng2.choice(REWORK_REASONS, k, p=[.45, .3, .1, .15])).where(status == "rework"),
})

orders = pd.concat([done, open_, pipeline], ignore_index=True)
orders.to_csv("data/inspection_orders.csv", index=False)
print(orders.shape, orders["status"].value_counts().to_dict())
