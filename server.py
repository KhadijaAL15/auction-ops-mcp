"""Auction Ops MCP server.

Lets an AI assistant (e.g. Claude Desktop) answer operational questions about
used-car remarketing, from the inventory process before the auction (inspection
orders, scheduling, evaluators, SLA) to the auction (KPIs, unsold vehicles,
likely reasons and next actions).

Data: data/inspection_orders.csv and data/auctions.csv (synthetic demo data,
see generate_inventory_data.py and generate_data.py).
Run:  uv run server.py   (or: python server.py)
"""
import tomllib
from pathlib import Path

import pandas as pd
from mcp.server.mcpserver import MCPServer

DATA_PATH = Path(__file__).parent / "data" / "auctions.csv"
CONFIG_PATH = Path(__file__).parent / "config.toml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Rule thresholds and remedy assumptions, kept in config.toml so they can be tuned without code changes."""
    with open(path, "rb") as f:
        return tomllib.load(f)


CONFIG = load_config()
RULES = CONFIG["rules"]
REMEDIES = CONFIG["remedies"]

mcp = MCPServer("auction-ops", instructions="Answers operational questions about used-car remarketing: the inventory process before the auction (inspection orders, scheduling, evaluators, SLA) and the auction itself (KPIs, unsold vehicles, likely reasons and next actions). Data is synthetic demo data.")


def load() -> pd.DataFrame:
    """Read the auction data fresh on every call, so updates show up immediately."""
    return pd.read_csv(DATA_PATH)


def check_filters(df: pd.DataFrame, make: str | None = None, country: str | None = None, fuel: str | None = None,
                  min_rounds: int | None = None, max_rounds: int | None = None) -> str | None:
    """Return a clear error message for impossible filters, or None if they are fine.

    Separates "this value does not exist" (likely a typo, so list the valid values) from
    "valid filters, but no vehicle matches" (a real empty result)."""
    if min_rounds is not None and max_rounds is not None and min_rounds > max_rounds:
        return f"min_rounds ({min_rounds}) is greater than max_rounds ({max_rounds})."
    for value, col, label in [(make, "make", "make"), (country, "seller_country", "country"), (fuel, "fuel", "fuel")]:
        if value and value.strip():
            known = sorted(df[col].unique())
            if value.strip().lower() not in {k.lower() for k in known}:
                return f"Unknown {label} '{value}'. Known values: {', '.join(known)}."
    return None


def filter_df(df: pd.DataFrame, make: str | None = None, country: str | None = None, fuel: str | None = None,
              min_rounds: int | None = None, max_rounds: int | None = None) -> pd.DataFrame:
    """Shared filters. min_rounds / max_rounds are inclusive ("more than 3 rounds" = min_rounds=4).
    Text filters ignore case and surrounding spaces."""
    make, country, fuel = (v.strip() if v else None for v in (make, country, fuel))
    if min_rounds is not None:
        df = df[df["auction_rounds"] >= min_rounds]
    if max_rounds is not None:
        df = df[df["auction_rounds"] <= max_rounds]
    if make:
        df = df[df["make"].str.lower() == make.lower()]
    if country:
        df = df[df["seller_country"].str.upper() == country.upper()]
    if fuel:
        df = df[df["fuel"].str.lower() == fuel.lower()]
    return df


def classify(row: pd.Series, rules: dict = RULES) -> str:
    """Rule-based reason why a vehicle did not sell. Rules decide; the AI explains.
    Thresholds come from config.toml [rules]."""
    ratio = row["highest_bid_eur"] / row["reserve_price_eur"]
    if not row["photos_complete"]:
        return "Incomplete listing"
    if ratio >= rules["reserve_close_ratio"]:
        return "Reserve slightly too high"
    if row["condition_grade"] >= rules["weak_condition_grade"]:
        return "Weak condition report"
    return "Low demand / pricing gap"


_close_pct = round((1 - RULES["reserve_close_ratio"]) * 100)
ACTIONS = {
    "Incomplete listing": "Complete photos and data before the next auction round.",
    "Reserve slightly too high": f"Bid is within {_close_pct}% of the reserve: propose a counter-offer or a small reserve adjustment to the seller.",
    "Weak condition report": "Check whether a small repair pays off, or target buyers who specialise in damaged vehicles.",
    "Low demand / pricing gap": "Review the reserve against recent transaction prices for this model; consider a different auction format or market.",
}


def with_inspection(df: pd.DataFrame) -> pd.DataFrame:
    """Add who inspected each auctioned vehicle, and in which region, from the inspection orders."""
    return df.merge(load_orders()[["vehicle_id", "evaluator_id", "region"]], on="vehicle_id", how="left")


def check_auction_extras(df: pd.DataFrame, evaluator_id: str | None, condition_grade: int | None) -> str | None:
    if condition_grade is not None and condition_grade not in set(df["condition_grade"]):
        return f"condition_grade must be one of {sorted(int(g) for g in df['condition_grade'].unique())} (1 = very good, 5 = poor)."
    if evaluator_id and evaluator_id.strip():
        known = sorted(df["evaluator_id"].dropna().unique())
        if evaluator_id.strip().lower() not in {k.lower() for k in known}:
            return f"Unknown evaluator '{evaluator_id}'. Known values: {', '.join(known)}."
    return None


def auction_kpis(d: pd.DataFrame) -> dict:
    return {
        "vehicles": int(len(d)),
        "sold": int(d["sold"].sum()),
        "unsold": int((~d["sold"]).sum()),
        "sales_rate": round(float(d["sold"].mean()), 3),
        "avg_bid_to_reserve": round(float((d["highest_bid_eur"] / d["reserve_price_eur"]).mean()), 3),
        "avg_auction_rounds": round(float(d["auction_rounds"].mean()), 2),
        "avg_days_in_inventory": round(float(d["days_in_inventory"].mean()), 1),
        "median_inspection_hours": round(float(d["inspection_hours"].median()), 1),
    }


@mcp.tool()
def get_auction_kpis(make: str | None = None, country: str | None = None,
                     fuel: str | None = None, min_rounds: int | None = None,
                     max_rounds: int | None = None, group_by: str | None = None,
                     evaluator_id: str | None = None, condition_grade: int | None = None) -> dict:
    """Core auction KPIs for ALL vehicles (sold and unsold), optionally filtered by make,
    seller country, fuel, number of auction rounds, the evaluator who inspected the vehicle and
    condition grade (1 = very good ... 5 = poor), and optionally broken down by one column
    (make, seller_country, fuel, condition_grade, auction_rounds, or evaluator_id / region of the
    inspection, taken from the inspection orders).

    Combine a filter with group_by for two dimensions, e.g. evaluator_id="EV-DE-South-2" with
    group_by="condition_grade". To compare evaluators fairly across different car mixes, use
    compare_evaluator_sales (grade-adjusted).

    Rounds filters are inclusive: "more than 3 rounds" = min_rounds=4, "at most 2" = max_rounds=2.
    Use this for "how many vehicles ..." questions: it returns exact counts (vehicles, sold,
    unsold) plus sales rate, average bid-to-reserve ratio, average auction rounds and
    average days in inventory.
    """
    allowed = {"make", "seller_country", "fuel", "condition_grade", "auction_rounds", "evaluator_id", "region"}
    if group_by and group_by not in allowed:
        return {"error": f"group_by must be one of {sorted(allowed)}"}
    df = load()
    if err := check_filters(df, make, country, fuel, min_rounds, max_rounds):
        return {"error": err}
    if evaluator_id or group_by in ("evaluator_id", "region"):
        df = with_inspection(df)
    if err := check_auction_extras(df, evaluator_id, condition_grade):
        return {"error": err}
    df = filter_df(df, make, country, fuel, min_rounds, max_rounds)
    if evaluator_id and evaluator_id.strip():
        df = df[df["evaluator_id"].str.lower() == evaluator_id.strip().lower()]
    if condition_grade is not None:
        df = df[df["condition_grade"] == condition_grade]
    if df.empty:
        return {"message": "No vehicles match these filters."}
    if group_by:
        result = {str(k): auction_kpis(g) for k, g in df.groupby(group_by)}
        return dict(sorted(result.items(), key=lambda kv: kv[1]["sales_rate"]))
    return auction_kpis(df)


def grade_adjusted(df: pd.DataFrame) -> dict:
    """Sales rate per evaluator against what their car mix would predict.

    expected = sum over grades of (their vehicles in grade g x everyone's sales rate in grade g) / their vehicles.
    difference = actual - expected, in percentage points. margin = 1.96 x standard error of the
    actual rate given the grade rates: a difference smaller than the margin may be chance."""
    grade_rate = df.groupby("condition_grade")["sold"].mean()
    out = {}
    for eid, g in df.groupby("evaluator_id"):
        p = g["condition_grade"].map(grade_rate)
        n = len(g)
        actual, expected = float(g["sold"].mean()), float(p.mean())
        margin = 1.96 * float((p * (1 - p)).sum()) ** 0.5 / n
        diff = actual - expected
        out[eid] = {
            "vehicles": int(n),
            "sales_rate": round(actual, 3),
            "expected_from_grade_mix": round(expected, 3),
            "grade_adjusted_difference_pts": round(diff * 100, 1),
            "margin_pts": round(margin * 100, 1),
            "verdict": ("better than expected" if diff > margin else
                        "worse than expected" if diff < -margin else "within normal variation"),
            "share_grade_4_or_5": round(float((g["condition_grade"] >= 4).mean()), 3),
            "by_grade": {int(k): {"vehicles": int(len(x)), "sales_rate": round(float(x["sold"].mean()), 3),
                                  "all_evaluators": round(float(grade_rate[k]), 3)}
                         for k, x in g.groupby("condition_grade")},
        }
    return dict(sorted(out.items(), key=lambda kv: kv[1]["grade_adjusted_difference_pts"]))


@mcp.tool()
def compare_evaluator_sales(make: str | None = None, country: str | None = None,
                            fuel: str | None = None) -> dict:
    """Fair comparison of auction results by evaluator, with the car mix taken out.

    Condition grade drives sales much more than anything else, so an evaluator who inspects
    more grade 4-5 cars sells less for that reason alone. For each evaluator this returns the
    actual sales rate, the rate expected from their grade mix (everyone's sales rate per grade,
    weighted by their cars), the grade-adjusted difference in percentage points, a margin
    (differences inside it may be chance) and a verdict, plus the per-grade breakdown.
    Sorted from most below expected to most above. Optional filters: make, country, fuel.
    """
    df = load()
    if err := check_filters(df, make, country, fuel):
        return {"error": err}
    df = with_inspection(filter_df(df, make, country, fuel))
    if df.empty:
        return {"message": "No vehicles match these filters."}
    rates = df.groupby("condition_grade")["sold"].mean()
    return {
        "vehicles": int(len(df)),
        "sales_rate_by_grade": {int(k): round(float(v), 3) for k, v in rates.items()},
        "by_evaluator": grade_adjusted(df),
        "note": "difference = actual - expected sales rate in percentage points; margin is about a 95 % range. Demo data.",
    }


def guarantee_kpis(g: pd.DataFrame) -> dict:
    ratio = g["highest_bid_eur"] / g["guarantee_price_eur"]
    short = (g["guarantee_price_eur"] - g["highest_bid_eur"]).clip(lower=0)
    return {
        "vehicles_with_guarantee": int(len(g)),
        "avg_bid_to_guarantee": round(float(ratio.mean()), 3),
        "share_bid_reached_guarantee": round(float((ratio >= 1).mean()), 3),
        "total_shortfall_eur": int(short.sum()),
        "avg_shortfall_when_short_eur": int(round(float(short[short > 0].mean()))) if (short > 0).any() else 0,
    }


@mcp.tool()
def get_guarantee_performance(make: str | None = None, country: str | None = None, fuel: str | None = None,
                              group_by: str | None = None, limit: int = 5) -> dict:
    """Guarantee price vs. highest bid (pricing and release step, before the auction).

    For some vehicles the pricing model promises the seller a guarantee price before the auction;
    if the highest bid stays below it, the platform covers the difference (shortfall). Returns,
    for vehicles with a guarantee: count and share of all vehicles, average bid-to-guarantee ratio,
    share where the bid reached the guarantee, total shortfall in EUR and average shortfall when
    short, plus the `limit` vehicles with the largest shortfall. Optionally broken down by one column
    (make, seller_country, fuel, condition_grade, evaluator_id, region), sorted by total shortfall,
    largest first: shows where the pricing model is too optimistic. Demo data; the guarantee rule is
    an assumption.
    """
    allowed = {"make", "seller_country", "fuel", "condition_grade", "evaluator_id", "region"}
    if group_by and group_by not in allowed:
        return {"error": f"group_by must be one of {sorted(allowed)}"}
    if limit < 1:
        return {"error": "limit must be at least 1."}
    df = load()
    if err := check_filters(df, make, country, fuel):
        return {"error": err}
    df = filter_df(df, make, country, fuel)
    if group_by in ("evaluator_id", "region"):
        df = with_inspection(df)
    g = df.dropna(subset=["guarantee_price_eur"]).copy()
    if g.empty:
        return {"message": "No vehicles with a guarantee price match these filters."}
    g["guarantee_price_eur"] = g["guarantee_price_eur"].astype(int)
    out = {"vehicles": int(len(df)), "share_with_guarantee": round(len(g) / len(df), 3), **guarantee_kpis(g)}
    if group_by:
        groups = {str(k): guarantee_kpis(x) for k, x in g.groupby(group_by)}
        out["by_" + group_by] = dict(sorted(groups.items(), key=lambda kv: kv[1]["total_shortfall_eur"], reverse=True))
    g["shortfall_eur"] = (g["guarantee_price_eur"] - g["highest_bid_eur"]).clip(lower=0)
    top = g[g["shortfall_eur"] > 0].sort_values("shortfall_eur", ascending=False).head(limit)
    cols = ["vehicle_id", "make", "condition_grade", "guarantee_price_eur", "highest_bid_eur", "shortfall_eur", "sold"]
    out["largest_shortfalls"] = [{c: fmt(r[c]) for c in cols} for _, r in top.iterrows()]
    out["note"] = "shortfall = guarantee price - highest bid, when the bid is lower. Demo data; guarantee rule is an assumption."
    return out


@mcp.tool()
def find_unsold_vehicles(min_rounds: int = 2, max_rounds: int | None = None, make: str | None = None,
                         country: str | None = None, fuel: str | None = None,
                         include_sold: bool = False, limit: int = 15,
                         evaluator_id: str | None = None, condition_grade: int | None = None) -> dict:
    """Vehicles that went through at least `min_rounds` (and at most `max_rounds`) auction
    rounds, sorted by days in inventory (longest first). Rounds filters are inclusive:
    "more than 3 rounds" = min_rounds=4.

    Each vehicle shows the evaluator who inspected it (evaluator_id, from the inspection
    orders). Filter by evaluator_id and/or condition_grade (1 = very good ... 5 = poor), e.g.
    "unsold grade-4 cars inspected by EV-DE-South-2" = evaluator_id="EV-DE-South-2",
    condition_grade=4, min_rounds=1.

    By default only unsold vehicles; set include_sold=True to list sold ones too.
    Each unsold vehicle comes with the gap between highest bid and reserve, a likely
    reason and a suggested next action.

    Returns `total_matching` (the exact number of matching vehicles, even when the list is
    cut off), `shown` and `vehicles` (at most `limit`). Use total_matching for counts;
    never add up several calls by country or make.
    """
    if limit < 1:
        return {"error": "limit must be at least 1."}
    df = load()
    if err := check_filters(df, make, country, fuel, min_rounds, max_rounds):
        return {"error": err}
    df = with_inspection(df)
    if err := check_auction_extras(df, evaluator_id, condition_grade):
        return {"error": err}
    df = filter_df(df, make, country, fuel, min_rounds, max_rounds)
    if evaluator_id and evaluator_id.strip():
        df = df[df["evaluator_id"].str.lower() == evaluator_id.strip().lower()]
    if condition_grade is not None:
        df = df[df["condition_grade"] == condition_grade]
    if not include_sold:
        df = df[~df["sold"]]
    df = df.copy()
    total = int(len(df))
    df["status"] = df["sold"].map({True: "sold", False: "unsold"})
    df["gap_eur"] = df["reserve_price_eur"] - df["highest_bid_eur"]
    df["reason"] = None
    df["next_action"] = None
    unsold = ~df["sold"]
    if unsold.any():
        df.loc[unsold, "reason"] = df[unsold].apply(classify, axis=1)
        df.loc[unsold, "next_action"] = df.loc[unsold, "reason"].map(ACTIONS)
    df = df.sort_values("days_in_inventory", ascending=False).head(limit)
    cols = ["vehicle_id", "make", "seller_country", "status", "evaluator_id", "condition_grade",
            "auction_rounds", "days_in_inventory", "reserve_price_eur", "highest_bid_eur", "gap_eur", "reason", "next_action"]
    if not include_sold:
        cols.remove("status")
    out = {
        "total_matching": total,
        "shown": int(len(df)),
        "vehicles": df[cols].astype(object).where(df[cols].notna(), None).to_dict(orient="records"),
    }
    if total == 0:
        out["message"] = "No vehicles match these filters."
    elif total > len(df):
        out["note"] = f"List cut off at {len(df)} of {total} vehicles. total_matching is the exact count."
    return out


@mcp.tool()
def analyze_unsold_reasons(make: str | None = None, country: str | None = None) -> dict:
    """Groups all unsold vehicles by likely reason, with count, share, total price gap
    in EUR and a suggested action per reason. Use this to find the biggest lever."""
    df = load()
    if err := check_filters(df, make, country):
        return {"error": err}
    df = filter_df(df, make, country)
    unsold = df[~df["sold"]].copy()
    if unsold.empty:
        return {"message": "No unsold vehicles for these filters."}
    unsold["reason"] = unsold.apply(classify, axis=1)
    unsold["gap_eur"] = unsold["reserve_price_eur"] - unsold["highest_bid_eur"]
    out = {}
    for reason, g in unsold.groupby("reason"):
        out[reason] = {
            "vehicles": int(len(g)),
            "share_of_unsold": round(len(g) / len(unsold), 3),
            "total_gap_eur": int(g["gap_eur"].sum()),
            "avg_days_in_inventory": round(float(g["days_in_inventory"].mean()), 1),
            "suggested_action": ACTIONS[reason],
        }
    return dict(sorted(out.items(), key=lambda kv: kv[1]["vehicles"], reverse=True))


def remedy_potential(unsold: pd.DataFrame, rules: dict = RULES, remedies: dict = REMEDIES) -> dict:
    """Estimated euro potential per remedy for a set of unsold vehicles.

    Per reason: expected extra sales = vehicles x success_rate, sales value unlocked =
    sum of current highest bids x success_rate, remedy cost = vehicles x cost per vehicle,
    net potential = sales value unlocked - remedy cost. Assumptions come from config.toml.
    """
    unsold = unsold.copy()
    unsold["reason"] = unsold.apply(classify, axis=1, rules=rules)
    out = {}
    for reason, g in unsold.groupby("reason"):
        a = remedies[reason]
        value = float(g["highest_bid_eur"].sum()) * a["success_rate"]
        cost = len(g) * a["cost_per_vehicle_eur"]
        out[reason] = {
            "vehicles": int(len(g)),
            "expected_extra_sales": round(len(g) * a["success_rate"], 1),
            "sales_value_unlocked_eur": int(round(value)),
            "remedy_cost_eur": int(round(cost)),
            "net_potential_eur": int(round(value - cost)),
            "assumptions": {"success_rate": a["success_rate"], "cost_per_vehicle_eur": a["cost_per_vehicle_eur"]},
            "suggested_action": ACTIONS[reason],
        }
    return dict(sorted(out.items(), key=lambda kv: kv[1]["net_potential_eur"], reverse=True))


@mcp.tool()
def estimate_remedy_potential(make: str | None = None, country: str | None = None) -> dict:
    """Estimated euro potential per remedy for unsold vehicles (missing photos, reserve too
    high, weak condition, low demand), sorted by net potential, largest first.

    For each reason: vehicles, expected extra sales, sales value unlocked (current highest
    bid x success rate), remedy cost and net potential in EUR. These are estimates based on
    assumptions in config.toml, not forecasts; always state the assumptions when answering.
    """
    df = load()
    if err := check_filters(df, make, country):
        return {"error": err}
    df = filter_df(df, make, country)
    unsold = df[~df["sold"]]
    if unsold.empty:
        return {"message": "No unsold vehicles for these filters."}
    by_reason = remedy_potential(unsold)
    return {
        "by_reason": by_reason,
        "total_net_potential_eur": sum(v["net_potential_eur"] for v in by_reason.values()),
        "note": "Estimates based on illustrative assumptions in config.toml (success rate and cost per remedy). Expected sale price = current highest bid.",
    }


@mcp.tool()
def get_vehicle(vehicle_id: str) -> dict:
    """All data for one vehicle, plus reason and next action if it is unsold."""
    vehicle_id = vehicle_id.strip().upper()  # " v100007" finds V100007
    df = load()
    row = df[df["vehicle_id"] == vehicle_id]
    if row.empty:
        return {"error": f"Vehicle {vehicle_id} not found."}
    rec = row.iloc[0]
    out = {k: (None if pd.isna(v) else v.item() if hasattr(v, "item") else v) for k, v in rec.items()}
    if out.get("guarantee_price_eur") is not None:
        out["guarantee_price_eur"] = int(out["guarantee_price_eur"])
        out["guarantee_shortfall_eur"] = max(out["guarantee_price_eur"] - int(rec["highest_bid_eur"]), 0)
    if not rec["sold"]:
        reason = classify(rec)
        out["reason"] = reason
        out["next_action"] = ACTIONS[reason]
    return out


# ---------------------------------------------------------------------------
# Inventory: the process before the auction (registration -> scheduling ->
# inspection -> listing). Data: data/inspection_orders.csv, see generate_inventory_data.py.
# ---------------------------------------------------------------------------

ORDERS_PATH = Path(__file__).parent / "data" / "inspection_orders.csv"
INV = CONFIG["inventory"]
AS_OF = pd.Timestamp(INV["as_of"])
TIME_COLS = ["registered_at", "scheduled_at", "planned_inspection_at", "visit_logged_at", "inspected_at", "listed_at"]
Q = CONFIG["quality"]
PIPELINE_STATUSES = ("inspected", "rework", "ready")
OPEN_STATUSES = ("registered", "scheduled")

DELAY_ACTIONS = {
    "Not scheduled yet": "Assign an evaluator and book an appointment today (see suggest_evaluator).",
    "Visit logged, report missing": "The evaluator was on site but the report is not uploaded: ask them to finish it. No rebooking needed.",
    "Dealer cancelled": "The dealer cancelled the appointment: rebook with the dealer, first free slot.",
    "No visit logged": "Appointment passed with no visit and no cancellation (possible no-show): call evaluator and dealer, then rebook or reassign.",
    "Appointment after SLA": "The booked appointment is later than the SLA allows: move it up or reassign to an evaluator with capacity.",
    "Waiting for appointment": "Appointment is within the SLA but the order is already old: confirm the appointment with the dealer.",
}


def load_orders() -> pd.DataFrame:
    """Read the inspection orders fresh on every call."""
    df = pd.read_csv(ORDERS_PATH, parse_dates=TIME_COLS)
    for col in ("vin_check_ok", "qa_first_pass"):
        if col in df:
            df[col] = df[col].map({True: True, False: False, "True": True, "False": False}).astype("boolean")
    return df


def hours_between(start: pd.Series, end) -> pd.Series:
    return (end - start).dt.total_seconds() / 3600


def check_region(df: pd.DataFrame, region: str | None) -> str | None:
    if region and region.strip():
        known = sorted(df["region"].unique())
        if region.strip().lower() not in {k.lower() for k in known}:
            return f"Unknown region '{region}'. Known values: {', '.join(known)}."
    return None


def filter_region(df: pd.DataFrame, region: str | None) -> pd.DataFrame:
    if region and region.strip():
        df = df[df["region"].str.lower() == region.strip().lower()]
    return df


def weekend_hours(start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Hours between start and end that fall on a Saturday or Sunday."""
    if pd.isna(start) or pd.isna(end) or end <= start:
        return 0.0
    total, day = 0.0, start.normalize()
    while day < end:
        if day.weekday() >= 5:
            total += (min(end, day + pd.Timedelta(days=1)) - max(start, day)).total_seconds() / 3600
        day += pd.Timedelta(days=1)
    return total


def sla_hours(start: pd.Timestamp, end: pd.Timestamp, inv: dict = INV) -> float:
    """Hours on the SLA clock: calendar hours, minus weekends if sla_count_weekends is false."""
    h = (end - start).total_seconds() / 3600
    if not inv.get("sla_count_weekends", True):
        h -= weekend_hours(start, end)
    return h


def sla_deadline(start: pd.Timestamp, inv: dict = INV) -> pd.Timestamp:
    """When the SLA runs out for an order registered at start."""
    left, t = float(inv["sla_hours_to_inspection"]), start
    if inv.get("sla_count_weekends", True):
        return start + pd.Timedelta(hours=left)
    while True:  # walk forward day by day, skipping weekend hours
        day_end = t.normalize() + pd.Timedelta(days=1)
        if t.weekday() >= 5:
            t = day_end
            continue
        step = (day_end - t).total_seconds() / 3600
        if step >= left:
            return t + pd.Timedelta(hours=left)
        left -= step
        t = day_end


def delay_status(row: pd.Series, inv: dict = INV, as_of: pd.Timestamp = AS_OF) -> tuple[str, str | None]:
    """SLA risk of an open order, and the rule-based reason if it is late or at risk.

    Risk: "breached" when older than the SLA, "at risk" when older than at_risk_hours, when the
    booked appointment lies after the SLA deadline, or when the appointment passed more than
    appointment_grace_hours ago without an inspection; otherwise "ok". Thresholds from config.toml,
    and the SLA clock skips weekends if sla_count_weekends is false."""
    age = sla_hours(row["registered_at"], as_of, inv)
    deadline = sla_deadline(row["registered_at"], inv)
    planned = row["planned_inspection_at"]
    scheduled = row["status"] == "scheduled" and pd.notna(planned)
    late_plan = scheduled and planned > deadline
    passed = scheduled and planned < as_of
    overdue = passed and (as_of - planned) > pd.Timedelta(hours=inv.get("appointment_grace_hours", 0))
    if age > inv["sla_hours_to_inspection"]:
        risk = "breached"
    elif age >= inv["at_risk_hours"] or late_plan or overdue:
        risk = "at risk"
    else:
        return "ok", None
    if row["status"] == "registered":
        reason = "Not scheduled yet"
    elif passed:
        # The visit log and cancellations tell a finished-but-not-uploaded inspection from a no-show.
        if pd.notna(row.get("visit_logged_at")):
            reason = "Visit logged, report missing"
        elif bool(row.get("dealer_cancelled", False)):
            reason = "Dealer cancelled"
        else:
            reason = "No visit logged"
    elif late_plan:
        reason = "Appointment after SLA"
    else:
        reason = "Waiting for appointment"
    return risk, reason


def open_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Open orders with age, hours left until the SLA deadline, risk, reason and next action."""
    o = df[df["status"].isin(OPEN_STATUSES)].copy()
    o["age_hours"] = hours_between(o["registered_at"], AS_OF).round(1)
    sla_clock = o["registered_at"].map(lambda t: sla_hours(t, AS_OF))
    o["hours_left_to_sla"] = (INV["sla_hours_to_inspection"] - sla_clock).round(1)
    if o.empty:
        o["risk"] = o["reason"] = o["next_action"] = None
        return o
    status = o.apply(delay_status, axis=1)
    o["risk"] = [r for r, _ in status]
    o["reason"] = [why for _, why in status]
    o["next_action"] = o["reason"].map(DELAY_ACTIONS)
    return o


def fmt(v):
    """JSON-friendly values: timestamps as 'YYYY-MM-DD HH:MM', missing as None."""
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d %H:%M")
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    return v.item() if hasattr(v, "item") else v


def records(df: pd.DataFrame, cols: list[str]) -> list[dict]:
    return [{c: fmt(r[c]) for c in cols} for _, r in df.iterrows()]


def cost_per_inspection(done: pd.DataFrame, rate: float = INV["evaluator_cost_per_hour_eur"]) -> float:
    """Average evaluator cost of one inspection: (inspection + one-way travel minutes) / 60 x hourly rate."""
    return round(float(((done["inspection_minutes"] + done["travel_minutes"]) / 60 * rate).mean()), 2)


def registrations_per_day(d: pd.DataFrame, as_of: pd.Timestamp = AS_OF) -> float:
    """Orders registered per calendar day, from the first registration day up to and including "today"."""
    days = (as_of.normalize() - d["registered_at"].min().normalize()).days + 1
    return round(len(d) / max(days, 1), 1)


def process_kpis(d: pd.DataFrame) -> dict:
    """Process KPIs for a set of orders: volume, open backlog, time to inspection, SLA compliance."""
    done = d[d["inspected_at"].notna()]
    tti = hours_between(done["registered_at"], done["inspected_at"])
    sla_clock = pd.Series([sla_hours(a, b) for a, b in zip(done["registered_at"], done["inspected_at"])], dtype=float)
    ttl = hours_between(done["registered_at"], done["listed_at"]).dropna()
    o = open_orders(d)
    out = {
        "orders": int(len(d)),
        "registrations_per_day": registrations_per_day(d),
        "inspected": int(len(done)),
        "open_not_scheduled": int((d["status"] == "registered").sum()),
        "open_scheduled": int((d["status"] == "scheduled").sum()),
        "open_at_risk": int((o["risk"] == "at risk").sum()),
        "open_sla_breached": int((o["risk"] == "breached").sum()),
    }
    qa = d["qa_first_pass"].dropna() if "qa_first_pass" in d else pd.Series(dtype=bool)
    out.update({
        "in_qa": int((d["status"] == "inspected").sum()),
        "in_rework": int((d["status"] == "rework").sum()),
        "ready_to_list": int((d["status"] == "ready").sum()),
        "listed": int((d["status"] == "listed").sum()),
    })
    if len(qa):
        out["first_pass_quality"] = round(float(qa.astype(bool).mean()), 3)
        out["rework_rate"] = round(1 - out["first_pass_quality"], 3)
    if len(done):
        out.update({
            "median_hours_to_inspection": round(float(tti.median()), 1),
            "p90_hours_to_inspection": round(float(tti.quantile(0.9)), 1),
            "sla_compliance": round(float((sla_clock <= INV["sla_hours_to_inspection"]).mean()), 3),
            "median_hours_to_listing": round(float(ttl.median()), 1) if len(ttl) else None,
            "cost_per_inspection_eur": cost_per_inspection(done),
        })
    return out


@mcp.tool()
def get_inventory_kpis(region: str | None = None, group_by: str | None = None) -> dict:
    """Process KPIs for the inventory process BEFORE the auction (registration -> scheduling ->
    inspection -> listing), optionally for one region and broken down by region, evaluator_id or make.

    Returns orders, registrations per day, inspected, open orders (not scheduled / scheduled), open orders at risk and
    past the SLA, orders after the inspection (in QA, in rework, ready to list, listed), first pass
    quality and rework rate, median and P90 hours from registration to inspection, SLA compliance
    (share of inspections done within the SLA hours), median hours to listing and average evaluator
    cost per inspection in EUR. The SLA, the demo date ("today") and the evaluator hourly cost come from
    config.toml and are assumptions; state them when answering.
    """
    allowed = {"region", "evaluator_id", "make"}
    if group_by and group_by not in allowed:
        return {"error": f"group_by must be one of {sorted(allowed)}"}
    df = load_orders()
    if err := check_region(df, region):
        return {"error": err}
    df = filter_region(df, region)
    meta = {"as_of": fmt(AS_OF), "sla_hours_to_inspection": INV["sla_hours_to_inspection"],
            "sla_counts_weekends": INV.get("sla_count_weekends", True),
            "evaluator_cost_per_hour_eur": INV["evaluator_cost_per_hour_eur"]}
    if group_by:
        groups = {str(k): process_kpis(g) for k, g in df.groupby(group_by)}
        key = lambda kv: kv[1].get("sla_compliance", 1.0)
        return {**meta, "by_" + group_by: dict(sorted(groups.items(), key=key))}
    return {**meta, **process_kpis(df)}


@mcp.tool()
def get_backlog(region: str | None = None, risk: str | None = None, status: str | None = None,
                limit: int = 15) -> dict:
    """Open inspection orders (not yet inspected), oldest first, each with age in hours, hours
    left until the SLA deadline, risk (ok / at risk / breached), a rule-based reason and a next action.

    Filter by region, risk and status ("registered" = no appointment yet, "scheduled" = appointment
    booked). Returns `total_matching` (exact count), `by_risk` counts, and at most `limit` orders.
    Use total_matching for counts.
    """
    if limit < 1:
        return {"error": "limit must be at least 1."}
    if risk and risk.strip().lower() not in {"ok", "at risk", "breached"}:
        return {"error": "risk must be one of: ok, at risk, breached."}
    if status and status.strip().lower() not in OPEN_STATUSES:
        return {"error": f"status must be one of: {', '.join(OPEN_STATUSES)}."}
    df = load_orders()
    if err := check_region(df, region):
        return {"error": err}
    o = open_orders(filter_region(df, region))
    if status:
        o = o[o["status"] == status.strip().lower()]
    by_risk = {k: int(v) for k, v in o["risk"].value_counts().items()}
    if risk:
        o = o[o["risk"] == risk.strip().lower()]
    total = int(len(o))
    o = o.sort_values("age_hours", ascending=False).head(limit)
    cols = ["order_id", "vehicle_id", "region", "status", "registered_at", "evaluator_id",
            "planned_inspection_at", "age_hours", "hours_left_to_sla", "risk", "reason", "next_action"]
    out = {"as_of": fmt(AS_OF), "total_matching": total, "by_risk": by_risk, "shown": int(len(o)),
           "orders": records(o, cols)}
    if total == 0:
        out["message"] = "No open orders match these filters."
    elif total > len(o):
        out["note"] = f"List cut off at {len(o)} of {total} orders. total_matching is the exact count."
    return out


@mcp.tool()
def find_sla_breaches(region: str | None = None) -> dict:
    """Early warning: open orders that are past the SLA or at risk, grouped by rule-based reason
    and by region, with the open workload per evaluator in each region. Use this to see where
    the scheduling bottleneck is and what to do first.
    """
    df = load_orders()
    if err := check_region(df, region):
        return {"error": err}
    df = filter_region(df, region)
    o = open_orders(df)
    late = o[o["risk"] != "ok"]
    if late.empty:
        return {"as_of": fmt(AS_OF), "message": "No open orders are at risk or past the SLA."}
    by_reason = {}
    for reason, g in late.groupby("reason"):
        by_reason[reason] = {
            "orders": int(len(g)),
            "breached": int((g["risk"] == "breached").sum()),
            "at_risk": int((g["risk"] == "at risk").sum()),
            "oldest_age_hours": float(g["age_hours"].max()),
            "suggested_action": DELAY_ACTIONS[reason],
        }
    evaluators = df.dropna(subset=["evaluator_id"]).groupby("region")["evaluator_id"].nunique()
    by_region = {}
    for reg, g in o.groupby("region"):
        n_late = int((g["risk"] != "ok").sum())
        by_region[reg] = {
            "open_orders": int(len(g)),
            "at_risk_or_breached": n_late,
            "breached": int((g["risk"] == "breached").sum()),
            "evaluators": int(evaluators.get(reg, 0)),
            "open_orders_per_evaluator": round(len(g) / max(int(evaluators.get(reg, 0)), 1), 1),
        }
    return {
        "as_of": fmt(AS_OF),
        "sla_hours_to_inspection": INV["sla_hours_to_inspection"],
        "sla_counts_weekends": INV.get("sla_count_weekends", True),
        "at_risk_hours": INV["at_risk_hours"],
        "appointment_grace_hours": INV.get("appointment_grace_hours", 0),
        "total_at_risk_or_breached": int(len(late)),
        "by_reason": dict(sorted(by_reason.items(), key=lambda kv: kv[1]["orders"], reverse=True)),
        "by_region": dict(sorted(by_region.items(), key=lambda kv: kv[1]["at_risk_or_breached"], reverse=True)),
    }


def evaluator_kpis(df: pd.DataFrame, workday_hours: float = INV["workday_hours"]) -> pd.DataFrame:
    """Per evaluator: inspections, active days, inspections per day, travel share, utilization, open orders.

    Utilization = (inspection + travel minutes) / (active days x workday hours). Travel share =
    travel minutes / (inspection + travel minutes). Travel counts one way per visit."""
    done = df[df["inspected_at"].notna()].copy()
    done["day"] = done["inspected_at"].dt.date
    g = done.groupby("evaluator_id")
    k = pd.DataFrame({
        "region": g["region"].first(),
        "inspections": g.size(),
        "active_days": g["day"].nunique(),
        "avg_inspection_minutes": g["inspection_minutes"].mean().round(1),
        "avg_travel_minutes": g["travel_minutes"].mean().round(1),
    })
    work = g["inspection_minutes"].sum() + g["travel_minutes"].sum()
    k["inspections_per_active_day"] = (k["inspections"] / k["active_days"]).round(2)
    k["travel_time_share"] = (g["travel_minutes"].sum() / work).round(3)
    k["utilization"] = (work / (k["active_days"] * workday_hours * 60)).round(3)
    k["cost_per_inspection_eur"] = (work / k["inspections"] / 60 * INV["evaluator_cost_per_hour_eur"]).round(2)
    open_ = df[df["status"] == "scheduled"].groupby("evaluator_id").size()
    k["open_scheduled_orders"] = open_.reindex(k.index).fillna(0).astype(int)
    return k


@mcp.tool()
def get_evaluator_kpis(region: str | None = None) -> dict:
    """Workload and productivity per evaluator (the people who inspect vehicles on site):
    inspections, active days, inspections per active day, average inspection and travel minutes,
    travel time share, utilization, cost per inspection in EUR (assumed hourly cost from config.toml)
    and open scheduled orders. Sorted by travel time share,
    highest first. Also returns open orders without an evaluator per region.
    """
    df = load_orders()
    if err := check_region(df, region):
        return {"error": err}
    df = filter_region(df, region)
    k = evaluator_kpis(df).sort_values("travel_time_share", ascending=False)
    unassigned = df[df["status"] == "registered"].groupby("region").size()
    return {
        "workday_hours": INV["workday_hours"],
        "evaluator_cost_per_hour_eur": INV["evaluator_cost_per_hour_eur"],
        "evaluators": {eid: {c: fmt(v) for c, v in row.items()} for eid, row in k.iterrows()},
        "open_orders_without_evaluator_by_region": {str(r): int(n) for r, n in unassigned.items()},
        "note": "Utilization = (inspection + one-way travel minutes) / (active days x workday hours). Cost per inspection = (inspection + one-way travel minutes) / 60 x assumed hourly cost. Demo volumes are scaled down.",
    }


@mcp.tool()
def suggest_evaluator(order_id: str) -> dict:
    """Suggest who should inspect an open order: evaluators of the same region ranked by fewest
    open scheduled orders, then by shortest average travel. A suggestion for the dispatcher,
    who decides and books the appointment; this tool changes nothing.
    """
    order_id = order_id.strip().upper()
    df = load_orders()
    row = df[df["order_id"] == order_id]
    if row.empty:
        return {"error": f"Order {order_id} not found."}
    rec = row.iloc[0]
    if rec["status"] not in OPEN_STATUSES:
        return {"error": f"Order {order_id} is already {rec['status']}; nothing to schedule."}
    k = evaluator_kpis(df)
    cands = k[k["region"] == rec["region"]].sort_values(["open_scheduled_orders", "avg_travel_minutes"])
    if cands.empty:
        return {"error": f"No evaluator works in region {rec['region']}. Consider a neighbouring region."}
    risk, reason = delay_status(open_orders(row).iloc[0])
    ranked = [{"evaluator_id": eid, "open_scheduled_orders": int(r["open_scheduled_orders"]),
               "avg_travel_minutes": float(r["avg_travel_minutes"]),
               "inspections_per_active_day": float(r["inspections_per_active_day"])}
              for eid, r in cands.iterrows()]
    return {
        "order_id": order_id,
        "region": rec["region"],
        "status": rec["status"],
        "currently_assigned": fmt(rec["evaluator_id"]),
        "risk": risk,
        "reason": reason,
        "suggested_evaluator": ranked[0]["evaluator_id"],
        "ranking": ranked,
        "note": "Suggestion only: a dispatcher confirms the appointment with the dealer.",
    }


# --- Phase 2: intake, quality after the inspection, listing readiness ---------------

INTAKE_ACTIONS = {
    "Registration document missing": "Ask the dealer to upload the registration document (Fahrzeugschein).",
    "VIN not decoded": "Check the VIN for typos and decode it again before the appointment.",
    "Too few dealer photos": "Ask the dealer for more photos so the evaluator can prepare.",
    "Mileage missing": "Ask the dealer for the current mileage.",
}

QUALITY_ACTIONS = {
    "Photos incomplete": "Evaluator adds the missing photos before listing.",
    "Mileage implausible": "Check the mileage against the odometer photo and correct it.",
    "VIN / mileage check failed": "Compare VIN and mileage with the diagnosis read-out; correct or escalate.",
}


def intake_gaps(row: pd.Series, q: dict = Q) -> list[str]:
    """What is missing from the dealer's registration (rules, thresholds from config.toml [quality])."""
    gaps = []
    if not bool(row["registration_doc"]):
        gaps.append("Registration document missing")
    if not bool(row["vin_decoded"]):
        gaps.append("VIN not decoded")
    if row["dealer_photos"] < q["min_dealer_photos"]:
        gaps.append("Too few dealer photos")
    if pd.isna(row["mileage_km"]):
        gaps.append("Mileage missing")
    return gaps


def quality_issues(row: pd.Series, q: dict = Q) -> list[str]:
    """Rule-based problems in a finished condition report (thresholds from config.toml [quality])."""
    issues = []
    if pd.notna(row["report_photos"]) and row["report_photos"] < q["min_report_photos"]:
        issues.append("Photos incomplete")
    if pd.notna(row["mileage_km"]) and row["age_years"] > 0:
        per_year = row["mileage_km"] / row["age_years"]
        if per_year > q["max_km_per_year"] or (row["age_years"] >= 2 and per_year < q["min_km_per_year"]):
            issues.append("Mileage implausible")
    if pd.notna(row["vin_check_ok"]) and not bool(row["vin_check_ok"]):
        issues.append("VIN / mileage check failed")
    return issues


@mcp.tool()
def check_intake(region: str | None = None, limit: int = 15) -> dict:
    """Data completeness at registration: open orders (not yet inspected) whose dealer data is
    incomplete (registration document, VIN decoding, dealer photos, mileage), oldest first, with
    what is missing and what to ask the dealer. Returns `data_completeness` (share of open orders
    with complete data), counts per missing item and `total_incomplete` (exact count).
    """
    if limit < 1:
        return {"error": "limit must be at least 1."}
    df = load_orders()
    if err := check_region(df, region):
        return {"error": err}
    o = open_orders(filter_region(df, region))
    if o.empty:
        return {"message": "No open orders for these filters."}
    o["missing"] = o.apply(intake_gaps, axis=1)
    bad = o[o["missing"].str.len() > 0].sort_values("age_hours", ascending=False)
    counts = bad["missing"].explode().value_counts()
    rows = [{"order_id": r["order_id"], "region": r["region"], "status": r["status"],
             "age_hours": float(r["age_hours"]), "planned_inspection_at": fmt(r["planned_inspection_at"]),
             "missing": r["missing"], "ask_dealer": [INTAKE_ACTIONS[g] for g in r["missing"]]}
            for _, r in bad.head(limit).iterrows()]
    return {
        "open_orders": int(len(o)),
        "total_incomplete": int(len(bad)),
        "data_completeness": round(1 - len(bad) / len(o), 3),
        "by_missing_item": {k: int(v) for k, v in counts.items()},
        "incomplete_with_appointment": int((bad["status"] == "scheduled").sum()),
        "orders": rows,
    }


@mcp.tool()
def find_quality_issues(region: str | None = None, evaluator_id: str | None = None) -> dict:
    """Quality of condition reports after the inspection. Returns first pass quality and rework
    rate (QA results), rework reasons, rework rate per evaluator (highest first), and rule-based
    report issues (too few photos, implausible mileage, failed VIN / mileage check), split into
    issues still fixable before listing and issues that slipped through to the auction, with the
    auction sales rate of listed vehicles with and without an issue.
    """
    df = load_orders()
    if err := check_region(df, region):
        return {"error": err}
    df = filter_region(df, region)
    if evaluator_id and evaluator_id.strip():
        known = sorted(df["evaluator_id"].dropna().unique())
        eid = evaluator_id.strip().lower()
        if eid not in {k.lower() for k in known}:
            return {"error": f"Unknown evaluator '{evaluator_id}'. Known values: {', '.join(known)}."}
        df = df[df["evaluator_id"].str.lower() == eid]
    rep = df[df["inspected_at"].notna()].copy()
    if rep.empty:
        return {"message": "No inspected vehicles for these filters."}
    rep["issues"] = rep.apply(quality_issues, axis=1)
    qa = rep[rep["qa_first_pass"].notna()]
    fpq = float(qa["qa_first_pass"].astype(bool).mean()) if len(qa) else None
    by_eval = (qa.assign(rework=~qa["qa_first_pass"].astype(bool)).groupby("evaluator_id")
                 .agg(reports=("rework", "size"), rework_rate=("rework", "mean"))
                 .sort_values("rework_rate", ascending=False))
    issues = rep[["status", "vehicle_id", "issues"]].explode("issues").dropna(subset=["issues"])
    out_issues = {}
    for issue, g in issues.groupby("issues"):
        out_issues[issue] = {
            "fixable_before_listing": int(g["status"].isin(PIPELINE_STATUSES).sum()),
            "slipped_through_to_auction": int((g["status"] == "listed").sum()),
            "suggested_action": QUALITY_ACTIONS[issue],
        }
    out = {
        "reports": int(len(rep)),
        "first_pass_quality": round(fpq, 3) if fpq is not None else None,
        "rework_rate": round(1 - fpq, 3) if fpq is not None else None,
        "rework_reasons": {k: int(v) for k, v in qa["rework_reason"].dropna().value_counts().items()},
        "rework_rate_by_evaluator": {e: {"reports": int(r["reports"]), "rework_rate": round(float(r["rework_rate"]), 3)}
                                     for e, r in by_eval.iterrows()},
        "report_issues": dict(sorted(out_issues.items(), key=lambda kv: kv[1]["slipped_through_to_auction"], reverse=True)),
    }
    listed = rep[rep["status"] == "listed"]
    if len(listed):
        a = load().set_index("vehicle_id")["sold"]
        sold = listed["vehicle_id"].map(a)
        has = listed["issues"].str.len() > 0
        if has.any() and (~has).any():
            out["auction_sales_rate"] = {"with_report_issue": round(float(sold[has].mean()), 3),
                                         "without_report_issue": round(float(sold[~has].mean()), 3)}
    return out


def readiness(row: pd.Series, q: dict = Q, as_of: pd.Timestamp = AS_OF) -> tuple[str, str]:
    """Rule-based blocker for an inspected vehicle that is not listed yet, and the next action."""
    issues = quality_issues(row, q)
    if row["status"] == "rework":
        return ("Rework at evaluator", f"Evaluator fixes: {row['rework_reason']}.")
    if row["status"] == "inspected":
        if issues:
            return ("In QA, issue found", "QA will likely send it back: " + "; ".join(QUALITY_ACTIONS[i] for i in issues))
        return ("Waiting for QA", "QA checks the report.")
    if issues:
        return ("Ready, but issue found", "Fix before listing: " + "; ".join(QUALITY_ACTIONS[i] for i in issues))
    return ("Ready to list", "Release price and publish the listing.")


@mcp.tool()
def get_listing_readiness(region: str | None = None, limit: int = 15) -> dict:
    """Inspected vehicles that are not listed yet: waiting for QA, in rework, or ready. Each with
    hours since the inspection, a rule-based blocker, report issues and a next action; vehicles
    past the listing target (hours from config.toml) are flagged. Longest waiting first.
    Returns counts per blocker and `total` (exact count).
    """
    if limit < 1:
        return {"error": "limit must be at least 1."}
    df = load_orders()
    if err := check_region(df, region):
        return {"error": err}
    p = filter_region(df, region)
    p = p[p["status"].isin(PIPELINE_STATUSES)].copy()
    if p.empty:
        return {"message": "No inspected vehicles are waiting to be listed for these filters."}
    p["hours_since_inspection"] = hours_between(p["inspected_at"], AS_OF).round(1)
    p["over_target"] = p["hours_since_inspection"] > Q["listing_target_hours"]
    p["issues"] = p.apply(quality_issues, axis=1)
    b = p.apply(readiness, axis=1)
    p["blocker"] = [x for x, _ in b]
    p["next_action"] = [y for _, y in b]
    p = p.sort_values("hours_since_inspection", ascending=False)
    by_blocker = {k: {"vehicles": int(len(g)), "over_target": int(g["over_target"].sum())}
                  for k, g in p.groupby("blocker")}
    cols = ["order_id", "vehicle_id", "region", "evaluator_id", "status", "hours_since_inspection",
            "over_target", "blocker", "issues", "next_action"]
    return {
        "as_of": fmt(AS_OF),
        "listing_target_hours": Q["listing_target_hours"],
        "total": int(len(p)),
        "over_target": int(p["over_target"].sum()),
        "by_blocker": dict(sorted(by_blocker.items(), key=lambda kv: kv[1]["vehicles"], reverse=True)),
        "shown": min(limit, len(p)),
        "vehicles": [{c: (r[c] if c == "issues" else fmt(r[c])) for c in cols} for _, r in p.head(limit).iterrows()],
    }


@mcp.tool()
def get_vehicle_timeline(vehicle_id: str) -> dict:
    """The whole path of one vehicle: registration, scheduling, visit, inspection, QA and listing,
    with hours between the steps, SLA status, missing intake data, report issues and blockers,
    followed by the auction result if it has been auctioned.
    """
    vehicle_id = vehicle_id.strip().upper()
    df = load_orders()
    row = df[df["vehicle_id"] == vehicle_id]
    if row.empty:
        return {"error": f"Vehicle {vehicle_id} not found."}
    rec = row.iloc[0]
    steps = [{"step": step, "at": fmt(rec[col])} for step, col in
             [("registered", "registered_at"), ("scheduled", "scheduled_at"),
              ("planned inspection", "planned_inspection_at"), ("visit logged", "visit_logged_at"),
              ("inspected", "inspected_at"),
              ("listed", "listed_at")]
             if pd.notna(rec[col]) and not (col == "planned_inspection_at" and pd.notna(rec["inspected_at"]))]
    out = {"vehicle_id": vehicle_id, "order_id": rec["order_id"], "region": rec["region"],
           "status": rec["status"], "evaluator_id": fmt(rec["evaluator_id"]), "steps": steps}
    if pd.notna(rec["inspected_at"]):
        tti = (rec["inspected_at"] - rec["registered_at"]).total_seconds() / 3600
        out["hours_to_inspection"] = round(tti, 1)
        out["within_sla"] = bool(sla_hours(rec["registered_at"], rec["inspected_at"]) <= INV["sla_hours_to_inspection"])
        if pd.notna(rec["listed_at"]):
            out["hours_inspection_to_listing"] = round((rec["listed_at"] - rec["inspected_at"]).total_seconds() / 3600, 1)
        else:
            out["blocker"], out["next_action"] = readiness(rec)
        out["report_issues"] = quality_issues(rec)
        if pd.notna(rec["qa_first_pass"]):
            out["qa_first_pass"] = bool(rec["qa_first_pass"])
            if pd.notna(rec["rework_reason"]):
                out["rework_reason"] = rec["rework_reason"]
    else:
        out["risk"], out["reason"] = delay_status(open_orders(row).iloc[0])
        out["next_action"] = DELAY_ACTIONS.get(out["reason"])
        out["intake_missing"] = intake_gaps(rec)
    auctions = load()
    a = auctions[auctions["vehicle_id"] == vehicle_id]
    if not a.empty:
        a = a.iloc[0]
        out["auction"] = {"sold": bool(a["sold"]), "auction_rounds": int(a["auction_rounds"]),
                          "days_in_inventory": int(a["days_in_inventory"]),
                          "reserve_price_eur": int(a["reserve_price_eur"]), "highest_bid_eur": int(a["highest_bid_eur"])}
    return out


@mcp.resource("auction://data-dictionary")
def data_dictionary() -> str:
    """Explains every column of the inspection-order and auction datasets, and every rule."""
    return (Path(__file__).parent / "DATA_DICTIONARY.md").read_text(encoding="utf-8")


if __name__ == "__main__":
    mcp.run()
