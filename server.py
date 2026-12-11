"""Auction Ops MCP server.

Lets an AI assistant (e.g. Claude Desktop) answer operational questions about
used-car auctions: KPIs, unsold vehicles, likely reasons and next actions.

Data: data/auctions.csv (synthetic demo data, see generate_data.py).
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

mcp = MCPServer("auction-ops", instructions="Answers operational questions about used-car auctions: KPIs, unsold vehicles, likely reasons and next actions. Data is synthetic demo data.")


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


@mcp.tool()
def get_auction_kpis(make: str | None = None, country: str | None = None,
                     fuel: str | None = None, min_rounds: int | None = None,
                     max_rounds: int | None = None, group_by: str | None = None) -> dict:
    """Core auction KPIs for ALL vehicles (sold and unsold), optionally filtered by make,
    seller country, fuel and number of auction rounds, and optionally broken down by one
    column (make, seller_country, fuel, condition_grade, auction_rounds).

    Rounds filters are inclusive: "more than 3 rounds" = min_rounds=4, "at most 2" = max_rounds=2.
    Use this for "how many vehicles ..." questions: it returns exact counts (vehicles, sold,
    unsold) plus sales rate, average bid-to-reserve ratio, average auction rounds and
    average days in inventory.
    """
    allowed = {"make", "seller_country", "fuel", "condition_grade", "auction_rounds"}
    if group_by and group_by not in allowed:
        return {"error": f"group_by must be one of {sorted(allowed)}"}
    df = load()
    if err := check_filters(df, make, country, fuel, min_rounds, max_rounds):
        return {"error": err}
    df = filter_df(df, make, country, fuel, min_rounds, max_rounds)
    if df.empty:
        return {"message": "No vehicles match these filters."}

    def kpis(d: pd.DataFrame) -> dict:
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

    if group_by:
        result = {str(k): kpis(g) for k, g in df.groupby(group_by)}
        return dict(sorted(result.items(), key=lambda kv: kv[1]["sales_rate"]))
    return kpis(df)


@mcp.tool()
def find_unsold_vehicles(min_rounds: int = 2, max_rounds: int | None = None, make: str | None = None,
                         country: str | None = None, fuel: str | None = None,
                         include_sold: bool = False, limit: int = 15) -> dict:
    """Vehicles that went through at least `min_rounds` (and at most `max_rounds`) auction
    rounds, sorted by days in inventory (longest first). Rounds filters are inclusive:
    "more than 3 rounds" = min_rounds=4.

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
    df = filter_df(df, make, country, fuel, min_rounds, max_rounds)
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
    cols = ["vehicle_id", "make", "seller_country", "status", "condition_grade", "auction_rounds",
            "days_in_inventory", "reserve_price_eur", "highest_bid_eur", "gap_eur", "reason", "next_action"]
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
    out = {k: (v.item() if hasattr(v, "item") else v) for k, v in rec.items()}
    if not rec["sold"]:
        reason = classify(rec)
        out["reason"] = reason
        out["next_action"] = ACTIONS[reason]
    return out


@mcp.resource("auction://data-dictionary")
def data_dictionary() -> str:
    """Explains every column of the auction dataset."""
    return (Path(__file__).parent / "DATA_DICTIONARY.md").read_text(encoding="utf-8")


if __name__ == "__main__":
    mcp.run()
