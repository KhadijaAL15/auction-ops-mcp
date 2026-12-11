"""Auction Ops MCP server.

Lets an AI assistant (e.g. Claude Desktop) answer operational questions about
used-car auctions: KPIs, unsold vehicles, likely reasons and next actions.

Data: data/auctions.csv (synthetic demo data, see generate_data.py).
Run:  uv run server.py   (or: python server.py)
"""
from pathlib import Path

import pandas as pd
from mcp.server.mcpserver import MCPServer

DATA_PATH = Path(__file__).parent / "data" / "auctions.csv"

mcp = MCPServer("auction-ops", instructions="Answers operational questions about used-car auctions: KPIs, unsold vehicles, likely reasons and next actions. Data is synthetic demo data.")


def load() -> pd.DataFrame:
    """Read the auction data fresh on every call, so updates show up immediately."""
    return pd.read_csv(DATA_PATH)


def filter_df(df: pd.DataFrame, make: str | None, country: str | None, fuel: str | None) -> pd.DataFrame:
    if make:
        df = df[df["make"].str.lower() == make.lower()]
    if country:
        df = df[df["seller_country"].str.upper() == country.upper()]
    if fuel:
        df = df[df["fuel"].str.lower() == fuel.lower()]
    return df


def classify(row: pd.Series) -> str:
    """Rule-based reason why a vehicle did not sell. Rules decide; the AI explains."""
    gap = row["highest_bid_eur"] / row["reserve_price_eur"]
    if not row["photos_complete"]:
        return "Incomplete listing"
    if gap >= 0.92:
        return "Reserve slightly too high"
    if row["condition_grade"] >= 4:
        return "Weak condition report"
    return "Low demand / pricing gap"


ACTIONS = {
    "Incomplete listing": "Complete photos and data before the next auction round.",
    "Reserve slightly too high": "Bid is within 8% of the reserve: propose a counter-offer or a small reserve adjustment to the seller.",
    "Weak condition report": "Check whether a small repair pays off, or target buyers who specialise in damaged vehicles.",
    "Low demand / pricing gap": "Review the reserve against recent transaction prices for this model; consider a different auction format or market.",
}


@mcp.tool()
def get_auction_kpis(make: str | None = None, country: str | None = None,
                     fuel: str | None = None, group_by: str | None = None) -> dict:
    """Core auction KPIs, optionally filtered by make, seller country or fuel,
    and optionally broken down by one column (make, seller_country, fuel, condition_grade).

    Returns sales rate, number of vehicles, average bid-to-reserve ratio,
    average auction rounds and average days in inventory.
    """
    df = filter_df(load(), make, country, fuel)
    if df.empty:
        return {"message": "No vehicles match these filters."}

    def kpis(d: pd.DataFrame) -> dict:
        return {
            "vehicles": int(len(d)),
            "sales_rate": round(float(d["sold"].mean()), 3),
            "avg_bid_to_reserve": round(float((d["highest_bid_eur"] / d["reserve_price_eur"]).mean()), 3),
            "avg_auction_rounds": round(float(d["auction_rounds"].mean()), 2),
            "avg_days_in_inventory": round(float(d["days_in_inventory"].mean()), 1),
            "median_inspection_hours": round(float(d["inspection_hours"].median()), 1),
        }

    allowed = {"make", "seller_country", "fuel", "condition_grade"}
    if group_by:
        if group_by not in allowed:
            return {"error": f"group_by must be one of {sorted(allowed)}"}
        result = {str(k): kpis(g) for k, g in df.groupby(group_by)}
        return dict(sorted(result.items(), key=lambda kv: kv[1]["sales_rate"]))
    return kpis(df)


@mcp.tool()
def find_unsold_vehicles(min_rounds: int = 2, make: str | None = None,
                         country: str | None = None, limit: int = 15) -> list[dict]:
    """Unsold vehicles that already went through at least `min_rounds` auction rounds,
    sorted by days in inventory (longest first). Each comes with the gap between
    highest bid and reserve, a likely reason and a suggested next action."""
    df = filter_df(load(), make, country, None)
    df = df[(~df["sold"]) & (df["auction_rounds"] >= min_rounds)].copy()
    df["gap_eur"] = df["reserve_price_eur"] - df["highest_bid_eur"]
    df["reason"] = df.apply(classify, axis=1)
    df["next_action"] = df["reason"].map(ACTIONS)
    df = df.sort_values("days_in_inventory", ascending=False).head(limit)
    cols = ["vehicle_id", "make", "seller_country", "condition_grade", "auction_rounds",
            "days_in_inventory", "reserve_price_eur", "highest_bid_eur", "gap_eur", "reason", "next_action"]
    return df[cols].to_dict(orient="records")


@mcp.tool()
def analyze_unsold_reasons(make: str | None = None, country: str | None = None) -> dict:
    """Groups all unsold vehicles by likely reason, with count, share, total price gap
    in EUR and a suggested action per reason. Use this to find the biggest lever."""
    df = filter_df(load(), make, country, None)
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


@mcp.tool()
def get_vehicle(vehicle_id: str) -> dict:
    """All data for one vehicle, plus reason and next action if it is unsold."""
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
