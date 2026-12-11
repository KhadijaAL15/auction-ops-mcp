"""Tests for the Auction Ops MCP server. Run: uv run test_server.py

1. Unit tests for the unsold-reason rules and the euro-potential estimate (small hand-made data).
2. End-to-end: start the server over stdio like Claude Desktop does and call every tool.

Exits with an error (non-zero) if any check fails, so GitHub Actions marks the run as failed.
"""
import asyncio, json, sys

import pandas as pd
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import server

RULES = {"reserve_close_ratio": 0.92, "weak_condition_grade": 4}
REMEDIES = {
    "Incomplete listing": {"success_rate": 0.5, "cost_per_vehicle_eur": 40},
    "Reserve slightly too high": {"success_rate": 0.6, "cost_per_vehicle_eur": 0},
    "Weak condition report": {"success_rate": 0.3, "cost_per_vehicle_eur": 350},
    "Low demand / pricing gap": {"success_rate": 0.1, "cost_per_vehicle_eur": 0},
}


def vehicle(photos=True, reserve=10_000, bid=8_000, grade=2):
    return {"photos_complete": photos, "reserve_price_eur": reserve,
            "highest_bid_eur": bid, "condition_grade": grade, "sold": False}


def test_config_loaded():
    assert 0 < server.RULES["reserve_close_ratio"] < 1
    assert set(server.REMEDIES) == set(server.ACTIONS), "every reason needs remedy assumptions"
    for a in server.REMEDIES.values():
        assert 0 <= a["success_rate"] <= 1 and a["cost_per_vehicle_eur"] >= 0


def test_classify_rules():
    c = lambda **kw: server.classify(pd.Series(vehicle(**kw)), rules=RULES)
    assert c(photos=False, bid=9_500) == "Incomplete listing"          # photos checked first
    assert c(bid=9_200) == "Reserve slightly too high"                 # exactly 92 %
    assert c(bid=9_199, grade=4) == "Weak condition report"            # just below 92 %
    assert c(bid=8_000, grade=3) == "Low demand / pricing gap"
    # thresholds come from config, not code
    assert server.classify(pd.Series(vehicle(bid=8_500)), rules={**RULES, "reserve_close_ratio": 0.85}) == "Reserve slightly too high"


def test_remedy_potential():
    df = pd.DataFrame([
        vehicle(photos=False, bid=6_000), vehicle(photos=False, bid=4_000),  # incomplete: 10k bids
        vehicle(bid=9_500),                                                  # reserve close: 9.5k
        vehicle(bid=5_000, grade=5),                                         # weak condition: 5k
        vehicle(bid=3_000),                                                  # low demand: 3k
    ])
    out = server.remedy_potential(df, rules=RULES, remedies=REMEDIES)
    inc = out["Incomplete listing"]
    assert inc["vehicles"] == 2 and inc["expected_extra_sales"] == 1.0
    assert inc["sales_value_unlocked_eur"] == 5_000 and inc["remedy_cost_eur"] == 80
    assert inc["net_potential_eur"] == 4_920
    assert out["Reserve slightly too high"]["net_potential_eur"] == 5_700
    assert out["Weak condition report"]["net_potential_eur"] == 1_150      # 1,500 - 350
    assert out["Low demand / pricing gap"]["net_potential_eur"] == 300
    assert list(out) == ["Reserve slightly too high", "Incomplete listing",
                         "Weak condition report", "Low demand / pricing gap"], "sorted by net potential"


def test_sold_matches_prices():
    """A vehicle is sold exactly when its highest bid meets or beats the reserve (bid == reserve sells)."""
    df = pd.read_csv("data/auctions.csv")
    should_sell = df["highest_bid_eur"] >= df["reserve_price_eur"]
    wrong = df.loc[df["sold"] != should_sell, "vehicle_id"].tolist()
    assert not wrong, f"'sold' does not match bid >= reserve for: {wrong}"


def test_rounds_filter_and_counts():
    """Rounds filters are inclusive, counts are exact even when the list is cut off."""
    df = pd.read_csv("data/auctions.csv")
    over3 = df[df["auction_rounds"] > 3]
    k = server.get_auction_kpis(min_rounds=4)
    assert k["vehicles"] == len(over3)
    assert k["sold"] + k["unsold"] == k["vehicles"]
    assert k["unsold"] == int((~over3["sold"]).sum())
    k = server.get_auction_kpis(min_rounds=2, max_rounds=3)
    assert k["vehicles"] == int(df["auction_rounds"].between(2, 3).sum())
    by_rounds = server.get_auction_kpis(group_by="auction_rounds")
    assert sum(v["vehicles"] for v in by_rounds.values()) == len(df)

    r = server.find_unsold_vehicles(min_rounds=4, limit=5)
    assert r["total_matching"] == int((~over3["sold"]).sum())
    assert r["shown"] == 5 and len(r["vehicles"]) == 5 and "note" in r
    assert all(v["auction_rounds"] >= 4 and v["reason"] for v in r["vehicles"])

    r = server.find_unsold_vehicles(min_rounds=1, max_rounds=1, include_sold=True, limit=10_000)
    one = df[df["auction_rounds"] == 1]
    assert r["total_matching"] == len(one) == r["shown"] and "note" not in r
    sold = [v for v in r["vehicles"] if v["status"] == "sold"]
    assert len(sold) == int(one["sold"].sum())
    assert all(v["reason"] is None and v["next_action"] is None for v in sold)
    json.dumps(r)  # must be plain JSON for the MCP client


def test_unknown_filter_values():
    """A typo in make / country / fuel gives a clear error with the valid values, in every tool."""
    for tool in (server.get_auction_kpis, server.find_unsold_vehicles,
                 server.analyze_unsold_reasons, server.estimate_remedy_potential):
        r = tool(make="Ferrari")
        assert "Unknown make 'Ferrari'" in r["error"] and "BMW" in r["error"], (tool.__name__, r)
        r = tool(country="XX")
        assert "Unknown country 'XX'" in r["error"] and "DE" in r["error"], (tool.__name__, r)
    assert "Unknown fuel" in server.get_auction_kpis(fuel="Steam")["error"]
    assert "Unknown fuel" in server.find_unsold_vehicles(fuel="Steam")["error"]


def test_filters_ignore_case_and_spaces():
    df = pd.read_csv("data/auctions.csv")
    de = int((df["seller_country"] == "DE").sum())
    for country in ("DE", "de", " de ", "De"):
        assert server.get_auction_kpis(country=country)["vehicles"] == de, country
    bmw = server.get_auction_kpis(make="BMW")["vehicles"]
    assert server.get_auction_kpis(make="  bmw")["vehicles"] == bmw
    assert server.get_auction_kpis(fuel="electric")["vehicles"] == int((df["fuel"] == "Electric").sum())
    # empty strings mean "no filter", like leaving the filter out
    assert server.get_auction_kpis(make="", country="")["vehicles"] == len(df)


def test_rounds_edge_cases():
    df = pd.read_csv("data/auctions.csv")
    assert "greater than max_rounds" in server.get_auction_kpis(min_rounds=4, max_rounds=2)["error"]
    assert "greater than max_rounds" in server.find_unsold_vehicles(min_rounds=4, max_rounds=2)["error"]
    # min == max is allowed and means "exactly"
    assert server.get_auction_kpis(min_rounds=2, max_rounds=2)["vehicles"] == int((df["auction_rounds"] == 2).sum())
    # valid but nothing matches (no vehicle has 5+ rounds): a message, not an error
    assert "error" not in server.get_auction_kpis(min_rounds=5)
    assert "No vehicles" in server.get_auction_kpis(min_rounds=5)["message"]
    r = server.find_unsold_vehicles(min_rounds=5)
    assert r["total_matching"] == 0 and r["vehicles"] == [] and "message" in r and "note" not in r


def test_group_by_and_limit_checks():
    assert "group_by must be one of" in server.get_auction_kpis(group_by="colour")["error"]
    # a bad group_by is reported even when the filters match nothing
    assert "group_by must be one of" in server.get_auction_kpis(min_rounds=5, group_by="colour")["error"]
    for limit in (0, -3):
        assert "limit" in server.find_unsold_vehicles(limit=limit)["error"]
    r = server.find_unsold_vehicles(limit=1)
    assert r["shown"] == 1 and r["total_matching"] > 1 and "note" in r


def test_get_vehicle():
    df = pd.read_csv("data/auctions.csv")
    assert "not found" in server.get_vehicle("V999999")["error"]
    assert "not found" in server.get_vehicle("")["error"]
    sold_id = df.loc[df["sold"], "vehicle_id"].iloc[0]
    unsold_id = df.loc[~df["sold"], "vehicle_id"].iloc[0]
    v = server.get_vehicle(sold_id)
    assert v["vehicle_id"] == sold_id and v["sold"] is True and "reason" not in v
    v = server.get_vehicle(unsold_id)
    assert v["sold"] is False and v["reason"] in server.ACTIONS and v["next_action"] == server.ACTIONS[v["reason"]]
    # lower case and stray spaces still find the vehicle
    assert server.get_vehicle(f" {unsold_id.lower()} ")["vehicle_id"] == unsold_id
    json.dumps(v)  # must be plain JSON for the MCP client


def test_no_unsold_vehicles():
    """When every vehicle in the selection is sold, tools say so instead of crashing."""
    df = pd.read_csv("data/auctions.csv")
    all_sold = df[df["sold"]].reset_index(drop=True)
    original = server.load
    server.load = lambda: all_sold.copy()
    try:
        assert "No unsold" in server.analyze_unsold_reasons()["message"]
        assert "No unsold" in server.estimate_remedy_potential()["message"]
        r = server.find_unsold_vehicles(min_rounds=1)
        assert r["total_matching"] == 0 and r["vehicles"] == []
        k = server.get_auction_kpis()
        assert k["unsold"] == 0 and k["sales_rate"] == 1.0
    finally:
        server.load = original


def test_totals_add_up():
    """Reason breakdowns cover every unsold vehicle exactly once."""
    df = pd.read_csv("data/auctions.csv")
    unsold = int((~df["sold"]).sum())
    reasons = server.analyze_unsold_reasons()
    assert sum(v["vehicles"] for v in reasons.values()) == unsold
    assert abs(sum(v["share_of_unsold"] for v in reasons.values()) - 1) < 0.01
    remedy = server.estimate_remedy_potential()
    assert sum(v["vehicles"] for v in remedy["by_reason"].values()) == unsold
    assert server.find_unsold_vehicles(min_rounds=1)["total_matching"] == unsold
    k = server.get_auction_kpis()
    assert k["vehicles"] == len(df) and k["unsold"] == unsold


async def test_end_to_end():
    params = StdioServerParameters(command=sys.executable, args=["server.py"])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = {t.name for t in (await s.list_tools()).tools}
            print("TOOLS:", sorted(tools))
            assert tools == {"get_auction_kpis", "find_unsold_vehicles", "analyze_unsold_reasons",
                             "get_vehicle", "estimate_remedy_potential"}
            for name, args in [("get_auction_kpis", {}),
                               ("get_auction_kpis", {"group_by": "make"}),
                               ("analyze_unsold_reasons", {}),
                               ("find_unsold_vehicles", {"min_rounds": 3, "limit": 3}),
                               ("find_unsold_vehicles", {"min_rounds": 3, "include_sold": True, "limit": 3}),
                               ("get_auction_kpis", {"min_rounds": 4}),
                               ("get_vehicle", {"vehicle_id": "V100007"}),
                               ("estimate_remedy_potential", {})]:
                res = await s.call_tool(name, args)
                assert not res.is_error, f"{name} returned an error: {res.content}"
                text = res.content[0].text
                print(f"\n== {name} {args}\n", text[:700])
                assert '"error"' not in text, f"{name} {args}: {text[:200]}"
            data = json.loads((await s.call_tool("estimate_remedy_potential", {})).content[0].text)
            assert data["total_net_potential_eur"] > 0 and len(data["by_reason"]) == 4
            # Wrong input types and missing required inputs are rejected cleanly, not crashing the server
            for name, args in [("get_auction_kpis", {"min_rounds": "lots"}),
                               ("find_unsold_vehicles", {"limit": "ten"}),
                               ("get_vehicle", {})]:
                res = await s.call_tool(name, args)
                assert res.is_error, f"{name} {args} should be rejected"
            # Unknown values come back as a readable error the assistant can pass on
            text = (await s.call_tool("find_unsold_vehicles", {"make": "Ferrari"})).content[0].text
            assert "Unknown make" in text
            text = (await s.call_tool("get_vehicle", {"vehicle_id": "V999999"})).content[0].text
            assert "not found" in text
            # server still answers after the bad calls
            assert not (await s.call_tool("get_auction_kpis", {})).is_error
            res = await s.read_resource("auction://data-dictionary")
            assert "Data dictionary" in res.contents[0].text
            print("\nRESOURCE ok:", res.contents[0].text[:60])


if __name__ == "__main__":
    # Run every test_ function in this file, so a new test can never be forgotten here.
    unit_tests = [f for n, f in list(globals().items()) if n.startswith("test_") and not asyncio.iscoroutinefunction(f)]
    for t in unit_tests:
        t()
        print("ok", t.__name__)
    print(f"{len(unit_tests)} unit tests passed.")
    asyncio.run(test_end_to_end())
    print("\nAll tests passed.")
