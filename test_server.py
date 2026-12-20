"""Tests for the Auction Ops MCP server. Run: uv run test_server.py

1. Unit tests for the unsold-reason rules, the euro-potential estimate, the SLA / delay rules,
   the intake and report-quality rules and the evaluator KPIs (small hand-made data), plus checks on the demo data.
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


# ---------------------------------------------------------------------------
# Inventory (process before the auction)
# ---------------------------------------------------------------------------
INV = {"sla_hours_to_inspection": 48, "at_risk_hours": 36}
NOW = pd.Timestamp("2026-12-12 18:00")


def order(age_h, status="scheduled", planned_in_h=None, visited=False, cancelled=False):
    """An open order registered age_h hours before NOW; planned_in_h = appointment relative to NOW."""
    planned = NOW + pd.Timedelta(hours=planned_in_h) if planned_in_h is not None else pd.NaT
    return pd.Series({"registered_at": NOW - pd.Timedelta(hours=age_h), "status": status,
                      "planned_inspection_at": planned,
                      "visit_logged_at": planned + pd.Timedelta(minutes=5) if visited else pd.NaT,
                      "dealer_cancelled": cancelled})


def test_delay_rules():
    d = lambda *a, **kw: server.delay_status(order(*a, **kw), inv=INV, as_of=NOW)
    assert d(10, planned_in_h=5) == ("ok", None)
    assert d(10, status="registered") == ("ok", None)                         # young, no appointment yet
    assert d(36, status="registered") == ("at risk", "Not scheduled yet")      # exactly at the warning age
    assert d(48, planned_in_h=-1) == ("at risk", "No visit logged")            # exactly 48 h is still in SLA
    assert d(49, status="registered") == ("breached", "Not scheduled yet")
    assert d(10, planned_in_h=40) == ("at risk", "Appointment after SLA")      # deadline in 38 h, booked in 40 h
    assert d(40, planned_in_h=2) == ("at risk", "Waiting for appointment")
    assert d(60, planned_in_h=-3) == ("breached", "No visit logged")
    # a past appointment: the visit log and cancellations separate a missing report from a no-show
    assert d(60, planned_in_h=-3, visited=True) == ("breached", "Visit logged, report missing")
    assert d(60, planned_in_h=-3, cancelled=True) == ("breached", "Dealer cancelled")
    assert d(60, planned_in_h=-3, visited=True, cancelled=True)[1] == "Visit logged, report missing"
    # thresholds come from config, not code
    assert server.delay_status(order(30, status="registered"), inv={**INV, "at_risk_hours": 24}, as_of=NOW)[0] == "at risk"


def test_orders_match_auctions():
    """Every auctioned vehicle has a finished order whose time to inspection equals its inspection_hours."""
    a = pd.read_csv("data/auctions.csv")
    o = server.load_orders()
    assert o["order_id"].is_unique and o["vehicle_id"].is_unique
    done = o[o["status"] == "listed"].merge(a, on="vehicle_id")
    assert len(done) == len(a), "every auction vehicle needs an order"
    tti = server.hours_between(done["registered_at"], done["inspected_at"])
    assert (tti - done["inspection_hours"]).abs().max() < 0.05
    assert (done["registered_at"] <= done["scheduled_at"]).all()
    assert (done["inspected_at"] < done["listed_at"]).all()
    assert done["listed_at"].dt.date.astype(str).eq(done["listed_date"]).all()
    assert set(o["status"]) == {"registered", "scheduled", "inspected", "rework", "ready", "listed"}
    after = o[o["inspected_at"].notna()]
    assert (after["registered_at"] <= after["scheduled_at"]).all() and (after["scheduled_at"] <= after["inspected_at"]).all()
    assert (after["visit_logged_at"] < after["inspected_at"]).all() and (after["inspected_at"] <= server.AS_OF).all()
    assert after["inspected_at"].dt.hour.between(8, 16).all(), "inspections happen in working hours"
    pipe = o[o["status"].isin(server.PIPELINE_STATUSES)]
    assert pipe["listed_at"].isna().all()
    assert (pipe["status"] == "rework").eq(pipe["rework_reason"].notna()).all()
    assert pipe.loc[pipe["status"] == "inspected", "qa_first_pass"].isna().all()
    open_ = o[o["status"].isin(server.OPEN_STATUSES)]
    assert open_["inspected_at"].isna().all() and (open_["registered_at"] <= server.AS_OF).all()
    booked = o[o["planned_inspection_at"].notna()]
    assert (booked["registered_at"] <= booked["scheduled_at"]).all(), "booked before registration"
    assert (booked["scheduled_at"] <= booked["planned_inspection_at"]).all(), "appointment before booking"
    assert open_["report_photos"].isna().all() and open_["qa_first_pass"].isna().all()
    # a visit or cancellation is only logged for appointments that have passed
    logged = open_[open_["visit_logged_at"].notna() | open_["dealer_cancelled"]]
    assert (logged["planned_inspection_at"] < server.AS_OF).all()
    assert open_.loc[open_["status"] == "registered", "evaluator_id"].isna().all()
    assert open_.loc[open_["status"] == "scheduled", "evaluator_id"].notna().all()


def test_evaluator_kpis_math():
    t = pd.Timestamp("2026-12-01 09:00")
    df = pd.DataFrame({
        "evaluator_id": ["E1", "E1", "E1", "E2"], "region": ["R", "R", "R", "R"],
        "status": ["listed", "listed", "listed", "scheduled"],
        "inspected_at": [t, t + pd.Timedelta(hours=2), t + pd.Timedelta(days=1), pd.NaT],
        "inspection_minutes": [60, 60, 60, None], "travel_minutes": [30, 30, 30, None],
    })
    df.loc[3, "evaluator_id"] = "E1"
    k = server.evaluator_kpis(df, workday_hours=8).loc["E1"]
    assert k["inspections"] == 3 and k["active_days"] == 2 and k["inspections_per_active_day"] == 1.5
    assert k["travel_time_share"] == round(90 / 270, 3)
    assert k["utilization"] == round(270 / (2 * 8 * 60), 3)
    assert k["open_scheduled_orders"] == 1


def test_inventory_tools():
    k = server.get_inventory_kpis()
    o = server.load_orders()
    assert k["orders"] == len(o)
    assert k["inspected"] + k["open_not_scheduled"] + k["open_scheduled"] == k["orders"]
    assert k["in_qa"] + k["in_rework"] + k["ready_to_list"] + k["listed"] == k["inspected"]
    assert abs(k["first_pass_quality"] + k["rework_rate"] - 1) < 1e-9
    assert 0 < k["sla_compliance"] < 1
    by = server.get_inventory_kpis(group_by="region")["by_region"]
    assert sum(v["orders"] for v in by.values()) == len(o)
    assert server.get_inventory_kpis(region=" de-west ")["orders"] == by["DE-West"]["orders"]

    b = server.get_backlog(limit=5)
    assert b["total_matching"] == k["open_not_scheduled"] + k["open_scheduled"] == sum(b["by_risk"].values())
    assert b["shown"] == 5 and "note" in b
    ages = [r["age_hours"] for r in b["orders"]]
    assert ages == sorted(ages, reverse=True)
    br = server.get_backlog(risk="breached", limit=1000)
    assert br["total_matching"] == k["open_sla_breached"] and all(r["reason"] for r in br["orders"])
    assert server.get_backlog(status="registered", limit=1000)["total_matching"] == k["open_not_scheduled"]
    json.dumps(b)

    s = server.find_sla_breaches()
    assert s["total_at_risk_or_breached"] == k["open_at_risk"] + k["open_sla_breached"]
    assert sum(v["orders"] for v in s["by_reason"].values()) == s["total_at_risk_or_breached"]
    assert set(s["by_reason"]) <= set(server.DELAY_ACTIONS)

    e = server.get_evaluator_kpis()
    assert sum(v["inspections"] for v in e["evaluators"].values()) == k["inspected"]
    json.dumps(e)

    first = br["orders"][0]
    sug = server.suggest_evaluator(first["order_id"].lower())
    assert sug["suggested_evaluator"].startswith(f"EV-{first['region']}-")
    assert sug["ranking"][0]["open_scheduled_orders"] == min(r["open_scheduled_orders"] for r in sug["ranking"])

    t = server.get_vehicle_timeline(" v100001")
    assert [s["step"] for s in t["steps"]] == ["registered", "scheduled", "visit logged", "inspected", "listed"]
    assert "auction" in t and isinstance(t["within_sla"], bool)
    t = server.get_vehicle_timeline(first["vehicle_id"])
    assert "auction" not in t and t["risk"] == "breached" and t["next_action"]


def test_inventory_edge_cases():
    for tool in (server.get_inventory_kpis, server.get_backlog, server.find_sla_breaches, server.get_evaluator_kpis):
        r = tool(region="Mars")
        assert "Unknown region 'Mars'" in r["error"] and "DE-West" in r["error"], tool.__name__
    assert "group_by must be one of" in server.get_inventory_kpis(group_by="colour")["error"]
    assert "risk must be one of" in server.get_backlog(risk="late")["error"]
    assert "status must be one of" in server.get_backlog(status="listed")["error"]
    assert "at least 1" in server.get_backlog(limit=0)["error"]
    assert "not found" in server.suggest_evaluator("O999999")["error"]
    assert "already listed" in server.suggest_evaluator("O200000")["error"]
    assert "not found" in server.get_vehicle_timeline("V999999")["error"]
    for tool in (server.check_intake, server.find_quality_issues, server.get_listing_readiness):
        assert "Unknown region 'Mars'" in tool(region="Mars")["error"], tool.__name__
    assert "at least 1" in server.check_intake(limit=0)["error"]
    assert "at least 1" in server.get_listing_readiness(limit=0)["error"]
    assert "Unknown evaluator" in server.find_quality_issues(evaluator_id="EV-XX-9")["error"]


def test_passed_appointment_is_flagged_early():
    """A young order whose appointment passed without an inspection is flagged after the grace period."""
    inv = {**INV, "appointment_grace_hours": 2}
    d = lambda *a, **kw: server.delay_status(order(*a, **kw), inv=inv, as_of=NOW)
    assert d(10, planned_in_h=-1) == ("ok", None)                               # inside the 2 h grace
    assert d(10, planned_in_h=-3) == ("at risk", "No visit logged")
    assert d(10, planned_in_h=-3, visited=True) == ("at risk", "Visit logged, report missing")
    assert d(10, planned_in_h=-3, cancelled=True) == ("at risk", "Dealer cancelled")
    assert d(10, status="registered") == ("ok", None)


def test_sla_without_weekends():
    fri = pd.Timestamp("2026-10-30 15:23")                                     # a Friday
    assert server.weekend_hours(fri, fri + pd.Timedelta(days=3)) == 48           # all of Sat + Sun
    assert server.weekend_hours(pd.Timestamp("2026-11-02 08:00"), pd.Timestamp("2026-11-03 08:00")) == 0
    on = {**INV, "sla_count_weekends": True}
    off = {**INV, "sla_count_weekends": False}
    assert server.sla_deadline(fri, on) == fri + pd.Timedelta(hours=48)
    assert server.sla_deadline(fri, off) == pd.Timestamp("2026-11-03 15:23")     # Tuesday, weekend skipped
    assert server.sla_deadline(pd.Timestamp("2026-10-31 10:00"), off) == pd.Timestamp("2026-11-04 00:00")  # Sat start: clock runs from Monday 00:00
    tue = pd.Timestamp("2026-11-03 09:59")
    assert round(server.sla_hours(fri, tue, on), 1) == 90.6 and round(server.sla_hours(fri, tue, off), 1) == 42.6
    # the same Friday order is breached with weekends counted, but only at risk without them
    row = pd.Series({"registered_at": fri, "status": "registered", "planned_inspection_at": pd.NaT})
    mon_noon = pd.Timestamp("2026-11-02 12:00")
    assert server.delay_status(row, inv=on, as_of=mon_noon)[0] == "breached"
    assert server.delay_status(row, inv=off, as_of=mon_noon) == ("ok", None)    # 20.6 h on the SLA clock
    # default config counts weekends, so nothing changes unless switched off
    assert server.INV["sla_count_weekends"] is True


def test_auction_kpis_by_evaluator():
    by_eval = server.get_auction_kpis(group_by="evaluator_id")
    assert sum(v["vehicles"] for v in by_eval.values()) == len(pd.read_csv("data/auctions.csv"))
    assert all(k.startswith("EV-") for k in by_eval)
    rates = [v["sales_rate"] for v in by_eval.values()]
    assert rates == sorted(rates)
    by_region = server.get_auction_kpis(group_by="region", make="BMW")
    assert sum(v["vehicles"] for v in by_region.values()) == server.get_auction_kpis(make="BMW")["vehicles"]


def test_auction_filters_evaluator_and_grade():
    df = server.with_inspection(pd.read_csv("data/auctions.csv"))
    sub = df[(df["evaluator_id"] == "EV-DE-South-2") & (df["condition_grade"] == 3)]
    k = server.get_auction_kpis(evaluator_id=" ev-de-south-2 ", condition_grade=3)
    assert k["vehicles"] == len(sub) and k["sold"] == int(sub["sold"].sum())
    by_grade = server.get_auction_kpis(evaluator_id="EV-DE-South-2", group_by="condition_grade")
    assert sum(v["vehicles"] for v in by_grade.values()) == int((df["evaluator_id"] == "EV-DE-South-2").sum())
    assert by_grade["3"]["vehicles"] == len(sub)
    assert server.get_auction_kpis(condition_grade=5)["vehicles"] == int((df["condition_grade"] == 5).sum())
    assert "condition_grade must be one of" in server.get_auction_kpis(condition_grade=9)["error"]
    assert "Unknown evaluator" in server.get_auction_kpis(evaluator_id="EV-XX-1")["error"]


def test_grade_adjusted_math():
    # Grade 1 sells 3 of 4, grade 5 sells 1 of 4. A has only grade-5 cars, B only grade-1 cars.
    df = pd.DataFrame({
        "evaluator_id": ["A", "A", "A", "B", "B", "B", "C", "C"],
        "condition_grade": [5, 5, 5, 1, 1, 1, 1, 5],
        "sold": [True, False, False, True, True, True, False, False],
    })
    out = server.grade_adjusted(df)
    a, b, c = out["A"], out["B"], out["C"]
    assert a["sales_rate"] == round(1 / 3, 3) and a["expected_from_grade_mix"] == 0.25   # low rate, but hard cars
    assert a["grade_adjusted_difference_pts"] == round((1 / 3 - 0.25) * 100, 1)
    assert b["expected_from_grade_mix"] == 0.75 and b["grade_adjusted_difference_pts"] == 25.0
    assert c["expected_from_grade_mix"] == 0.5 and c["grade_adjusted_difference_pts"] == -50.0
    assert a["margin_pts"] == round(1.96 * (3 * 0.25 * 0.75) ** 0.5 / 3 * 100, 1)
    assert list(out) == ["C", "A", "B"], "sorted from most below expected"
    assert c["by_grade"][1] == {"vehicles": 1, "sales_rate": 0.0, "all_evaluators": 0.75}


def test_compare_evaluator_sales():
    r = server.compare_evaluator_sales()
    assert r["vehicles"] == len(pd.read_csv("data/auctions.csv"))
    ev = r["by_evaluator"]
    assert sum(v["vehicles"] for v in ev.values()) == r["vehicles"]
    # weighted by vehicles, actual and expected rates average out to the same overall rate
    tot = lambda key: sum(v[key] * v["vehicles"] for v in ev.values()) / r["vehicles"]
    assert abs(tot("sales_rate") - tot("expected_from_grade_mix")) < 0.002
    assert all(v["verdict"] in {"better than expected", "worse than expected", "within normal variation"} for v in ev.values())
    assert server.compare_evaluator_sales(make="BMW")["vehicles"] == server.get_auction_kpis(make="BMW")["vehicles"]
    assert "Unknown make" in server.compare_evaluator_sales(make="Ferrari")["error"]
    json.dumps(r)


def test_tools_agree_on_appointment_times():
    """Every tool reads the planned inspection time from the same column, so they always show the same value."""
    o = server.load_orders().set_index("order_id")
    backlog = {r["order_id"]: r["planned_inspection_at"] for r in server.get_backlog(limit=10_000)["orders"]}
    intake = {r["order_id"]: r["planned_inspection_at"] for r in server.check_intake(limit=10_000)["orders"]}
    assert len(backlog) == len(server.open_orders(server.load_orders()))
    for oid, planned in intake.items():
        assert planned == backlog[oid], oid
    for oid in ["O202035", "O202051", "O202087", "O202097"]:
        want = server.fmt(o.loc[oid, "planned_inspection_at"])
        assert backlog[oid] == want
        steps = {s["step"]: s["at"] for s in server.get_vehicle_timeline(o.loc[oid, "vehicle_id"])["steps"]}
        assert steps.get("planned inspection") == want
    assert backlog["O202035"] == "2026-12-13 09:56"      # after its registration (12 Dec 10:36)


QC = {"min_report_photos": 30, "max_km_per_year": 40000, "min_km_per_year": 1000, "min_dealer_photos": 4}


def report(photos=35, km=50_000, age=3, vin_ok=True, status="ready", rework_reason=None):
    return pd.Series({"report_photos": photos, "mileage_km": km, "age_years": age, "vin_check_ok": vin_ok,
                      "status": status, "rework_reason": rework_reason})


def test_quality_rules():
    q = lambda **kw: server.quality_issues(report(**kw), q=QC)
    assert q() == []
    assert q(photos=30) == [] and q(photos=29) == ["Photos incomplete"]          # 30 is enough
    assert q(km=120_000, age=3) == [] and q(km=120_300, age=3) == ["Mileage implausible"]
    assert q(km=2_000, age=2) == [] and q(km=1_900, age=2) == ["Mileage implausible"]  # under 1,000 km/year
    assert q(km=500, age=1) == []                                                # rule needs age >= 2
    assert q(vin_ok=False) == ["VIN / mileage check failed"]
    assert q(photos=10, vin_ok=False) == ["Photos incomplete", "VIN / mileage check failed"]
    assert q(km=float("nan"), photos=float("nan"), vin_ok=pd.NA) == []           # unknown is not an issue
    # readiness blocker
    r = lambda **kw: server.readiness(report(**kw), q=QC)[0]
    assert r() == "Ready to list"
    assert r(photos=10) == "Ready, but issue found"
    assert r(status="inspected") == "Waiting for QA"
    assert r(status="inspected", vin_ok=False) == "In QA, issue found"
    assert r(status="rework", rework_reason="Equipment wrong") == "Rework at evaluator"


def test_intake_rules():
    row = lambda **kw: pd.Series({"registration_doc": True, "vin_decoded": True, "dealer_photos": 6,
                                  "mileage_km": 40_000, **kw})
    g = lambda **kw: server.intake_gaps(row(**kw), q=QC)
    assert g() == [] and g(dealer_photos=4) == []
    assert g(dealer_photos=3) == ["Too few dealer photos"]
    assert g(registration_doc=False, vin_decoded=False, mileage_km=float("nan")) == [
        "Registration document missing", "VIN not decoded", "Mileage missing"]


def test_quality_tools():
    k = server.get_inventory_kpis()
    c = server.check_intake(limit=3)
    assert c["open_orders"] == k["open_not_scheduled"] + k["open_scheduled"]
    assert c["data_completeness"] == round(1 - c["total_incomplete"] / c["open_orders"], 3)
    assert len(c["orders"]) == 3 and all(len(o["missing"]) == len(o["ask_dealer"]) > 0 for o in c["orders"])
    json.dumps(c)

    f = server.find_quality_issues()
    assert f["reports"] == k["inspected"] and f["rework_rate"] == k["rework_rate"]
    assert list(f["rework_rate_by_evaluator"])[0] == "EV-DE-South-2"            # the pattern in the demo data
    qa = server.load_orders()["qa_first_pass"].dropna().astype(bool)
    assert sum(f["rework_reasons"].values()) == int((~qa).sum())
    sr = f["auction_sales_rate"]
    assert sr["with_report_issue"] < sr["without_report_issue"]
    one = server.find_quality_issues(evaluator_id=" ev-de-south-2 ")
    assert one["rework_rate_by_evaluator"].keys() == {"EV-DE-South-2"}
    json.dumps(f)

    r = server.get_listing_readiness(limit=1000)
    assert r["total"] == k["in_qa"] + k["in_rework"] + k["ready_to_list"] == r["shown"]
    assert sum(v["vehicles"] for v in r["by_blocker"].values()) == r["total"]
    hs = [v["hours_since_inspection"] for v in r["vehicles"]]
    assert hs == sorted(hs, reverse=True)
    assert all(v["over_target"] == (v["hours_since_inspection"] > 24) for v in r["vehicles"])
    json.dumps(r)
    t = server.get_vehicle_timeline(r["vehicles"][0]["vehicle_id"])
    assert t["blocker"] and "auction" not in t and "listed" not in [s["step"] for s in t["steps"]]


async def test_end_to_end():
    params = StdioServerParameters(command=sys.executable, args=["server.py"])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = {t.name for t in (await s.list_tools()).tools}
            print("TOOLS:", sorted(tools))
            assert tools == {"get_auction_kpis", "find_unsold_vehicles", "analyze_unsold_reasons",
                             "get_vehicle", "estimate_remedy_potential",
                             "get_inventory_kpis", "get_backlog", "find_sla_breaches",
                             "get_evaluator_kpis", "suggest_evaluator", "get_vehicle_timeline",
                             "check_intake", "find_quality_issues", "get_listing_readiness",
                             "compare_evaluator_sales", "get_guarantee_performance"}
            for name, args in [("get_auction_kpis", {}),
                               ("get_auction_kpis", {"group_by": "make"}),
                               ("analyze_unsold_reasons", {}),
                               ("find_unsold_vehicles", {"min_rounds": 3, "limit": 3}),
                               ("find_unsold_vehicles", {"min_rounds": 3, "include_sold": True, "limit": 3}),
                               ("find_unsold_vehicles", {"min_rounds": 1, "evaluator_id": "EV-DE-South-2", "condition_grade": 4}),
                               ("get_auction_kpis", {"min_rounds": 4}),
                               ("get_vehicle", {"vehicle_id": "V100007"}),
                               ("get_guarantee_performance", {"group_by": "region"}),
                               ("estimate_remedy_potential", {}),
                               ("get_inventory_kpis", {"group_by": "region"}),
                               ("get_backlog", {"risk": "breached", "limit": 3}),
                               ("find_sla_breaches", {}),
                               ("get_evaluator_kpis", {"region": "DE-West"}),
                               ("suggest_evaluator", {"order_id": "O202051"}),
                               ("get_vehicle_timeline", {"vehicle_id": "V100007"}),
                               ("check_intake", {"limit": 3}),
                               ("find_quality_issues", {}),
                               ("get_listing_readiness", {"limit": 3}),
                               ("get_auction_kpis", {"evaluator_id": "EV-DE-South-2", "group_by": "condition_grade"}),
                               ("compare_evaluator_sales", {"make": "BMW"})]:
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


def test_unsold_by_evaluator_and_grade():
    """find_unsold_vehicles shows the inspecting evaluator and filters by evaluator + grade,
    agreeing with get_auction_kpis on the same filters."""
    r = server.find_unsold_vehicles(min_rounds=1, limit=5)
    assert all(v["evaluator_id"] for v in r["vehicles"])
    eid = "EV-DE-South-2"
    k = server.get_auction_kpis(evaluator_id=eid)
    r = server.find_unsold_vehicles(min_rounds=1, evaluator_id=eid, limit=10_000)
    assert r["total_matching"] == k["unsold"] == r["shown"]
    assert all(v["evaluator_id"] == eid for v in r["vehicles"])
    for grade in range(1, 6):
        k = server.get_auction_kpis(evaluator_id=eid, condition_grade=grade)
        r = server.find_unsold_vehicles(min_rounds=1, evaluator_id=" ev-de-south-2 ", condition_grade=grade)
        expected = k.get("unsold", 0)
        assert r["total_matching"] == expected, (grade, r, k)
        assert all(v["condition_grade"] == grade for v in r["vehicles"])
    r = server.find_unsold_vehicles(min_rounds=1, evaluator_id=eid, include_sold=True, limit=10_000)
    assert r["total_matching"] == server.get_auction_kpis(evaluator_id=eid)["vehicles"]
    assert "Unknown evaluator" in server.find_unsold_vehicles(evaluator_id="EV-XX-1")["error"]
    assert "condition_grade must be one of" in server.find_unsold_vehicles(condition_grade=9)["error"]
    json.dumps(r)


def test_cost_and_registrations_per_day():
    """Cost per inspection follows the hourly-cost assumption; registrations per day cover the whole window."""
    o = server.load_orders()
    done = o[o["inspected_at"].notna()]
    rate = server.INV["evaluator_cost_per_hour_eur"]
    k = server.get_inventory_kpis()
    expected = ((done["inspection_minutes"] + done["travel_minutes"]) / 60 * rate).mean()
    assert abs(k["cost_per_inspection_eur"] - expected) < 0.01
    assert k["evaluator_cost_per_hour_eur"] == rate
    days = (server.AS_OF.normalize() - o["registered_at"].min().normalize()).days + 1
    assert k["registrations_per_day"] == round(len(o) / days, 1)
    by_region = server.get_inventory_kpis(group_by="region")["by_region"]
    assert all(v["cost_per_inspection_eur"] > 0 and v["registrations_per_day"] > 0 for v in by_region.values())
    # doubling the hourly cost doubles the cost per inspection
    assert abs(server.cost_per_inspection(done, rate * 2) - 2 * server.cost_per_inspection(done, rate)) < 0.02
    ev = server.get_evaluator_kpis()["evaluators"]
    assert all(v["cost_per_inspection_eur"] > 0 for v in ev.values())


def test_guarantee_performance():
    """Guarantee price vs. highest bid: counts, shortfall sums, groups add up, vehicles without one stay clean."""
    df = pd.read_csv("data/auctions.csv")
    g = df.dropna(subset=["guarantee_price_eur"])
    assert 0 < len(g) < len(df)
    # guarantees only for vehicles up to 8 years and grade 1-3
    assert g["age_years"].max() <= 8 and g["condition_grade"].max() <= 3
    short = (g["guarantee_price_eur"] - g["highest_bid_eur"]).clip(lower=0)
    r = server.get_guarantee_performance()
    assert r["vehicles_with_guarantee"] == len(g) and r["vehicles"] == len(df)
    assert r["total_shortfall_eur"] == int(short.sum())
    assert r["share_bid_reached_guarantee"] == round(float((g["highest_bid_eur"] >= g["guarantee_price_eur"]).mean()), 3)
    tops = [v["shortfall_eur"] for v in r["largest_shortfalls"]]
    assert len(tops) == 5 and tops == sorted(tops, reverse=True) and tops[0] == int(short.max())
    for col in ("make", "condition_grade", "evaluator_id", "region"):
        by = r_by = server.get_guarantee_performance(group_by=col)["by_" + col]
        assert sum(v["vehicles_with_guarantee"] for v in by.values()) == len(g)
        assert sum(v["total_shortfall_eur"] for v in r_by.values()) == int(short.sum())
    t = server.get_guarantee_performance(make="tesla")
    assert t["vehicles_with_guarantee"] == int((g["make"] == "Tesla").sum())
    assert "group_by must be" in server.get_guarantee_performance(group_by="colour")["error"]
    assert "Unknown make" in server.get_guarantee_performance(make="Ferrari")["error"]
    # get_vehicle: plain JSON with and without a guarantee
    with_g = server.get_vehicle(g.iloc[0]["vehicle_id"])
    assert isinstance(with_g["guarantee_price_eur"], int) and with_g["guarantee_shortfall_eur"] >= 0
    without = server.get_vehicle(df[df["guarantee_price_eur"].isna()].iloc[0]["vehicle_id"])
    assert without["guarantee_price_eur"] is None and "guarantee_shortfall_eur" not in without
    json.dumps(with_g, allow_nan=False); json.dumps(without, allow_nan=False); json.dumps(r, allow_nan=False)


if __name__ == "__main__":
    # Run every test_ function in this file, so a new test can never be forgotten here.
    unit_tests = [f for n, f in list(globals().items()) if n.startswith("test_") and not asyncio.iscoroutinefunction(f)]
    for t in unit_tests:
        t()
        print("ok", t.__name__)
    print(f"{len(unit_tests)} unit tests passed.")
    asyncio.run(test_end_to_end())
    print("\nAll tests passed.")
