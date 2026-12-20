"""Generate a synthetic dataset of used-car auction listings (demo data only)."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 2000

makes = {"Volkswagen": 24000, "BMW": 31000, "Mercedes-Benz": 33000, "Audi": 29000, "Skoda": 19000,
         "Opel": 13000, "Ford": 14000, "Renault": 12000, "Toyota": 18000, "Tesla": 30000}
make_demand = {"Volkswagen": 1.02, "BMW": 1.0, "Mercedes-Benz": 1.0, "Audi": 1.01, "Skoda": 1.03,
               "Opel": 0.95, "Ford": 0.96, "Renault": 0.93, "Toyota": 1.02, "Tesla": 0.88}
fuels = ["Petrol", "Diesel", "Hybrid", "Electric"]
countries = ["DE", "FR", "IT", "NL", "AT", "PL"]

make = rng.choice(list(makes), N, p=[.18, .12, .12, .11, .1, .08, .08, .07, .08, .06])
fuel = np.where(make == "Tesla", "Electric", rng.choice(fuels, N, p=[.45, .35, .12, .08]))
age = rng.integers(1, 12, N)
km = (age * rng.normal(17000, 5000, N)).clip(3000, 280000).round(-2)
condition = rng.choice([1, 2, 3, 4, 5], N, p=[.15, .35, .3, .15, .05])  # 1 = best, 5 = worst
photos_complete = rng.random(N) > 0.12
country = rng.choice(countries, N, p=[.55, .12, .1, .1, .07, .06])

base = np.array([makes[m] for m in make]) * (0.88 ** age) * (1 - km / 600000)
market_value = base * (1.06 - 0.06 * condition)
reserve = market_value * rng.normal(0.93, 0.08, N)          # some sellers ask too much
demand = np.array([make_demand[m] for m in make])
bid_factor = demand * (1 - 0.06 * (~photos_complete)) * (1 - 0.035 * np.clip(condition - 2, 0, None)) * rng.normal(1.0, 0.07, N)
highest_bid = market_value * bid_factor
# Round to whole 10 EUR first, then decide "sold" on the rounded prices that end up in the CSV.
# Comparing unrounded values marked cars as unsold whose bid equals the reserve in the data.
reserve = reserve.round(-1).astype(int)
highest_bid = highest_bid.round(-1).astype(int)
sold = highest_bid >= reserve  # a bid that meets the reserve exactly is a sale
auction_rounds = np.where(sold, rng.choice([1, 2, 3], N, p=[.7, .22, .08]), rng.choice([1, 2, 3, 4], N, p=[.3, .3, .25, .15]))
days_in_inventory = (auction_rounds * rng.normal(6, 2, N) + rng.normal(4, 2, N)).clip(1).round()
inspection_hours = rng.gamma(2.0, 14, N).round(1)
listed = pd.Timestamp("2026-09-01") + pd.to_timedelta(rng.integers(0, 100, N), unit="D")

df = pd.DataFrame({
    "vehicle_id": [f"V{100000 + i}" for i in range(N)],
    "listed_date": listed.date,
    "seller_country": country,
    "make": make,
    "fuel": fuel,
    "age_years": age,
    "mileage_km": km.astype(int),
    "condition_grade": condition,
    "photos_complete": photos_complete,
    "reserve_price_eur": reserve,
    "highest_bid_eur": highest_bid,
    "sold": sold,
    "auction_rounds": auction_rounds,
    "days_in_inventory": days_in_inventory.astype(int),
    "inspection_hours": inspection_hours,
})
# Guarantee price: for some vehicles (younger, grade 1-3) the pricing model promised the seller a
# price before the auction. It is based on market value only, so it does not know that some makes
# draw weaker demand. A separate random generator keeps every column above unchanged.
g_rng = np.random.default_rng(7)
has_guarantee = (age <= 8) & (condition <= 3) & (g_rng.random(N) < 0.5)
guarantee = (market_value * g_rng.normal(0.96, 0.05, N)).round(-1)
df["guarantee_price_eur"] = pd.array(np.where(has_guarantee, guarantee, np.nan), dtype="Int64")
df.to_csv("data/auctions.csv", index=False)
print(df.shape, "sales rate:", round(df.sold.mean(), 3), "with guarantee:", int(has_guarantee.sum()))
