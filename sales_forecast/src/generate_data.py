"""
Generate realistic synthetic daily sales data for 4 years (2021-01-01 to 2024-12-31)
across 3 regions and 3 product categories, with:
  - long-term trend (with a structural break / growth acceleration)
  - yearly seasonality (holiday peaks: Nov-Dec, summer dip)
  - weekly seasonality (weekend lift)
  - promotional spikes (random campaigns)
  - macro "price index" and "marketing spend" regressors (for regression model)
  - heteroskedastic noise (variance grows with level)
Saved to /home/claude/sales_forecast/data/sales_data.csv
"""
import numpy as np
import pandas as pd

np.random.seed(42)

START, END = "2021-01-01", "2024-12-31"
dates = pd.date_range(START, END, freq="D")
n = len(dates)

regions = ["North", "South", "West"]
categories = ["Electronics", "Apparel", "Home & Garden"]

rows = []
for region in regions:
    region_base = {"North": 1200, "South": 950, "West": 1080}[region]
    for cat in categories:
        cat_mult = {"Electronics": 1.3, "Apparel": 0.9, "Home & Garden": 1.0}[cat]
        base = region_base * cat_mult

        t = np.arange(n)
        # trend: gentle growth, with acceleration after day 600 (mid-2022 strategy shift)
        trend = base + 0.35 * t + np.where(t > 600, 0.55 * (t - 600), 0)

        # yearly seasonality (smooth) + extra holiday bump late Nov/Dec
        doy = dates.dayofyear.values
        yearly = 140 * np.sin(2 * np.pi * (doy - 80) / 365.25) * cat_mult
        month = dates.month.values
        day = dates.day.values
        holiday_bump = np.where(((month == 11) & (day >= 20)) | (month == 12), 1.0, 0.0)
        holiday_bump *= (250 * cat_mult) * (1 + 0.3 * np.sin(2 * np.pi * t / n))

        # weekly seasonality: weekend lift for Apparel/Home, weekday lift for Electronics(B2B-like)
        dow = dates.dayofweek.values  # 0=Mon
        if cat == "Electronics":
            weekly = np.where(dow < 5, 60, -20)
        else:
            weekly = np.where(dow >= 5, 90, -10)

        # marketing spend regressor (drives sales with lag-0 effect) + price index regressor
        marketing_spend = 50 + 30 * np.sin(2 * np.pi * t / 90) + np.random.normal(0, 8, n)
        marketing_spend = np.clip(marketing_spend, 5, None)
        price_index = 100 + 5 * np.sin(2 * np.pi * t / 180) + np.random.normal(0, 1.5, n)

        marketing_effect = 1.8 * marketing_spend
        price_effect = -3.0 * (price_index - 100)

        # random promo campaigns: ~12 per year, lasting 3-5 days, +40-90% lift
        promo = np.zeros(n)
        n_years = 4
        for _ in range(12 * n_years):
            start_idx = np.random.randint(0, n - 6)
            length = np.random.randint(3, 6)
            lift = np.random.uniform(0.4, 0.9)
            promo[start_idx:start_idx + length] += base * lift

        # heteroskedastic noise: std grows mildly with level
        level = trend + yearly + holiday_bump + weekly + marketing_effect + price_effect + promo
        noise_std = 0.06 * np.clip(level, 50, None) + 15
        noise = np.random.normal(0, noise_std)

        sales = np.clip(level + noise, 0, None).round(0)

        df = pd.DataFrame({
            "date": dates,
            "region": region,
            "category": cat,
            "marketing_spend": marketing_spend.round(2),
            "price_index": price_index.round(2),
            "is_promo": (promo > 0).astype(int),
            "sales": sales
        })
        rows.append(df)

full = pd.concat(rows, ignore_index=True).sort_values(["date", "region", "category"])
full.to_csv("/home/claude/sales_forecast/data/sales_data.csv", index=False)
print(f"Generated {len(full):,} rows across {len(regions)} regions x {len(categories)} categories")
print(full.head())
print(full.groupby(["region", "category"])["sales"].agg(["mean", "std", "min", "max"]).round(1))
