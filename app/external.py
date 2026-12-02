"""
External data for requirement #9: daily exchange rates from the free Frankfurter API
(https://frankfurter.dev, no API key; rates come from central banks such as the ECB).

USD_STRENGTH = rate on a day / average rate over Aug-Dec for that currency.
  above 1.0: the dollar buys more local currency than usual (destination is cheaper for US students)
  below 1.0: the dollar is weaker than usual
"""
import os

import numpy as np
import pandas as pd
import requests

CURRENCY = {
    "United Kingdom": "GBP", "Ireland": "EUR", "Spain": "EUR", "France": "EUR", "Italy": "EUR",
    "Germany": "EUR", "Netherlands": "EUR", "Mexico": "MXN", "Denmark": "DKK", "Sweden": "SEK",
    "Japan": "JPY", "South Korea": "KRW", "Singapore": "SGD", "Australia": "AUD", "New Zealand": "NZD",
    "Canada": "CAD", "Brazil": "BRL", "South Africa": "ZAR", "India": "INR", "Czech Republic": "CZK",
    "Thailand": "THB",
}
START, END = "2025-08-18", "2025-12-31"
WINDOWS = ["Aug", "Sep", "Oct", "Nov", "Dec"]


def fetch_rates(start=START, end=END):
    """Returns a DataFrame: DATE, CURRENCY, RATE (units of currency per 1 USD)."""
    quotes = sorted(set(CURRENCY.values()))
    if os.environ.get("FX_FAKE") == "1":  # offline testing only
        rng = np.random.default_rng(1)
        days = pd.bdate_range(start, end)
        rows = []
        for q in quotes:
            walk = np.exp(np.cumsum(rng.normal(0, 0.004, len(days))))
            rows += [{"DATE": d.date(), "CURRENCY": q, "RATE": float(w)} for d, w in zip(days, walk)]
        return pd.DataFrame(rows)

    try:
        r = requests.get("https://api.frankfurter.dev/v2/rates",
                         params={"from": start, "to": end, "base": "USD", "quotes": ",".join(quotes)}, timeout=30)
        r.raise_for_status()
        data = r.json()
        df = pd.DataFrame(data).rename(columns={"date": "DATE", "quote": "CURRENCY", "rate": "RATE"})
        df = df[df["CURRENCY"] != "USD"][["DATE", "CURRENCY", "RATE"]]
    except Exception:  # fall back to the older v1 format
        r = requests.get(f"https://api.frankfurter.dev/v1/{start}..{end}",
                         params={"base": "USD", "symbols": ",".join(quotes)}, timeout=30)
        r.raise_for_status()
        rates = r.json()["rates"]
        df = pd.DataFrame([{"DATE": d, "CURRENCY": c, "RATE": v} for d, cur in rates.items() for c, v in cur.items()])
    df["DATE"] = pd.to_datetime(df["DATE"]).dt.date
    return df


def daily_strength(rates):
    """Fill weekends/holidays with the last known rate and compute USD_STRENGTH per currency per day."""
    rates = rates.copy()
    rates["DATE"] = pd.to_datetime(rates["DATE"])
    wide = rates.pivot_table(index="DATE", columns="CURRENCY", values="RATE")
    wide = wide.reindex(pd.date_range(wide.index.min(), END)).ffill()
    strength = wide / wide.mean()
    out = strength.stack().rename("USD_STRENGTH").reset_index()
    out.columns = ["DATE", "CURRENCY", "USD_STRENGTH"]
    out["DATE"] = out["DATE"].dt.date
    return out


def build_country_windows(joined, strength):
    """Views per country per month window, joined with that window's average USD strength."""
    j = joined.copy()
    j["CURRENCY"] = j["COUNTRY"].map(CURRENCY)
    j = j[j["CURRENCY"].notna()]
    views = j[j["ACTION"] == "View"].groupby(["DATE", "COUNTRY", "CURRENCY"]).size().rename("VIEWS").reset_index()
    daily = views.merge(strength, on=["DATE", "CURRENCY"], how="left")
    daily["WINDOW"] = pd.to_datetime(daily["DATE"]).dt.month.map(dict(zip(range(8, 13), WINDOWS)))
    cw = (daily.groupby(["COUNTRY", "WINDOW"])
          .agg(VIEWS=("VIEWS", "sum"), USD_STRENGTH=("USD_STRENGTH", "mean")).reset_index())
    cw["WINDOW_IDX"] = cw["WINDOW"].map({w: i for i, w in enumerate(WINDOWS)})
    return daily, cw


def fit_and_forecast(cw, strength):
    """
    Linear regression:  views = country baseline + b1 * window number + b2 * USD strength
    Forecast the next window (Jan 2026) using each country's latest USD strength.
    """
    from sklearn.linear_model import LinearRegression

    X = pd.get_dummies(cw["COUNTRY"], prefix="C", dtype=float)
    X["WINDOW_IDX"] = cw["WINDOW_IDX"]
    X["USD_STRENGTH"] = cw["USD_STRENGTH"]
    model = LinearRegression().fit(X, cw["VIEWS"])
    r2 = model.score(X, cw["VIEWS"])
    coefs = dict(zip(X.columns, model.coef_))

    latest = strength.sort_values("DATE").groupby("CURRENCY")["USD_STRENGTH"].last()
    countries = sorted(cw["COUNTRY"].unique())
    nxt = pd.DataFrame({"COUNTRY": countries})
    Xn = pd.get_dummies(nxt["COUNTRY"], prefix="C", dtype=float).reindex(columns=X.columns, fill_value=0.0)
    Xn["WINDOW_IDX"] = len(WINDOWS)
    Xn["USD_STRENGTH"] = nxt["COUNTRY"].map(CURRENCY).map(latest).values
    nxt["FORECAST_VIEWS"] = np.clip(model.predict(Xn), 0, None).round(0)
    nxt["LATEST_USD_STRENGTH"] = Xn["USD_STRENGTH"].round(3).values
    return model, r2, coefs, nxt
