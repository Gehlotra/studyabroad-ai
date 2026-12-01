import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from db import load_joined
from external import (CURRENCY, WINDOWS, build_country_windows, daily_strength,
                      fetch_rates, fit_and_forecast)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"

st.title("External data: exchange rates and demand forecast")
st.caption("Extra credit (#9). We combine program views with daily USD exchange rates from the free "
           "[Frankfurter API](https://frankfurter.dev), joined on DATE + the program country's currency.")


@st.cache_data(ttl=86400, show_spinner="Fetching exchange rates from the Frankfurter API...")
def get_rates():
    return fetch_rates()


try:
    rates = get_rates()
except Exception as e:  # noqa: BLE001
    st.error(f"Could not reach the exchange-rate API right now: {e}")
    st.stop()

joined = load_joined()
if joined.empty:
    st.warning("No data yet. Load the CSVs on the Upload page.")
    st.stop()

strength = daily_strength(rates)
daily, cw = build_country_windows(joined, strength)
model, r2, coefs, nxt = fit_and_forecast(cw, strength)

st.markdown("**USD strength** = today's rate ÷ the average rate for Aug–Dec 2025. Above 1.0 means the dollar buys more "
            "than usual, so that destination is cheaper for a US student.")

# 1. USD strength over time for a few currencies
show = st.multiselect("Currencies to plot", sorted(set(CURRENCY.values())), default=["EUR", "GBP", "JPY", "AUD"])
s = strength[strength["CURRENCY"].isin(show)]
fig = px.line(s, x="DATE", y="USD_STRENGTH", color="CURRENCY", title="USD strength against each currency, Aug–Dec 2025",
              color_discrete_sequence=[BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"])
fig.add_hline(y=1.0, line_dash="dot", line_color="gray")
fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
st.plotly_chart(fig, width="stretch")

# 2. Relationship: within-country correlation (compare each country with itself over time)
cw["VIEWS_VS_AVG"] = cw["VIEWS"] / cw.groupby("COUNTRY")["VIEWS"].transform("mean")
cw["STRENGTH_VS_AVG"] = cw["USD_STRENGTH"] / cw.groupby("COUNTRY")["USD_STRENGTH"].transform("mean")
corr = cw[["VIEWS_VS_AVG", "STRENGTH_VS_AVG"]].corr().iloc[0, 1]

c1, c2, c3 = st.columns(3)
c1.metric("Correlation: USD strength vs views", f"{corr:+.2f}")
c2.metric("Model R²", f"{r2:.2f}")
c3.metric("Effect of +0.01 USD strength", f"{coefs['USD_STRENGTH'] * 0.01:+.1f} views / window")

fig = px.scatter(cw, x="STRENGTH_VS_AVG", y="VIEWS_VS_AVG", color="WINDOW", hover_data=["COUNTRY"],
                 category_orders={"WINDOW": WINDOWS}, title="Each dot = one country in one month window",
                 color_discrete_sequence=[BLUE, ORANGE, AQUA, YELLOW, "#6a4ce2"])
fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="",
                  xaxis_title="USD strength vs that country's average", yaxis_title="Views vs that country's average")
st.plotly_chart(fig, width="stretch")

# 3. Forecast next window by region
region = joined.drop_duplicates("COUNTRY").set_index("COUNTRY")["REGION"]
cw["REGION"] = cw["COUNTRY"].map(region)
nxt["REGION"] = nxt["COUNTRY"].map(region)
hist = cw.groupby(["REGION", "WINDOW"])["VIEWS"].sum().reset_index()
hist["WINDOW"] = pd.Categorical(hist["WINDOW"], WINDOWS + ["Jan (forecast)"], ordered=True)
fc = nxt.groupby("REGION")["FORECAST_VIEWS"].sum().reset_index()

top_regions = hist.groupby("REGION")["VIEWS"].sum().sort_values(ascending=False).head(4).index
palette = dict(zip(top_regions, [BLUE, ORANGE, AQUA, YELLOW]))
fig = go.Figure()
for reg in top_regions:
    h = hist[hist["REGION"] == reg].sort_values("WINDOW")
    f = fc[fc["REGION"] == reg]["FORECAST_VIEWS"].iloc[0]
    fig.add_trace(go.Scatter(x=h["WINDOW"].astype(str), y=h["VIEWS"], name=reg, mode="lines+markers",
                             line=dict(color=palette[reg], width=2), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=["Dec", "Jan (forecast)"], y=[h["VIEWS"].iloc[-1], f], mode="lines+markers",
                             line=dict(color=palette[reg], width=2, dash="dash"), marker=dict(size=8),
                             showlegend=False, hoverinfo="y"))
fig.update_layout(title="Program views by region, with next-window forecast (dashed)", height=380,
                  margin=dict(l=10, r=10, t=40, b=10), legend_title_text="", yaxis_title="Views")
st.plotly_chart(fig, width="stretch")

st.subheader("Forecast for the next window, by country")
st.dataframe(nxt.sort_values("FORECAST_VIEWS", ascending=False)[["COUNTRY", "REGION", "LATEST_USD_STRENGTH", "FORECAST_VIEWS"]],
             hide_index=True, width="stretch")

direction = "more" if corr > 0 else "fewer"
st.subheader("What it means")
st.markdown(
    f"""
- **Model:** linear regression, views = country baseline + time trend + USD strength, forecasting January using each
  country's latest exchange rate.
- **Finding:** the within-country correlation is **{corr:+.2f}**: when the dollar is stronger against a destination's
  currency, that destination gets slightly {direction} views. The effect is {'small' if abs(corr) < 0.3 else 'noticeable'}
  next to the seasonal pattern (Oct–Nov peak), so season matters more than exchange rates. Because the activity data is synthetic,
  treat this as a demonstration of the method, not a real-world result.
- **Inventory planning:** expect demand to fall after the November peak; plan advisor hours and info sessions for Sep–Nov.
- **Promotions:** when the dollar is strong against a currency, promote that country ("Japan is 8% cheaper than usual").
- **Product availability:** keep program pages for high-forecast countries complete and up to date before peak months.
- **Customer experience:** show costs in USD at today's rate, so students see the real price.
"""
)
