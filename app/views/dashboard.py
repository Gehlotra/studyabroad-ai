import pandas as pd
import plotly.express as px
import streamlit as st

from db import load_joined

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
WINDOWS = ["Aug", "Sep", "Oct", "Nov", "Dec"]

st.title("Dashboard")
st.caption("Business question: which destinations and fields are gaining interest, and does cost hold students back?")

df = load_joined()
if df.empty:
    st.warning("No data yet. Load the CSVs on the Upload page.")
    st.stop()

df["WINDOW"] = pd.to_datetime(df["DATE"]).dt.month.map({8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"})

# ---- filters (one row above the charts)
f1, f2, f3 = st.columns(3)
regions = f1.multiselect("Program region", sorted(df["REGION"].unique()))
years = f2.multiselect("Year in school", ["Freshman", "Sophomore", "Junior", "Senior", "Graduate"])
windows = f3.multiselect("Month window", WINDOWS)
if regions:
    df = df[df["REGION"].isin(regions)]
if years:
    df = df[df["YEAR_IN_SCHOOL"].isin(years)]
if windows:
    df = df[df["WINDOW"].isin(windows)]
if df.empty:
    st.info("No rows match these filters.")
    st.stop()

views = df[df["ACTION"] == "View"]
applies = df[df["ACTION"] == "Apply"]

# ---- KPIs
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Active students", f"{df['STUDENT_ID'].nunique():,}")
k2.metric("Sessions", f"{df['SESSION_NUM'].nunique():,}")
k3.metric("Applications", f"{len(applies):,}")
k4.metric("Platform revenue", f"${df['SPEND_USD'].sum():,.0f}")
k5.metric("Avg cost of programs viewed", f"${views['EST_COST_USD'].mean():,.0f}")


def style(fig, ytitle=None):
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=340, legend_title_text="",
                      plot_bgcolor="rgba(0,0,0,0)", yaxis_title=ytitle)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.2)")
    fig.update_xaxes(showgrid=False)
    return fig


c1, c2 = st.columns(2)

# Interest over time by region
trend = (views.groupby(["WINDOW", "REGION"]).size().rename("Views").reset_index())
trend["WINDOW"] = pd.Categorical(trend["WINDOW"], WINDOWS, ordered=True)
trend = trend.sort_values("WINDOW")
top_regions = views["REGION"].value_counts().head(4).index
trend.loc[~trend["REGION"].isin(top_regions), "REGION"] = "Other"
trend = trend.groupby(["WINDOW", "REGION"], observed=True)["Views"].sum().reset_index()
fig = px.line(trend, x="WINDOW", y="Views", color="REGION", markers=True,
              title="Program views by region over time",
              color_discrete_sequence=[BLUE, ORANGE, AQUA, "#f2a600", "#999999"])
fig.update_traces(line_width=2, marker_size=8)
c1.plotly_chart(style(fig), width="stretch")

# Top countries: views and applications
top = (df.groupby("COUNTRY").agg(Views=("ACTION", lambda a: (a == "View").sum()),
                                 Applications=("ACTION", lambda a: (a == "Apply").sum()))
       .sort_values("Views", ascending=False).head(10).reset_index())
fig = px.bar(top.iloc[::-1], x="Views", y="COUNTRY", orientation="h", title="Top 10 countries by views",
             hover_data=["Applications"], color_discrete_sequence=[BLUE])
c2.plotly_chart(style(fig), width="stretch")

c3, c4 = st.columns(2)

# Cost vs application rate
bands = pd.cut(df["EST_COST_USD"], [0, 8000, 12000, 16000, 1e9],
               labels=["Under $8k", "$8k-12k", "$12k-16k", "$16k+"])
rate = (df.assign(BAND=bands).groupby("BAND", observed=False)
        .apply(lambda g: (g["ACTION"] == "Apply").sum() / max((g["ACTION"] == "View").sum(), 1) * 100,
               include_groups=False)
        .rename("Apply rate (%)").reset_index())
fig = px.bar(rate, x="BAND", y="Apply rate (%)", title="Applications per 100 views, by program cost",
             color_discrete_sequence=[BLUE], text_auto=".1f")
c3.plotly_chart(style(fig, "Applications per 100 views"), width="stretch")

# Fields
fields = views["FIELD"].value_counts().reset_index()
fields.columns = ["FIELD", "Views"]
fig = px.bar(fields.iloc[::-1], x="Views", y="FIELD", orientation="h", title="Most viewed fields of study",
             color_discrete_sequence=[BLUE])
c4.plotly_chart(style(fig), width="stretch")

c5, c6 = st.columns(2)

# Premium vs non-premium spend per student
per_student = df.groupby(["STUDENT_ID", "PREMIUM_MEMBER"])["SPEND_USD"].sum().reset_index()
prem = per_student.groupby("PREMIUM_MEMBER")["SPEND_USD"].mean().reset_index()
prem["PREMIUM_MEMBER"] = prem["PREMIUM_MEMBER"].map({"Y": "Premium", "N": "Standard"})
fig = px.bar(prem, x="PREMIUM_MEMBER", y="SPEND_USD", title="Average spend per student: premium vs standard",
             color="PREMIUM_MEMBER", color_discrete_map={"Premium": BLUE, "Standard": ORANGE}, text_auto="$.0f")
fig.update_layout(showlegend=False)
c5.plotly_chart(style(fig, "USD per student"), width="stretch")

# Direct exchange vs third-party (like private label vs national brand)
prov = (df[df["ACTION"].isin(["View", "Apply"])].groupby(["PROVIDER_TYPE", "ACTION"]).size()
        .rename("Count").reset_index())
prov["Share (%)"] = prov.groupby("ACTION")["Count"].transform(lambda s: s / s.sum() * 100)
fig = px.bar(prov, x="ACTION", y="Share (%)", color="PROVIDER_TYPE", barmode="group",
             title="Direct exchange vs third-party programs", text_auto=".0f",
             color_discrete_sequence=[BLUE, ORANGE])
c6.plotly_chart(style(fig, "% of views / applications"), width="stretch")

st.subheader("What this shows")
peak = trend.groupby("WINDOW", observed=True)["Views"].sum().idxmax()
best_band = rate.sort_values("Apply rate (%)", ascending=False).iloc[0]
st.markdown(
    f"""
- Interest peaks in **{peak}**, right before spring application deadlines, so that's when reminders and advisor time matter most.
- **{top.iloc[0]['COUNTRY']}** and **{top.iloc[1]['COUNTRY']}** get the most views; these destinations deserve the most complete program pages.
- The **{best_band['BAND']}** cost band converts best ({best_band['Apply rate (%)']:.1f} applications per 100 views). Highlighting scholarships on expensive programs could lift their conversion.
- Premium members spend more per student, so premium features (deadline alerts, saved comparisons) are worth promoting.
"""
)
