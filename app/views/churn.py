from pathlib import Path

import pandas as pd
import streamlit as st

OUT = Path(__file__).resolve().parents[2] / "outputs"

st.title("Churn analysis")
st.caption("Which students may be losing interest? HIGH = active Aug-Oct but no sessions in Nov-Dec. "
           "MEDIUM = still active but sessions fell 50%+. LOW = everyone else.")

df = pd.read_csv(OUT / "churn_at_risk.csv")
coef = pd.read_csv(OUT / "churn_logit_coefficients.csv")
auc = pd.read_csv(OUT / "churn_model_metrics.csv")["VALUE"].iloc[0]

counts = df["RISK_LEVEL"].value_counts()
c1, c2, c3, c4 = st.columns(4)
c1.metric("High risk", int(counts.get("High", 0)))
c2.metric("Medium risk", int(counts.get("Medium", 0)))
c3.metric("Low risk", int(counts.get("Low", 0)))
c4.metric("Model AUC (5-fold)", f"{auc:.2f}")

a, b = st.columns(2)
a.image(str(OUT / "churn_active_by_window.png"), width="stretch")
b.image(str(OUT / "churn_by_segment.png"), width="stretch")

st.subheader("At-risk students")
level = st.multiselect("Risk level", ["High", "Medium", "Low"], default=["High", "Medium"])
st.dataframe(df[df["RISK_LEVEL"].isin(level)], hide_index=True, width="stretch")

with st.expander("Correlation and logistic regression details"):
    st.image(str(OUT / "churn_correlation.png"), width=520)
    st.write("Logistic regression on Aug-Oct behaviour (standardized coefficients; positive = more likely to drop off):")
    st.dataframe(coef, hide_index=True)

st.subheader("How to keep students engaged")
st.markdown(
    """
- October activity is the main warning sign. Students whose sessions drop in October are the most likely to disappear,
  so the platform could trigger a check-in email when a student has no session for 3-4 weeks in the fall.
- Deadline reminders: remind students about application deadlines for programs they saved.
- Scholarship alerts: first-gen students drop off more often; send them scholarship and low-cost options for programs they viewed.
- Advisor nudge: offer a 15-minute advising slot to HIGH-risk students who had saved programs.
- Win-back in December: a short "what's new for next year" email with recommendations based on their saved countries.
"""
)
