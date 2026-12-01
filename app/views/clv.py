from pathlib import Path

import pandas as pd
import streamlit as st

OUT = Path(__file__).resolve().parents[2] / "outputs"

st.title("Machine learning and CLV")

st.subheader("Three models in brief")
st.markdown(
    """
- **Linear Regression** fits a straight-line relationship between the inputs and a number to predict. It is fast and
  easy to explain, but it misses non-linear patterns and is sensitive to outliers.
- **Random Forest** builds many decision trees on random samples of the data and averages their answers. It handles
  mixed data types and non-linear patterns, resists overfitting, and shows which features matter most.
- **Gradient Boosting** builds trees one after another, each fixing the errors of the last. It is often the most
  accurate, but it needs careful tuning and can overfit small datasets.
"""
)

st.subheader("Predicting Customer Lifetime Value (CLV)")
st.markdown(
    """
**How can we predict which students will generate the most long-term revenue?** CLV here is the money a student spends
through the platform (application fees and booking deposits). We take what each student did in Aug–Oct (sessions, saves,
applications, time spent, cost of programs viewed) plus who they are (year, budget, first-gen, premium) and train a model
to predict their spending in Nov–Dec. Students with the highest predicted value get priority support.

**Why Random Forest:** it had the best accuracy of the three in 5-fold cross-validation, works with both number and
category columns, catches non-linear patterns, stays stable
on only ~400 students, and its feature importance explains *why* a student scores high.
"""
)

comp = pd.read_csv(OUT / "clv_model_comparison.csv")
st.dataframe(comp, hide_index=True)
st.caption("R² = share of variation explained (higher is better). MAE = average error in USD (lower is better). "
           "Spending is hard to predict exactly, so we use the model to rank students rather than forecast exact dollars.")

a, b = st.columns(2)
a.image(str(OUT / "clv_feature_importance.png"), width="stretch")
b.image(str(OUT / "clv_by_segment.png"), width="stretch")

pred = pd.read_csv(OUT / "clv_predictions.csv")
st.subheader("Top 20 students by predicted CLV")
st.dataframe(pred.head(20), hide_index=True, width="stretch")

st.markdown(
    """
**How the business uses it:** give High-CLV students premium trials and advisor check-ins, make sure their saved programs
have complete information, and track whether High-CLV students also appear on the churn list, since those are the most
costly students to lose.
"""
)
