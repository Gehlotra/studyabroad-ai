import streamlit as st

from db import table_counts, using_azure

st.title("StudyAbroad AI")
st.write(
    "StudyAbroad AI helps students find study abroad programs that fit their major, budget and goals. "
    "This app stores program and student activity data in the cloud, lets you search and upload data, "
    "and turns it into insights: which destinations are trending, what students compare together, "
    "who may be losing interest, and which students bring the most long-term value."
)

counts = table_counts()
c1, c2, c3 = st.columns(3)
c1.metric("Students", f"{counts['students']:,}")
c2.metric("Programs", f"{counts['programs']:,}")
c3.metric("Interactions", f"{counts['interactions']:,}")

st.subheader("How it's built")
st.markdown(
    """
- Data: students (like retail households), programs (like products), interactions (like transactions).
  Only the last 7 days of Aug, Sep, Oct, Nov and Dec are used.
- Cloud: Azure SQL Database stores the data, an Azure Virtual Machine (Ubuntu) runs this Streamlit app, and the code
  is on GitHub. The VM pulls updates from GitHub.
- Analytics: Random Forest for CLV, rule-based + logistic regression for churn, Apriori for basket analysis,
  and live exchange-rate data from the Frankfurter API for forecasting.
"""
)
st.info("Note: student and activity data is synthetic (generated for this project), like the anonymized retail sample.")
if not using_azure():
    st.warning("Running in local test mode (SQLite). On Azure this connects to Azure SQL Database.")
