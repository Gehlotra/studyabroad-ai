import streamlit as st

from db import household_view, student_profile

st.title("Data pull: STUDENT_ID = 10")
st.caption("Students, interactions and programs joined together and sorted by STUDENT_ID, SESSION_NUM, DATE, PROGRAM_ID, COUNTRY, FIELD. "
           "Only the last 7 days of Aug, Sep, Oct, Nov and Dec are included.")

profile = student_profile(10)
if profile.empty:
    st.warning("Student 10 is not in the database yet. Load the data on the Upload page.")
    st.stop()
st.subheader("Student profile")
st.dataframe(profile, hide_index=True, width="stretch")

df = household_view(10)
st.subheader(f"Activity ({len(df):,} rows)")
st.dataframe(df, hide_index=True, width="stretch")
