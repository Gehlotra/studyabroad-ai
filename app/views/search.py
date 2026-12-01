import streamlit as st

from db import household_view, student_profile

st.title("Search a student")
st.caption("Enter a STUDENT_ID to pull that student's joined data (students + interactions + programs), sorted by "
           "STUDENT_ID → SESSION_NUM → DATE → PROGRAM_ID → COUNTRY → FIELD.")

with st.form("search"):
    sid = st.number_input("STUDENT_ID", min_value=1, step=1, value=10)
    go = st.form_submit_button("Search", type="primary")

if go:
    profile = student_profile(sid)
    if profile.empty:
        st.error(f"No student with STUDENT_ID = {sid}.")
        st.stop()
    st.subheader("Student profile")
    st.dataframe(profile, hide_index=True, width="stretch")
    df = household_view(sid)
    if df.empty:
        st.info("This student has no activity in the selected date windows.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sessions", df["SESSION_NUM"].nunique())
        c2.metric("Programs viewed", df.loc[df["ACTION"] == "View", "PROGRAM_ID"].nunique())
        c3.metric("Applications", int((df["ACTION"] == "Apply").sum()))
        c4.metric("Total spend", f"${df['SPEND_USD'].sum():,.0f}")
        st.subheader(f"Results ({len(df):,} rows)")
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("Download as CSV", df.to_csv(index=False), file_name=f"student_{sid}.csv")
