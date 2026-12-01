import pandas as pd
import streamlit as st

from db import COLUMNS, clean_upload, load_dataframe, table_counts

st.title("Upload data")
st.caption("Upload new CSV files with the same structure as the original tables. "
           "After loading, the Search page and Dashboard use the new data right away.")

LABELS = {"students": "Students", "programs": "Programs", "interactions": "Interactions"}
name = st.selectbox("Which table?", list(LABELS), format_func=LABELS.get)
st.write("Required columns: " + ", ".join(f"`{c}`" for c in COLUMNS[name]))

mode_label = st.radio(
    "How should it load?",
    ["Add new rows (update rows with the same ID)", "Replace the whole table"],
    help="Interactions have no ID, so 'Add' simply adds the rows.",
)
mode = "replace" if mode_label.startswith("Replace") else "upsert"

file = st.file_uploader("CSV file", type="csv")
if file is not None:
    raw = pd.read_csv(file)
    st.write(f"Preview ({len(raw):,} rows):")
    st.dataframe(raw.head(10), hide_index=True, width="stretch")
    df, err = clean_upload(name, raw)
    if err:
        st.error(err)
    elif st.button("Load into database", type="primary"):
        with st.spinner("Loading..."):
            before = table_counts()[name]
            n = load_dataframe(name, df, mode)
            after = table_counts()[name]
        st.success(f"Loaded {n:,} rows into **{LABELS[name]}**. Table now has {after:,} rows (was {before:,}).")
        st.balloons()

st.divider()
st.subheader("Current table sizes")
counts = table_counts()
st.dataframe(pd.DataFrame({"Table": [LABELS[k] for k in counts], "Rows": list(counts.values())}),
             hide_index=True)
