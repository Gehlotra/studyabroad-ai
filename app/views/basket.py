from pathlib import Path

import pandas as pd
import streamlit as st

OUT = Path(__file__).resolve().parents[2] / "outputs"

st.title("Basket analysis")
st.caption("What do students look at together? A 'basket' is one session: every program a student viewed or saved in "
           "one visit. Method: Apriori + association rules (mlxtend), run by country and by field.")

rules = pd.read_csv(OUT / "basket_rules.csv")
pairs = pd.read_csv(OUT / "basket_program_pairs.csv")
country = rules[rules["LEVEL"] == "COUNTRY"]
field = rules[rules["LEVEL"] == "FIELD"]

st.subheader("Try it: 'Students who viewed this country also viewed...'")
choice = st.selectbox("Pick a country", sorted(country["ANTECEDENT"].unique()))
rec = country[country["ANTECEDENT"] == choice].sort_values("LIFT", ascending=False)
for r in rec.itertuples():
    st.write(f"- **{r.CONSEQUENT}**: in {r.CONFIDENCE:.0%} of sessions with {choice} (lift {r.LIFT:.1f})")

c1, c2 = st.columns(2)
c1.image(str(OUT / "basket_top_rules.png"), width="stretch")
c2.image(str(OUT / "basket_country_heatmap.png"), width="stretch")

st.subheader("Top country rules")
st.caption("support = share of sessions with both · confidence = chance of the second given the first · lift > 1 = more often together than by chance")
st.dataframe(country, hide_index=True, width="stretch")

st.subheader("Programs most often saved together")
st.dataframe(pairs[["PROGRAM_A_NAME", "PROGRAM_B_NAME", "TIMES_SAVED_TOGETHER"]].head(10), hide_index=True, width="stretch")

st.subheader("Top field rules")
st.dataframe(field, hide_index=True, width="stretch")

st.subheader("Findings and how to use them")
st.markdown(
    """
- **Students shop by region, not by country.** The strongest pairs are neighbours: Sweden–Denmark, Australia–New Zealand,
  Japan/South Korea–Singapore, Spain–Mexico, UK–Ireland. They often share a language or a region.
- **Fields barely mix** (lift close to 1): students stay inside their major and compare destinations.
- **Recommendations:** on each program page, show "Students who viewed this also viewed" using the rules above,
  and suggest programs in the same field from the paired countries.
- **Comparison bundles:** pre-built comparisons such as "Nordic engineering" or "Spanish-speaking semester" save students
  time, because these are the sets they already build by hand.
- **Partnerships and marketing:** pair destinations in emails and info sessions (e.g. one Oceania session covering
  Australia and New Zealand).
"""
)
