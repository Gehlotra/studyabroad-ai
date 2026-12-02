"""
Requirement #7 - What do students look at together?

A "basket" = one SESSION_NUM (everything a student viewed/saved in one visit).
We run Apriori + association rules (mlxtend) at two levels:
  - COUNTRY  (like a product category)
  - FIELD    (like a commodity)
and also find the program pairs most often saved together.

support    = share of sessions containing both items
confidence = P(B in session | A in session)
lift       = confidence / P(B)   (>1 means they go together more than chance)

Run:  python analysis/basket_analysis.py
"""
from itertools import combinations
from collections import Counter

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

from style import BLUE, OUT, TEXT, load, plt

students, programs, inter = load()
df = inter.merge(programs, on="PROGRAM_ID", how="left")


def rules_for(level, min_support):
    basket = (df.groupby(["SESSION_NUM", level]).size().unstack(fill_value=0) > 0)
    freq = apriori(basket, min_support=min_support, use_colnames=True)
    rules = association_rules(freq, metric="lift", min_threshold=1.0)
    rules = rules[(rules["antecedents"].apply(len) == 1) & (rules["consequents"].apply(len) == 1)].copy()
    rules["ANTECEDENT"] = rules["antecedents"].apply(lambda s: next(iter(s)))
    rules["CONSEQUENT"] = rules["consequents"].apply(lambda s: next(iter(s)))
    rules["LEVEL"] = level
    rules = rules.rename(columns={"support": "SUPPORT", "confidence": "CONFIDENCE", "lift": "LIFT"})
    rules = rules[["LEVEL", "ANTECEDENT", "CONSEQUENT", "SUPPORT", "CONFIDENCE", "LIFT"]].round(3)
    return rules.sort_values("LIFT", ascending=False), basket


country_rules, country_basket = rules_for("COUNTRY", 0.02)
field_rules, _ = rules_for("FIELD", 0.02)

top_country = country_rules.head(15)
top_field = field_rules.head(15)
pd.concat([top_country, top_field]).to_csv(OUT / "basket_rules.csv", index=False)
print("Top country rules:\n", top_country.head(10).to_string(index=False))
print("\nTop field rules:\n", top_field.head(8).to_string(index=False))

# program pairs saved in the same session, i.e. "students who saved X also saved Y"
saves = df[df["ACTION"] == "Save"].groupby("SESSION_NUM")["PROGRAM_ID"].apply(lambda s: sorted(set(s)))
pair_counts = Counter(p for progs in saves for p in combinations(progs, 2))
name = programs.set_index("PROGRAM_ID").apply(lambda r: f"#{r.name} {r.UNIVERSITY} ({r.FIELD}, {r.PROGRAM_TYPE})", axis=1)
pairs = pd.DataFrame([{"PROGRAM_A": a, "PROGRAM_B": b, "PROGRAM_A_NAME": name[a], "PROGRAM_B_NAME": name[b],
                       "TIMES_SAVED_TOGETHER": c} for (a, b), c in pair_counts.most_common(20)])
pairs.to_csv(OUT / "basket_program_pairs.csv", index=False)
print("\nTop saved-together program pairs:\n", pairs.head(5)[["PROGRAM_A_NAME", "PROGRAM_B_NAME", "TIMES_SAVED_TOGETHER"]].to_string(index=False))

# --- Chart 1: country co-occurrence heatmap (lift)
top_c = country_basket.sum().sort_values(ascending=False).head(12).index
b = country_basket[top_c].astype(int)
p_single = b.mean()
co = (b.T @ b) / len(b)
lift = co / pd.DataFrame([[pi * pj for pj in p_single] for pi in p_single], index=top_c, columns=top_c)
for c in top_c:
    lift.loc[c, c] = float("nan")
fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(lift.values, cmap="Blues", vmin=0)
ax.set_xticks(range(len(top_c)), top_c, rotation=45, ha="right")
ax.set_yticks(range(len(top_c)), top_c)
for i in range(len(top_c)):
    for j in range(len(top_c)):
        v = lift.values[i, j]
        if pd.notna(v):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if v > lift.max().max() * 0.6 else TEXT)
ax.grid(False)
ax.set_title("Students browse countries in clusters (lift, top 12 countries)")
fig.colorbar(im, ax=ax, shrink=0.75, label="Lift (1 = chance)")
fig.savefig(OUT / "basket_country_heatmap.png")

# --- Chart 2: top 10 country rules by lift
t = top_country.drop_duplicates(subset=["LIFT", "SUPPORT"]).head(10).iloc[::-1]
labels = [f"{a} & {c}" for a, c in zip(t["ANTECEDENT"], t["CONSEQUENT"])]
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh(labels, t["LIFT"], color=BLUE, height=0.6)
for yv, (lv, cf) in enumerate(zip(t["LIFT"], t["CONFIDENCE"])):
    ax.text(lv + 0.05, yv, f"lift {lv:.1f} | conf {cf:.0%}", va="center", fontsize=8, color=TEXT)
ax.set_title("Strongest country pairs viewed in the same session")
ax.set_xlabel("Lift")
ax.set_xlim(0, t["LIFT"].max() * 1.35)
ax.grid(axis="y", visible=False)
fig.savefig(OUT / "basket_top_rules.png")
