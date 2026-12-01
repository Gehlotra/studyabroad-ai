"""
Requirement #1 - Customer (Student) Lifetime Value.

CLV for our platform = money a student spends through the platform
(application fees + booking deposits = SPEND_USD).

Idea: use what a student did in Aug-Oct (plus who they are) to predict
how much they will spend in Nov-Dec. Students with the highest predicted
value are the ones likely to bring the most long-term revenue.

We compare all three models from the write-up with 5-fold cross-validation, then keep
Random Forest.

Run:  python analysis/clv_model.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

from style import BLUE, MUTED, OUT, TEXT, load, plt

students, programs, inter = load()
inter = inter.merge(programs[["PROGRAM_ID", "EST_COST_USD"]], on="PROGRAM_ID", how="left")

early = inter[inter["WINDOW"].isin(["Aug", "Sep", "Oct"])]
late = inter[inter["WINDOW"].isin(["Nov", "Dec"])]

feat = early.groupby("STUDENT_ID").agg(
    SESSIONS=("SESSION_NUM", "nunique"),
    VIEWS=("ACTION", lambda a: (a == "View").sum()),
    SAVES=("ACTION", lambda a: (a == "Save").sum()),
    APPLIES=("ACTION", lambda a: (a == "Apply").sum()),
    EARLY_SPEND=("SPEND_USD", "sum"),
    MINUTES=("MINUTES_SPENT", "sum"),
    AVG_COST_VIEWED=("EST_COST_USD", "mean"),
    WINDOWS_ACTIVE=("WINDOW", "nunique"),
)
target = late.groupby("STUDENT_ID")["SPEND_USD"].sum().rename("FUTURE_SPEND")

df = students.set_index("STUDENT_ID").join(feat).join(target)
num_cols = list(feat.columns)
df[num_cols] = df[num_cols].fillna(0)
df["FUTURE_SPEND"] = df["FUTURE_SPEND"].fillna(0)

cat_cols = ["YEAR_IN_SCHOOL", "BUDGET_RANGE", "FIRST_GEN", "PREMIUM_MEMBER", "GPA_RANGE"]
X = pd.get_dummies(df[num_cols + cat_cols], columns=cat_cols, drop_first=True).astype(float)
y = df["FUTURE_SPEND"]

# 5-fold cross-validation: every student is used for testing once,
# which is fairer than one 80/20 split on only 400 students
cv = KFold(n_splits=5, shuffle=True, random_state=11)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=10, max_features=0.5, random_state=11),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=11),
}
rows = []
for name, m in models.items():
    pred = cross_val_predict(m, X, y, cv=cv)
    rows.append({"MODEL": name, "R2": round(r2_score(y, pred), 3), "MAE_USD": round(mean_absolute_error(y, pred), 2)})
comparison = pd.DataFrame(rows)
comparison.to_csv(OUT / "clv_model_comparison.csv", index=False)
print(comparison.to_string(index=False))

# Final model: Random Forest, refit on all students
rf = models["Random Forest"]
rf.fit(X, y)
df["PREDICTED_CLV"] = rf.predict(X).round(2)
# "lifetime" value so far = everything spent Aug-Dec
df["ACTUAL_CLV"] = (df["EARLY_SPEND"] + df["FUTURE_SPEND"]).round(2)
df["CLV_SEGMENT"] = pd.qcut(df["PREDICTED_CLV"].rank(method="first"), 3, labels=["Low", "Medium", "High"])

out = df.reset_index()[["STUDENT_ID", "PREDICTED_CLV", "ACTUAL_CLV", "CLV_SEGMENT",
                        "PREMIUM_MEMBER", "YEAR_IN_SCHOOL", "BUDGET_RANGE"]]
out.sort_values("PREDICTED_CLV", ascending=False).to_csv(OUT / "clv_predictions.csv", index=False)

imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True).tail(10)
imp.rename("IMPORTANCE").to_csv(OUT / "clv_feature_importance.csv")

fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
ax.set_title("Early applications, time spent and spend drive predicted CLV")
ax.set_xlabel("Random Forest feature importance")
ax.grid(axis="y", visible=False)
fig.savefig(OUT / "clv_feature_importance.png")

seg = df.groupby("CLV_SEGMENT", observed=True)["ACTUAL_CLV"].mean().reindex(["Low", "Medium", "High"])
fig, ax = plt.subplots(figsize=(5, 3.5))
bars = ax.bar(seg.index.astype(str), seg.values, color=BLUE, width=0.55)
for b, v in zip(bars, seg.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f"${v:,.0f}", ha="center", va="bottom", color=TEXT, fontsize=9)
ax.set_title("High predicted-CLV students really spend the most")
ax.set_ylabel("Average actual spend, Aug-Dec (USD)")
ax.grid(axis="x", visible=False)
fig.savefig(OUT / "clv_by_segment.png")

print("\nTop 10 students by predicted CLV")
print(out.sort_values("PREDICTED_CLV", ascending=False).head(10).to_string(index=False))
print("\nAvg actual CLV by segment:\n", seg.round(2))
