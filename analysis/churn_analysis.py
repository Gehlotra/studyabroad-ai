"""
Requirement #8 - Which students may be disengaging?

Rules (simple and explainable):
  HIGH risk   = active in Aug-Oct, but no sessions at all in Nov-Dec
  MEDIUM risk = still active, but sessions per window fell by 50% or more
                (Nov-Dec average vs Aug-Oct average)
  LOW risk    = everyone else who has been active

Then a logistic regression checks which early behaviours predict HIGH risk.

Run:  python analysis/churn_analysis.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from style import BLUE, MUTED, ORANGE, OUT, TEXT, WINDOW_ORDER, YEAR, load, plt

students, programs, inter = load()
last_day = pd.Timestamp(f"{YEAR}-12-31")

# sessions per student per window
sess = (inter.groupby(["STUDENT_ID", "WINDOW"])["SESSION_NUM"].nunique()
        .unstack(fill_value=0).reindex(columns=WINDOW_ORDER, fill_value=0))
spend = (inter.groupby(["STUDENT_ID", "WINDOW"])["SPEND_USD"].sum()
         .unstack(fill_value=0).reindex(columns=WINDOW_ORDER, fill_value=0))

df = pd.DataFrame(index=sess.index)
df["EARLY_SESSIONS_AVG"] = sess[["Aug", "Sep", "Oct"]].mean(axis=1)
df["LATE_SESSIONS_AVG"] = sess[["Nov", "Dec"]].mean(axis=1)
df["TOTAL_SESSIONS"] = sess.sum(axis=1)
df["LAST_ACTIVE"] = inter.groupby("STUDENT_ID")["DATE"].max()
df["RECENCY_DAYS"] = (last_day - pd.to_datetime(df["LAST_ACTIVE"])).dt.days
# slope of sessions across the 5 windows (negative = slowing down)
x = np.arange(5)
df["SESSION_TREND"] = sess.apply(lambda r: np.polyfit(x, r.values, 1)[0], axis=1).round(3)
df["SPEND_TREND"] = spend.apply(lambda r: np.polyfit(x, r.values, 1)[0], axis=1).round(2)

early_active = df["EARLY_SESSIONS_AVG"] > 0
drop = 1 - df["LATE_SESSIONS_AVG"] / df["EARLY_SESSIONS_AVG"].replace(0, np.nan)
df["RISK_LEVEL"] = "Low"
df.loc[early_active & (drop >= 0.5), "RISK_LEVEL"] = "Medium"
df.loc[early_active & (df["LATE_SESSIONS_AVG"] == 0), "RISK_LEVEL"] = "High"

df = df.join(students.set_index("STUDENT_ID"))
out = df.reset_index()[["STUDENT_ID", "LAST_ACTIVE", "RECENCY_DAYS", "TOTAL_SESSIONS", "SESSION_TREND",
                        "SPEND_TREND", "RISK_LEVEL", "PREMIUM_MEMBER", "FIRST_GEN", "YEAR_IN_SCHOOL"]]
order = {"High": 0, "Medium": 1, "Low": 2}
out = out.sort_values(["RISK_LEVEL", "RECENCY_DAYS"], key=lambda c: c.map(order) if c.name == "RISK_LEVEL" else -c)
out.to_csv(OUT / "churn_at_risk.csv", index=False)

counts = df["RISK_LEVEL"].value_counts().reindex(["High", "Medium", "Low"])
print("Risk levels:\n", counts)

# --- Chart 1: active students per window
active = (sess > 0).sum()
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(WINDOW_ORDER, active.values, color=BLUE, linewidth=2, marker="o", markersize=7)
for xv, v in zip(WINDOW_ORDER, active.values):
    ax.text(xv, v + active.max() * 0.05, str(v), ha="center", color=TEXT, fontsize=9)
ax.set_title("Active students peak in October, then fall away")
ax.set_ylabel("Students with 1+ session")
ax.set_ylim(0, active.max() * 1.2)
ax.grid(axis="x", visible=False)
fig.savefig(OUT / "churn_active_by_window.png")

# --- Chart 2: high-risk share by segment
def share(col):
    g = df[early_active].groupby(col)["RISK_LEVEL"].apply(lambda r: (r == "High").mean() * 100)
    return g

seg = pd.concat({"Premium member": share("PREMIUM_MEMBER"), "First-gen": share("FIRST_GEN")})
labels = [f"{a}: {'Yes' if b == 'Y' else 'No'}" for a, b in seg.index]
fig, ax = plt.subplots(figsize=(6, 3.2))
colors = [ORANGE if a == "First-gen" and b == "Y" else BLUE for a, b in seg.index]
ax.barh(labels, seg.values, color=colors, height=0.55)
for yv, v in enumerate(seg.values):
    ax.text(v + 0.5, yv, f"{v:.0f}%", va="center", color=TEXT, fontsize=9)
ax.set_title("First-gen students drop off more often")
ax.set_xlabel("% of early-active students now at HIGH risk")
ax.grid(axis="y", visible=False)
fig.savefig(OUT / "churn_by_segment.png")

# --- Chart 3: correlation heatmap of behaviour columns
cols = ["EARLY_SESSIONS_AVG", "LATE_SESSIONS_AVG", "RECENCY_DAYS", "SESSION_TREND", "SPEND_TREND", "TOTAL_SESSIONS"]
corr = df[cols].corr()
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)), [c.replace("_", " ").title() for c in cols], rotation=40, ha="right")
ax.set_yticks(range(len(cols)), [c.replace("_", " ").title() for c in cols])
for i in range(len(cols)):
    for j in range(len(cols)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8, color=TEXT)
ax.grid(False)
ax.set_title("Recency moves opposite to recent activity")
fig.colorbar(im, ax=ax, shrink=0.8)
fig.savefig(OUT / "churn_correlation.png")

# --- Logistic regression: can Aug-Oct behaviour predict HIGH risk?
model_df = df[early_active].copy()
model_df["TARGET"] = (model_df["RISK_LEVEL"] == "High").astype(int)
model_df["OCT_SESSIONS"] = sess.loc[model_df.index, "Oct"]
model_df["SEP_TO_OCT_CHANGE"] = sess.loc[model_df.index, "Oct"] - sess.loc[model_df.index, "Sep"]
model_df["PREMIUM"] = (model_df["PREMIUM_MEMBER"] == "Y").astype(int)
model_df["FIRSTGEN"] = (model_df["FIRST_GEN"] == "Y").astype(int)
feats = ["EARLY_SESSIONS_AVG", "OCT_SESSIONS", "SEP_TO_OCT_CHANGE", "PREMIUM", "FIRSTGEN"]
logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
proba = cross_val_predict(logit, model_df[feats], model_df["TARGET"],
                          cv=StratifiedKFold(5, shuffle=True, random_state=11), method="predict_proba")[:, 1]
auc = roc_auc_score(model_df["TARGET"], proba)
logit.fit(model_df[feats], model_df["TARGET"])
coef = pd.Series(logit[-1].coef_[0], index=feats).round(3)
pd.DataFrame({"FEATURE": feats, "COEFFICIENT": coef.values}).to_csv(OUT / "churn_logit_coefficients.csv", index=False)
print(f"\nLogistic regression AUC (5-fold): {auc:.3f}")
print("Coefficients (standardized):\n", coef)
pd.DataFrame([{"METRIC": "AUC_5FOLD", "VALUE": round(auc, 3)}]).to_csv(OUT / "churn_model_metrics.csv", index=False)
print("\nShare high risk by segment:\n", seg.round(1))
