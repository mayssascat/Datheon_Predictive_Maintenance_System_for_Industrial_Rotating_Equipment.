"""Task 1 - Sensor inspection, class imbalance, correlations, failure-mode profiling (AI4I 2020)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, recall_score, precision_score

PATH = "/mnt/user-data/uploads/ai4i2020.csv"
OUT = "/mnt/user-data/outputs/"
df = pd.read_csv(PATH)
df.columns = ["UDI","product_id","type","air_temp","proc_temp","rpm","torque","tool_wear",
              "failure","TWF","HDF","PWF","OSF","RNF"]
modes = ["TWF","HDF","PWF","OSF","RNF"]
sensors = ["air_temp","proc_temp","rpm","torque","tool_wear"]

# ---- 1. Data quality
print("shape", df.shape, "| missing", df.isna().sum().sum(), "| duplicates", df.duplicated().sum())
s = df[modes].sum(axis=1)
print("failures:", df.failure.sum(), f"({df.failure.mean():.2%})")
print("failure=1 with no mode flag:", ((df.failure==1)&(s==0)).sum())
print("failure=0 with a mode flag :", ((df.failure==0)&(s>0)).sum(), "(RNF rows)")
print("rows with >1 simultaneous mode:", (s>1).sum())

# ---- 2. Feature engineering (physics-based)
df["temp_diff"] = df.proc_temp - df.air_temp
df["power_W"] = df.torque * df.rpm * 2*np.pi/60
df["wear_x_torque"] = df.tool_wear * df.torque          # overstrain proxy
feats = sensors + ["temp_diff","power_W","wear_x_torque"]

# ---- 3. Correlations
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
sns.heatmap(df[feats+["failure"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax[0])
ax[0].set_title("Sensor / engineered feature correlation")
sns.heatmap(df[sensors+["temp_diff","power_W"]+modes].corr().loc[sensors+["temp_diff","power_W"], modes],
            annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax[1])
ax[1].set_title("Features vs failure modes")
plt.tight_layout(); plt.savefig(OUT+"fig1_correlations.png", dpi=130); plt.close()

# ---- 4. Class imbalance + failure-mode profile
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
df.failure.value_counts().plot.bar(ax=ax[0], color=["#4c72b0","#c44e52"]); ax[0].set_title("Machine failure (0/1)")
df[modes].sum().plot.bar(ax=ax[1], color="#dd8452"); ax[1].set_title("Failure modes (count)")
df.groupby("type").failure.mean().plot.bar(ax=ax[2]); ax[2].set_title("Failure rate by product type")
plt.tight_layout(); plt.savefig(OUT+"fig2_imbalance_modes.png", dpi=130); plt.close()

fig, axes = plt.subplots(2, 3, figsize=(17, 8))
for a, c in zip(axes.ravel(), ["rpm","torque","tool_wear","temp_diff","power_W","air_temp"]):
    sns.kdeplot(df[df.failure==0][c], ax=a, label="OK", fill=True, alpha=.3)
    sns.kdeplot(df[df.failure==1][c], ax=a, label="Failure", fill=True, alpha=.3, color="r")
    a.set_title(c); a.legend()
plt.tight_layout(); plt.savefig(OUT+"fig3_distributions.png", dpi=130); plt.close()

prof = {m: df[df[m]==1][feats].agg(["count","min","mean","max"]).round(1) for m in modes[:4]}
for m, p in prof.items(): print("\n", m); print(p)

# ---- 5. Imbalance handling: baseline vs class_weight vs SMOTE (stratified, leakage-free)
X, y = df[feats + ["type"]].copy(), df.failure
X = pd.get_dummies(X, columns=["type"], drop_first=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
def report(name, model, Xa=Xtr, ya=ytr):
    model.fit(Xa, ya); p = model.predict_proba(Xte)[:,1]; pred = (p>=.5).astype(int)
    print(f"{name:22s} PR-AUC={average_precision_score(yte,p):.3f} "
          f"P={precision_score(yte,pred):.2f} R={recall_score(yte,pred):.2f} F1={f1_score(yte,pred):.2f}")
print("\nBaseline accuracy if always predicting 'no failure':", round(1-yte.mean(),4))
report("RF plain", RandomForestClassifier(300, random_state=0, n_jobs=-1))
report("RF class_weight", RandomForestClassifier(300, class_weight="balanced_subsample", random_state=0, n_jobs=-1))
try:
    from imblearn.over_sampling import SMOTE
    Xs, ys = SMOTE(random_state=0).fit_resample(Xtr, ytr)      # resample TRAIN only
    report("RF + SMOTE", RandomForestClassifier(300, random_state=0, n_jobs=-1), Xs, ys)
except ImportError:
    print("imbalanced-learn not installed -> pip install imbalanced-learn to test SMOTE")
