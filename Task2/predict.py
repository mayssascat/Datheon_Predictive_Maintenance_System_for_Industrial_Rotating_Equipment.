"""Score new machine readings with the saved Datheon predictive-maintenance model.

Usage:  python predict.py input.csv [output.csv]
The CSV must contain the original AI4I columns:
  Type, Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min]
Requires pm_features.py in the same folder and the same library versions listed in the artifact.
"""
import sys, joblib, pandas as pd
from pm_features import RAW_COLUMNS   # noqa: F401  (also makes the pickled FeatureEngineer importable)

art = joblib.load("predictive_maintenance_model.joblib")
df = pd.read_csv(sys.argv[1])
proba = art["pipeline"].predict_proba(df[art["raw_columns"]])[:, 1]
df["failure_probability"] = proba
df["failure_alert"] = (proba >= art["threshold"]).astype(int)
out = sys.argv[2] if len(sys.argv) > 2 else "predictions.csv"
df.to_csv(out, index=False)
print(f"{int(df.failure_alert.sum())} alerts out of {len(df)} rows (threshold={art['threshold']:.3f}) -> {out}")
