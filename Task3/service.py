"""Model loading, scoring, health score and rule-based threshold alerts."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:          # the pickled pipeline references the top-level module `pm_features`
    sys.path.insert(0, str(ROOT))

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "model" / "predictive_maintenance_model.joblib"))
WARNING_FRACTION = float(os.getenv("WARNING_FRACTION", "0.5"))   # warning threshold = fraction x alert threshold
APPROACH_MARGIN = 0.10                                           # "approaching a limit" band (10 %)

FIELD_TO_RAW = {
    "product_type": "Type", "air_temperature_k": "Air temperature [K]",
    "process_temperature_k": "Process temperature [K]", "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]", "tool_wear_min": "Tool wear [min]",
}
# Range of each input in the 10,000 training rows (AI4I 2020).
TRAIN_RANGES = {
    "air_temperature_k": (295.3, 304.5), "process_temperature_k": (305.7, 313.8),
    "rotational_speed_rpm": (1168.0, 2886.0), "torque_nm": (3.8, 76.6), "tool_wear_min": (0.0, 253.0),
}
# Failure-mode rules profiled and validated in Task 1 (HDF / PWF / OSF matched the labels exactly).
HDF_DT, HDF_RPM = 8.6, 1380.0
PWF_LOW_W, PWF_HIGH_W = 3500.0, 9000.0
OSF_LIMITS = {"L": 11000.0, "M": 12000.0, "H": 13000.0}
TWF_WEAR = 200.0
LEVEL = {"HEALTHY": 0, "WARNING": 1, "CRITICAL": 2}
LIMITATIONS = [
    "Detects current failure conditions only; it does not predict failure 48 h ahead (training data has no time axis).",
    "Trained on the synthetic AI4I 2020 dataset; real-world performance will differ.",
    "Rule alerts (HDF/PWF/OSF) reproduce the data-generating thresholds found in Task 1.",
]


def derived_features(r: dict) -> dict:
    rpm, torque = r["rotational_speed_rpm"], r["torque_nm"]
    return {
        "mech_power": torque * rpm,
        "power_w": torque * rpm * 2 * math.pi / 60,
        "temp_diff_k": r["process_temperature_k"] - r["air_temperature_k"],
        "wear_x_torque": r["tool_wear_min"] * torque,
    }


def _alert(code, severity, mode, message):
    return {"code": code, "severity": severity, "mode": mode, "message": message}


def rule_alerts(r: dict, d: dict) -> list[dict]:
    m, out = APPROACH_MARGIN, []
    dt, rpm, p, wx = d["temp_diff_k"], r["rotational_speed_rpm"], d["power_w"], d["wear_x_torque"]
    # Heat dissipation: small temperature gap AND low speed
    if dt < HDF_DT and rpm < HDF_RPM:
        out.append(_alert("HDF_CRITICAL", "critical", "HDF",
                          f"Heat-dissipation failure conditions: temp gap {dt:.1f} K < {HDF_DT} K and speed {rpm:.0f} rpm < {HDF_RPM:.0f} rpm."))
    elif dt < HDF_DT * (1 + m) and rpm < HDF_RPM * (1 + m):
        out.append(_alert("HDF_WARNING", "warning", "HDF",
                          f"Approaching heat-dissipation limits (temp gap {dt:.1f} K, speed {rpm:.0f} rpm)."))
    # Power: outside the 3.5-9 kW band
    if p < PWF_LOW_W or p > PWF_HIGH_W:
        out.append(_alert("PWF_CRITICAL", "critical", "PWF",
                          f"Power {p:.0f} W outside the safe band {PWF_LOW_W:.0f}-{PWF_HIGH_W:.0f} W."))
    elif p < PWF_LOW_W * (1 + m) or p > PWF_HIGH_W * (1 - m):
        out.append(_alert("PWF_WARNING", "warning", "PWF",
                          f"Power {p:.0f} W is close to the limits of the safe band ({PWF_LOW_W:.0f}-{PWF_HIGH_W:.0f} W)."))
    # Overstrain: wear x torque above the per-type limit
    lim = OSF_LIMITS[r["product_type"]]
    if wx > lim:
        out.append(_alert("OSF_CRITICAL", "critical", "OSF",
                          f"Overstrain: wear x torque {wx:.0f} exceeds the type-{r['product_type']} limit {lim:.0f} min*Nm."))
    elif wx > lim * (1 - m):
        out.append(_alert("OSF_WARNING", "warning", "OSF",
                          f"Wear x torque {wx:.0f} is within 10% of the type-{r['product_type']} limit {lim:.0f}."))
    # Tool wear: stochastic failure zone from ~200 min
    w = r["tool_wear_min"]
    if w >= TWF_WEAR * (1 - m):
        out.append(_alert("TWF_WARNING", "warning", "TWF",
                          f"Tool wear {w:.0f} min is in/near the tool-wear failure zone (>= {TWF_WEAR:.0f} min): plan a tool change."))
    return out


def ood_warnings(r: dict) -> list[str]:
    out = []
    for f, (lo, hi) in TRAIN_RANGES.items():
        if not lo <= r[f] <= hi:
            out.append(f"{f}={r[f]} is outside the training range [{lo}, {hi}]; the prediction may be unreliable.")
    return out


class ModelService:
    def __init__(self, path: Path = MODEL_PATH):
        art = joblib.load(path)
        self.pipeline = art["pipeline"]
        # Single-row requests are faster with a single-threaded forest (no joblib dispatch overhead).
        clf = self.pipeline.named_steps["clf"]
        if hasattr(clf, "n_jobs"):
            clf.set_params(n_jobs=1)
        self.threshold = float(art["threshold"])
        self.warning_threshold = self.threshold * WARNING_FRACTION
        self.raw_columns = list(art["raw_columns"])
        self.name = art["model_name"]
        self.meta = {k: v for k, v in art.items() if k != "pipeline"}

    def _status_from_proba(self, p: float) -> str:
        return "CRITICAL" if p >= self.threshold else "WARNING" if p >= self.warning_threshold else "HEALTHY"

    def predict(self, readings: list[dict]) -> list[dict]:
        df = pd.DataFrame({raw: [r[f] for r in readings] for f, raw in FIELD_TO_RAW.items()})[self.raw_columns]
        proba = self.pipeline.predict_proba(df)[:, 1]
        results = []
        for r, p in zip(readings, proba):
            p = float(p)
            d = derived_features(r)
            alerts = rule_alerts(r, d)
            model_status = self._status_from_proba(p)
            level = max([LEVEL[model_status]] + [2 if a["severity"] == "critical" else 1 for a in alerts])
            results.append({
                "failure_probability": round(p, 4),
                "failure_predicted": p >= self.threshold,
                "health_score": round(100 * (1 - p), 1),
                "status": {v: k for k, v in LEVEL.items()}[level],
                "model_status": model_status,
                "threshold": round(self.threshold, 4),
                "warning_threshold": round(self.warning_threshold, 4),
                "alerts": alerts,
                "derived": {k: round(v, 3) for k, v in d.items()},
                "warnings": ood_warnings(r),
                "model_name": self.name,
            })
        return results

    def info(self) -> dict:
        return {
            "model_name": self.name, "threshold": round(self.threshold, 4),
            "warning_threshold": round(self.warning_threshold, 4),
            "metrics": self.meta["metrics"], "best_params": self.meta["best_params"],
            "feature_names": self.meta["feature_names"], "versions": self.meta["versions"],
            "created_utc": self.meta["created_utc"],
            "training_ranges": {k: list(v) for k, v in TRAIN_RANGES.items()},
            "limitations": LIMITATIONS,
        }
