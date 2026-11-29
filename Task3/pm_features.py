"""Feature engineering for the Datheon predictive-maintenance pipeline (Task 2).

Input : DataFrame with the ORIGINAL AI4I 2020 column names
        ['Type', 'Air temperature [K]', 'Process temperature [K]',
         'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
Output: numeric DataFrame with raw + engineered features (no identifiers, no failure-mode flags).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_COLUMNS = ["Type", "Air temperature [K]", "Process temperature [K]",
               "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
TYPE_MAP = {"L": 0, "M": 1, "H": 2}          # product quality variant (ordinal)
FEATURE_NAMES = ["type_ord", "air_temp", "proc_temp", "rpm", "torque", "tool_wear",
                 "mech_power", "temp_diff", "heat_dissipation_idx", "wear_x_torque"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless transformer (nothing is learned from the data, so it cannot leak)."""

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X):
        missing = [c for c in RAW_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        unknown = set(X["Type"].unique()) - set(TYPE_MAP)
        if unknown:
            raise ValueError(f"Unknown product Type values: {sorted(unknown)}")
        out = pd.DataFrame(index=X.index)
        out["type_ord"] = X["Type"].map(TYPE_MAP).astype(float)
        out["air_temp"] = X["Air temperature [K]"].astype(float)
        out["proc_temp"] = X["Process temperature [K]"].astype(float)
        out["rpm"] = X["Rotational speed [rpm]"].astype(float)
        out["torque"] = X["Torque [Nm]"].astype(float)
        out["tool_wear"] = X["Tool wear [min]"].astype(float)
        # Mechanical rotational power as specified in the task: torque * rpm  (units: Nm*rpm).
        # Watts = torque * rpm * 2*pi/60  (a constant factor, so tree models are unaffected).
        out["mech_power"] = out["torque"] * out["rpm"]
        # Thermal dissipation: process-minus-air temperature gap (small gap = poor heat removal).
        out["temp_diff"] = out["proc_temp"] - out["air_temp"]
        # Heuristic interaction: low gap AND low speed (heat-dissipation failure zone) -> small values.
        out["heat_dissipation_idx"] = out["temp_diff"] * out["rpm"]
        # Overstrain proxy: accumulated wear under load.
        out["wear_x_torque"] = out["tool_wear"] * out["torque"]
        return out[FEATURE_NAMES]

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES)
