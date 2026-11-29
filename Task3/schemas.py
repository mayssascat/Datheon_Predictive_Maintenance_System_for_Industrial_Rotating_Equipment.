"""Pydantic request / response models (these also drive the Swagger documentation)."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_BATCH = 1000

EXAMPLE_OK = {"product_type": "L", "air_temperature_k": 298.1, "process_temperature_k": 308.6,
              "rotational_speed_rpm": 1551, "torque_nm": 42.8, "tool_wear_min": 0}
EXAMPLE_FAULT = {"product_type": "L", "air_temperature_k": 298.4, "process_temperature_k": 308.2,
                 "rotational_speed_rpm": 1282, "torque_nm": 60.7, "tool_wear_min": 216}


class SensorReading(BaseModel):
    """One snapshot of a machine's sensors."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_OK, EXAMPLE_FAULT]})

    product_type: Literal["L", "M", "H"] = Field(
        ..., description="Product quality variant: L (low), M (medium) or H (high).")
    air_temperature_k: float = Field(..., ge=250, le=400, allow_inf_nan=False, description="Air temperature in kelvin.")
    process_temperature_k: float = Field(..., ge=250, le=450, allow_inf_nan=False, description="Process temperature in kelvin.")
    rotational_speed_rpm: float = Field(..., gt=0, le=10000, allow_inf_nan=False, description="Rotational speed in rpm (must be > 0).")
    torque_nm: float = Field(..., ge=0, le=500, allow_inf_nan=False, description="Torque in newton-metres.")
    tool_wear_min: float = Field(..., ge=0, le=1000, allow_inf_nan=False, description="Accumulated tool wear in minutes.")


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    readings: list[SensorReading] = Field(..., min_length=1, max_length=MAX_BATCH,
                                          description=f"Between 1 and {MAX_BATCH} readings.")


class Alert(BaseModel):
    code: str = Field(..., examples=["HDF_CRITICAL"])
    severity: Literal["warning", "critical"]
    mode: Literal["HDF", "PWF", "OSF", "TWF"] = Field(..., description="Failure mode the alert refers to.")
    message: str


class DerivedFeatures(BaseModel):
    mech_power: float = Field(..., description="torque x rpm (Nm*rpm), the model input feature.")
    power_w: float = Field(..., description="Mechanical power in watts = torque x rpm x 2*pi/60.")
    temp_diff_k: float = Field(..., description="Process minus air temperature (K).")
    wear_x_torque: float = Field(..., description="Tool wear x torque (min*Nm).")


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    failure_probability: float = Field(..., ge=0, le=1)
    failure_predicted: bool = Field(..., description="True when the probability reaches the alert threshold.")
    health_score: float = Field(..., ge=0, le=100, description="100 x (1 - failure probability).")
    status: Literal["HEALTHY", "WARNING", "CRITICAL"] = Field(
        ..., description="Worst of the model status and the rule-based alerts.")
    model_status: Literal["HEALTHY", "WARNING", "CRITICAL"]
    threshold: float = Field(..., description="Probability at or above which the model raises a failure alert.")
    warning_threshold: float = Field(..., description="Probability at or above which the model raises a warning.")
    alerts: list[Alert]
    derived: DerivedFeatures
    warnings: list[str] = Field(..., description="Data-quality warnings, e.g. inputs outside the training range.")
    model_name: str


class BatchResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: Literal["ok"]
    model_loaded: bool
    model_name: str
    uptime_s: float


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_name: str
    threshold: float
    warning_threshold: float
    metrics: dict
    best_params: dict
    feature_names: list[str]
    versions: dict
    created_utc: str
    training_ranges: dict
    limitations: list[str]
