"""API tests. Run from the project root:  pytest -q"""
import json
import pathlib
import sys

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from api.main import app                    # noqa: E402
from api.service import FIELD_TO_RAW        # noqa: E402

OK = {"product_type": "L", "air_temperature_k": 298.1, "process_temperature_k": 308.6,
      "rotational_speed_rpm": 1551, "torque_nm": 42.8, "tool_wear_min": 0}
FAULT = {"product_type": "L", "air_temperature_k": 298.4, "process_temperature_k": 308.2,
         "rotational_speed_rpm": 1282, "torque_nm": 60.7, "tool_wear_min": 216}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:              # runs the lifespan (loads the model)
        yield c


def test_health_and_info(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"] is True
    info = client.get("/model/info").json()
    assert info["threshold"] > info["warning_threshold"] > 0
    assert any("48 h" in s for s in info["limitations"])


def test_predict_healthy(client):
    r = client.post("/predict", json=OK)
    assert r.status_code == 200
    b = r.json()
    assert b["status"] == "HEALTHY" and b["failure_predicted"] is False
    assert b["health_score"] > 90 and b["alerts"] == [] and b["warnings"] == []
    assert b["health_score"] == pytest.approx(100 * (1 - b["failure_probability"]), abs=0.1)
    assert b["derived"]["mech_power"] == pytest.approx(42.8 * 1551, rel=1e-6)
    assert "x-process-time-ms" in r.headers


def test_predict_failure(client):
    b = client.post("/predict", json=FAULT).json()
    assert b["failure_predicted"] is True and b["status"] == "CRITICAL"
    assert any(a["code"] == "OSF_CRITICAL" for a in b["alerts"])      # 216 x 60.7 = 13111 > 11000 (type L)


def test_rule_alerts_heat_dissipation_and_power(client):
    hdf = dict(OK, air_temperature_k=301.5, process_temperature_k=309.8, rotational_speed_rpm=1300, torque_nm=45)
    assert any(a["code"] == "HDF_CRITICAL" for a in client.post("/predict", json=hdf).json()["alerts"])
    pwf = dict(OK, rotational_speed_rpm=2800, torque_nm=8)             # ~2.3 kW  < 3.5 kW
    b = client.post("/predict", json=pwf).json()
    assert any(a["code"] == "PWF_CRITICAL" for a in b["alerts"]) and b["status"] == "CRITICAL"


def test_out_of_range_warning(client):
    b = client.post("/predict", json=dict(OK, rotational_speed_rpm=5000)).json()
    assert any("training range" in w for w in b["warnings"])


@pytest.mark.parametrize("bad", [
    {k: v for k, v in OK.items() if k != "torque_nm"},               # missing field
    dict(OK, rotational_speed_rpm=-5),                                # negative
    dict(OK, rotational_speed_rpm=0),                                 # zero rpm
    dict(OK, product_type="X"),                                       # bad enum
    dict(OK, torque_nm="abc"),                                        # wrong type
    dict(OK, tool_wear_min=5000),                                     # absurd
    dict(OK, extra_field=1),                                          # unknown field
])
def test_validation_errors(client, bad):
    r = client.post("/predict", json=bad)
    assert r.status_code == 422 and "detail" in r.json()


def test_nan_rejected(client):
    body = json.dumps(OK).replace('"torque_nm": 42.8', '"torque_nm": NaN')
    r = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json={"readings": [OK, FAULT, OK]})
    assert r.status_code == 200 and r.json()["count"] == 3
    assert [p["failure_predicted"] for p in r.json()["predictions"]] == [False, True, False]
    assert client.post("/predict/batch", json={"readings": []}).status_code == 422
    assert client.post("/predict/batch", json={"readings": [OK] * 1001}).status_code == 422


def test_api_matches_artifact_on_real_rows(client):
    art = joblib.load(ROOT / "model" / "predictive_maintenance_model.joblib")
    paths = [p for p in (ROOT / "ai4i2020.csv", ROOT.parent / "task2" / "ai4i2020.csv") if p.exists()]
    if not paths:
        pytest.skip("ai4i2020.csv not found (put it in the project root to run this test)")
    csv = pd.read_csv(paths[0]).sample(200, random_state=0)
    rev = {v: k for k, v in FIELD_TO_RAW.items()}
    payload = csv[list(rev)].rename(columns=rev).to_dict("records")
    api = client.post("/predict/batch", json={"readings": payload}).json()["predictions"]
    direct = art["pipeline"].predict_proba(csv[art["raw_columns"]])[:, 1]
    for a, d in zip(api, direct):
        assert a["failure_probability"] == pytest.approx(d, abs=1e-4)


def test_swagger_available(client):
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    assert {"/predict", "/predict/batch", "/health", "/model/info"} <= set(spec["paths"])
    assert spec["components"]["schemas"]["SensorReading"]["examples"]
