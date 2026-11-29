# Predictive Maintenance API & Health Dashboard (Datheon - Task 3)

FastAPI service wrapping the Task 2 model (tuned Random Forest + SMOTE) and a Streamlit health-monitoring dashboard.

```
task3/
  api/            main.py (FastAPI app) · schemas.py (Pydantic models) · service.py (model, health score, alerts)
  dashboard/      streamlit_app.py
  model/          predictive_maintenance_model.joblib · model_card.json   (from Task 2)
  pm_features.py  feature engineering used by the pickled pipeline (must stay importable)
  tests/          test_api.py · test_dashboard.py          benchmark.py   Dockerfile · docker-compose.yml
```

## Quick start
```bash
pip install -r requirements.txt
uvicorn api.main:app --port 8000 --workers 2          # API  -> http://localhost:8000/docs (Swagger) · /redoc
streamlit run dashboard/streamlit_app.py              # UI   -> http://localhost:8501   (API_URL env var or sidebar sets the API address)
```
Or: `docker compose up --build` (API on :8000, dashboard on :8501).

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | Score one reading -> failure probability, **health score**, status, threshold alerts |
| POST | `/predict/batch` | Score 1-1000 readings in one vectorised call (highest throughput) |
| GET | `/health` | Liveness / readiness |
| GET | `/model/info` | Model metadata, metrics, training ranges, limitations |

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "product_type": "L", "air_temperature_k": 298.4, "process_temperature_k": 308.2,
  "rotational_speed_rpm": 1282, "torque_nm": 60.7, "tool_wear_min": 216 }'
```

**Validation (Pydantic):** `product_type` in {L, M, H}; all sensor fields required, numeric, finite and within physical bounds
(e.g. rpm in (0, 10000], torque 0-500 Nm, wear 0-1000 min); unknown fields are rejected. Invalid payloads return HTTP 422 with
`loc` / `msg` / `type` only (input values are not echoed back). Inputs that are valid but outside the training range are accepted and
flagged in the response `warnings`, because tree models extrapolate poorly.

## Health score, status and alerts
- **Health score** = `100 x (1 - failure probability)`.
- **Model status:** CRITICAL when probability >= the alert threshold (0.553, chosen in Task 2 from out-of-fold data); WARNING when >= half of it
  (`WARNING_FRACTION=0.5`, a design choice, adjustable by env var); otherwise HEALTHY.
- **Rule alerts** (thresholds validated in Task 1): HDF (temp gap < 8.6 K and speed < 1380 rpm), PWF (power < 3.5 kW or > 9 kW),
  OSF (wear x torque above 11,000 / 12,000 / 13,000 for type L / M / H) -> *critical*; within 10 % of those limits -> *warning*;
  TWF: tool wear >= 180 min -> *warning* (tool-wear failures are stochastic, so there is no exact rule).
- **Overall status** = the worst of the model status and the alerts.

## Dashboard
Sidebar sliders for all six sensor inputs, five one-click scenarios (healthy, heat dissipation, power overload, overstrain, worn tool),
and two modes: **Manual** (every slider change re-scores) and **Live simulation** (sliders are the baseline; Gaussian noise and steadily
growing tool wear are added each tick, the page refreshes itself every N seconds, and health-score / sensor history charts accumulate).
The gauge shows the health score with the alert threshold marked.

## Performance (measured in a 1-vCPU sandbox - rerun `python benchmark.py` on your hardware)
- Single reading: ~14 ms model time (200-tree forest + feature engineering), ~20-30 ms end-to-end; about 45 requests/s per worker on 1 vCPU.
- `/predict/batch` with 1000 readings: ~50 ms (~20,000 readings/s).
- The model is loaded once per worker, the forest runs single-threaded, endpoints run in the thread pool. Scale single-row traffic with
  more workers (`--workers N`) and use the batch endpoint for bulk scoring.

## Tests
`pip install -r requirements-dev.txt && pytest -q` -> 25 tests: validation (missing/negative/zero/NaN/unknown/oversized payloads), predictions,
rule alerts, API-vs-artifact agreement on 200 real rows, Swagger availability, and the dashboard (scenarios, sliders, live-history, API-down) via
Streamlit's headless AppTest against a real server.

## Limitations
- Detects **current** failure conditions; it does **not** predict failure 48 h ahead (the training data has no time axis).
- Trained on the synthetic AI4I 2020 dataset; real-world performance will be lower.
- The Dockerfile and docker-compose.yml have not been built or run in the development environment.
- No authentication or rate limiting: add an API gateway or auth before exposing the service publicly.
