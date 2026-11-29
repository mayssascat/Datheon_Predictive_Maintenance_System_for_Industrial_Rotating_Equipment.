"""Predictive-maintenance REST API.

Run:  uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 2
Docs: http://localhost:8000/docs (Swagger UI) and /redoc
"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .schemas import (BatchRequest, BatchResponse, HealthResponse, ModelInfo, PredictionResponse,
                      SensorReading, MAX_BATCH)
from .service import ModelService

log = logging.getLogger("pm-api")
STATE: dict = {"service": None, "started": time.time()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["service"] = ModelService()       # model is loaded ONCE per worker process
    STATE["started"] = time.time()
    log.info("Model loaded: %s", STATE["service"].name)
    yield
    STATE["service"] = None


def get_service() -> ModelService:
    svc = STATE["service"]
    if svc is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return svc


DESCRIPTION = """
Machine-failure detection for industrial rotating equipment (Datheon internship, Task 3).

* **POST /predict** - score one sensor reading: failure probability, **health score (0-100)**, status and threshold alerts.
* **POST /predict/batch** - score up to %d readings in one vectorised call (best throughput).
* **GET /health** - liveness / readiness. **GET /model/info** - model metadata, metrics and limitations.

**Health score** = 100 x (1 - failure probability). **Status** is the worst of the model status
(CRITICAL at/above the alert threshold, WARNING at/above half of it) and the rule-based alerts (HDF / PWF / OSF / TWF).

> The model detects *current* failure conditions; it does **not** forecast failures 48 h ahead.
""" % MAX_BATCH

app = FastAPI(
    title="Predictive Maintenance API", version="1.0.0", description=DESCRIPTION, lifespan=lifespan,
    openapi_tags=[{"name": "prediction", "description": "Failure prediction and health scoring"},
                  {"name": "service", "description": "Health check and model metadata"}],
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # Return only location / message / type. The default handler echoes the offending input, which breaks
    # JSON serialisation for values such as NaN (-> HTTP 500) and would reflect arbitrary client data.
    errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t) * 1000:.2f}"
    return response


# NOTE: plain `def` endpoints run in FastAPI's thread pool, so CPU-bound scoring never blocks the event loop.
@app.post("/predict", response_model=PredictionResponse, tags=["prediction"], summary="Score one sensor reading")
def predict(reading: SensorReading, svc: ModelService = Depends(get_service)):
    return svc.predict([reading.model_dump()])[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"], summary="Score many readings at once")
def predict_batch(batch: BatchRequest, svc: ModelService = Depends(get_service)):
    preds = svc.predict([r.model_dump() for r in batch.readings])
    return {"count": len(preds), "predictions": preds}


@app.get("/health", response_model=HealthResponse, tags=["service"], summary="Liveness / readiness")
def health(svc: ModelService = Depends(get_service)):
    return {"status": "ok", "model_loaded": True, "model_name": svc.name,
            "uptime_s": round(time.time() - STATE["started"], 1)}


@app.get("/model/info", response_model=ModelInfo, tags=["service"], summary="Model metadata and limitations")
def model_info(svc: ModelService = Depends(get_service)):
    return svc.info()
