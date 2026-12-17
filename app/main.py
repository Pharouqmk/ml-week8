"""FastAPI service: estimates the actual duration (minutes) of a soda-bottling batch BEFORE it starts.

Run from the project root:   uvicorn app.main:app --reload       Interactive docs: http://127.0.0.1:8000/docs
Train first (creates models/):   python src/train.py --reset

Educational proof of concept trained on 38 batches. Not validated for production use; do not use it to judge individual operators.
All validation and feature building lives in src/predictor.py (the same formulas as training); this file only wraps it in HTTP.
"""
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predictor import predict_from_request   # noqa: E402

MODEL_PATH, CARD_PATH = ROOT / "models" / "duration_model.joblib", ROOT / "models" / "model_card.json"
state: dict = {}


class BatchRequest(BaseModel):
    """Planning information known before the batch starts. Which fields are required depends on the deployed model (see GET /model-info)."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "product": "CO-600", "operator": "Dee", "planned_start_time": "09:30", "production_date": "2024-09-02"}})

    product: Optional[str] = Field(None, description="Product ID, e.g. 'CO-600' (see GET /model-info for the list)")
    operator: Optional[str] = Field(None, description="Operator name, e.g. 'Dee'")
    planned_start_time: Optional[str] = Field(None, description="Planned start, 24-hour HH:MM, e.g. '14:30'")
    production_date: Optional[str] = Field(None, description="Production date, YYYY-MM-DD")


class Prediction(BaseModel):
    predicted_duration_minutes: float
    likely_range_minutes: list[float]
    min_batch_time_minutes: float
    predicted_excess_minutes: float
    predicted_efficiency_pct: float
    inputs_used: list[str]
    inputs_accepted_but_not_used: list[str]
    model_name: str
    model_version: str
    warnings: list[str] = []
    disclaimer: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists() and CARD_PATH.exists():
        state["model"], state["card"] = joblib.load(MODEL_PATH), json.loads(CARD_PATH.read_text())
    yield
    state.clear()


app = FastAPI(title="Batch duration estimator (proof of concept)", version="1.0.0", lifespan=lifespan,
              description="Estimates how long a soda-bottling batch will take from planning information. Educational proof of concept built on 38 batches; not for production use.")


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body") or "request", "problem": e["msg"].replace("Value error, ", "")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "Invalid input - no prediction was made", "details": details})


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok" if "model" in state else "model not loaded", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    if "card" not in state:
        raise HTTPException(status_code=503, detail="Model is not loaded. Run: python src/train.py")
    c = state["card"]
    return {k: c[k] for k in ("model_name", "version", "family", "task", "target", "features", "request_fields_required", "request_fields_optional", "allowed_products",
                              "allowed_operators", "interval", "validation", "training", "limitations", "disclaimer", "created_utc")}


@app.post("/predict", response_model=Prediction)
def predict(r: BatchRequest):
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model is not loaded. Run: python src/train.py")
    resp, errors = predict_from_request(state["model"], state["card"], r.model_dump())
    if errors:
        return JSONResponse(status_code=422, content={"error": "Invalid input - no prediction was made", "details": errors})
    return resp
