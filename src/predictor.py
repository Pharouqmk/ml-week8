"""Request validation, feature building and prediction. Pure Python + pandas (no FastAPI/Pydantic), so it is unit-testable anywhere.

The API (app/main.py) is a thin wrapper around predict_from_request(). The feature construction here uses the SAME
helper functions as training (src.data_prep) so there is no train/serve skew:
  min_batch_time <- product lookup | operator <- operator | start_hour <- planned_start_time | is_weekend <- production_date
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

REQUEST_FIELD_FOR_FEATURE = {"min_batch_time": "product", "operator": "operator", "start_hour": "planned_start_time", "is_weekend": "production_date"}
ALL_REQUEST_FIELDS = ["product", "operator", "planned_start_time", "production_date"]
DISCLAIMER = ("Educational proof of concept trained on 38 batches from one 6-day period (29 Aug - 3 Sep 2024). Not validated for production use. "
              "Use only as a rough planning estimate; do not use it to judge individual operators.")


def validate_request(payload: dict, card: dict) -> tuple[dict, list, list]:
    """Returns (clean values, errors, fields_ignored). errors is a list of {'field','problem'}; empty means valid.
    Fields the selected model needs are required; the other known fields are optional and, if given, are still validated."""
    errors, clean = [], {}
    if not isinstance(payload, dict):
        return {}, [{"field": "request", "problem": "body must be a JSON object"}], []
    allowed = set(ALL_REQUEST_FIELDS)
    for k in payload:
        if k not in allowed:
            errors.append({"field": k, "problem": f"unknown field; accepted fields are {', '.join(ALL_REQUEST_FIELDS)}"})
    required = list(card["request_fields_required"])
    for f in required:
        if payload.get(f) in (None, ""):
            errors.append({"field": f, "problem": "required by the current model and missing"})

    p = payload.get("product")
    if p not in (None, ""):
        if not isinstance(p, str):
            errors.append({"field": "product", "problem": "must be text, e.g. 'CO-600'"})
        elif p.strip().upper() not in card["allowed_products"]:
            errors.append({"field": "product", "problem": f"unknown product {p!r}; allowed: {', '.join(card['allowed_products'])}"})
        else:
            clean["product"] = p.strip().upper()

    o = payload.get("operator")
    if o not in (None, ""):
        match = {x.lower(): x for x in card["allowed_operators"]}.get(str(o).strip().lower()) if isinstance(o, str) else None
        if match is None:
            errors.append({"field": "operator", "problem": f"unknown operator {o!r}; allowed: {', '.join(card['allowed_operators'])}"})
        else:
            clean["operator"] = match

    t = payload.get("planned_start_time")
    if t not in (None, ""):
        try:
            if not isinstance(t, str):
                raise ValueError
            parsed = dt.datetime.strptime(t.strip(), "%H:%M").time()
            clean["planned_start_time"] = parsed
        except ValueError:
            errors.append({"field": "planned_start_time", "problem": f"{t!r} is not a valid 24-hour time; use HH:MM, e.g. '14:30'"})

    d = payload.get("production_date")
    if d not in (None, ""):
        try:
            if not isinstance(d, str):
                raise ValueError
            clean["production_date"] = dt.date.fromisoformat(d.strip())
        except ValueError:
            errors.append({"field": "production_date", "problem": f"{d!r} is not a valid date; use YYYY-MM-DD, e.g. '2024-09-02'"})

    ignored = [f for f in ALL_REQUEST_FIELDS if f in clean and f not in required]
    return clean, errors, ignored


def build_feature_row(clean: dict, card: dict) -> pd.DataFrame:
    """One-row frame with exactly the columns the model was trained on, in training order."""
    feats = card["features"]
    row = {}
    if "product" in clean:
        row["min_batch_time"] = float(card["allowed_products"][clean["product"]]["min_batch_time"])
    if "operator" in clean:
        row["operator"] = clean["operator"]
    if "planned_start_time" in clean:
        t = clean["planned_start_time"]
        row["start_hour"] = t.hour + t.minute / 60                       # same formula as data_prep.add_features
    if "production_date" in clean:
        row["is_weekend"] = int(clean["production_date"].weekday() >= 5)
    cols = feats["numeric"] + feats["categorical"]
    missing = [c for c in cols if c not in row]
    if missing:
        raise KeyError(f"cannot build features {missing}")
    return pd.DataFrame([row])[cols]


def predict_from_request(model, card: dict, payload: dict) -> tuple[dict | None, list]:
    """Returns (response dict, errors). Exactly one of them is non-empty."""
    clean, errors, ignored = validate_request(payload, card)
    if errors:
        return None, errors
    X = build_feature_row(clean, card)
    pred = float(np.asarray(model.predict(X))[0])
    min_t = float(card["allowed_products"][clean["product"]]["min_batch_time"])
    pred = max(pred, min_t)                                               # a batch cannot finish faster than its minimum time
    lo = max(pred + card["interval"]["residual_low"], min_t)
    hi = max(pred + card["interval"]["residual_high"], pred)
    warnings = []
    n_train = card["allowed_products"][clean["product"]]["training_batches"]
    if n_train < 5:
        warnings.append(f"Only {n_train} training batch(es) for {clean['product']}: the estimate is driven by the product's size group, not by this product's own history.")
    warnings.append(f"Likely range is an empirical {int(card['interval']['level'] * 100)}% band from cross-validated errors; individual batches can fall outside it.")
    resp = {
        "predicted_duration_minutes": round(pred, 1),
        "likely_range_minutes": [round(lo, 1), round(hi, 1)],
        "min_batch_time_minutes": min_t,
        "predicted_excess_minutes": round(pred - min_t, 1),
        "predicted_efficiency_pct": round(min_t / pred * 100, 1),
        "inputs_used": [f for f in card["request_fields_required"]],
        "inputs_accepted_but_not_used": ignored,
        "model_name": card["model_name"], "model_version": card["version"],
        "warnings": warnings, "disclaimer": card["disclaimer"],
    }
    return resp, []
