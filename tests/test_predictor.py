"""Predictor tests: validation, feature building and prediction. Independent of any saved model file (a model is fitted here)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_prep import TARGET, load_batch_table
from src.models import make_pipeline
from src.predictor import build_feature_row, predict_from_request, validate_request

B = load_batch_table()


def make_card(feature_set, required):
    from src.data_prep import FEATURE_SETS
    fs = FEATURE_SETS[feature_set]
    prods = B.drop_duplicates("product").set_index("product")
    counts = B.groupby("product").size()
    return {"model_name": "test", "version": "0", "features": {"numeric": fs["num"], "categorical": fs["cat"]},
            "request_fields_required": required, "request_fields_optional": [f for f in ["product", "operator", "planned_start_time", "production_date"] if f not in required],
            "allowed_products": {p: {"min_batch_time": int(r.min_batch_time), "training_batches": int(counts[p])} for p, r in prods.iterrows()},
            "allowed_operators": sorted(B["operator"].unique()), "interval": {"level": 0.8, "residual_low": -30.0, "residual_high": 28.0},
            "disclaimer": "d"}


CARD_A = make_card("A_min_batch_time", ["product"])
MODEL_A = make_pipeline("linear", "A_min_batch_time").fit(B[["min_batch_time"]], B[TARGET])
CARD_C = make_card("C_plus_schedule", ["product", "operator", "planned_start_time", "production_date"])
MODEL_C = make_pipeline("ridge", "C_plus_schedule").fit(B[["min_batch_time", "start_hour", "is_weekend", "operator"]], B[TARGET])


def fields(errors):
    return {e["field"] for e in errors}


def test_valid_minimal_request():
    resp, err = predict_from_request(MODEL_A, CARD_A, {"product": "CO-600"})
    assert not err and resp["min_batch_time_minutes"] == 60 and resp["predicted_duration_minutes"] >= 60
    assert abs(resp["predicted_excess_minutes"] - (resp["predicted_duration_minutes"] - 60)) < 0.11
    lo, hi = resp["likely_range_minutes"]
    assert lo >= 60 and lo <= resp["predicted_duration_minutes"] <= hi


def test_two_litre_product_predicts_longer_than_600ml():
    small, _ = predict_from_request(MODEL_A, CARD_A, {"product": "CO-600"})
    large, _ = predict_from_request(MODEL_A, CARD_A, {"product": "CO-2L"})
    assert large["predicted_duration_minutes"] > small["predicted_duration_minutes"] + 30


def test_prediction_equals_the_model_called_directly():
    resp, _ = predict_from_request(MODEL_A, CARD_A, {"product": "CO-2L"})
    direct = float(MODEL_A.predict(B[B["product"] == "CO-2L"][["min_batch_time"]].head(1))[0])
    assert abs(resp["predicted_duration_minutes"] - round(direct, 1)) < 1e-6


def test_case_and_whitespace_are_normalised():
    resp, err = predict_from_request(MODEL_A, CARD_A, {"product": " co-600 "})
    assert not err and resp["min_batch_time_minutes"] == 60


def test_optional_fields_are_validated_and_reported_as_not_used():
    resp, err = predict_from_request(MODEL_A, CARD_A, {"product": "CO-600", "operator": "dee", "planned_start_time": "09:30", "production_date": "2024-09-02"})
    assert not err and set(resp["inputs_accepted_but_not_used"]) == {"operator", "planned_start_time", "production_date"} and resp["inputs_used"] == ["product"]


def test_feature_row_matches_training_construction():
    clean, err, _ = validate_request({"product": "RB-600", "operator": "Dee", "planned_start_time": "07:45", "production_date": "2024-08-31"}, CARD_C)
    row = build_feature_row(clean, CARD_C)
    assert not err and list(row.columns) == ["min_batch_time", "start_hour", "is_weekend", "operator"]
    assert row.iloc[0]["start_hour"] == 7.75 and row.iloc[0]["is_weekend"] == 1 and row.iloc[0]["min_batch_time"] == 60      # 31 Aug 2024 is a Saturday
    train_row = B[B["batch"] == 422130].iloc[0]                                       # Saturday 07:45 in the training data
    assert train_row["start_hour"] == 7.75 and train_row["is_weekend"] == 1


def test_model_that_needs_more_fields_requires_them():
    resp, err = predict_from_request(MODEL_C, CARD_C, {"product": "CO-600"})
    assert resp is None and {"operator", "planned_start_time", "production_date"} <= fields(err)
    ok, err2 = predict_from_request(MODEL_C, CARD_C, {"product": "CO-600", "operator": "Dee", "planned_start_time": "09:30", "production_date": "2024-09-02"})
    assert not err2 and ok["predicted_duration_minutes"] > 0


def test_invalid_inputs_are_rejected_with_field_level_messages():
    bad = {
        "unknown product": ({"product": "XX-1"}, "product"),
        "empty product": ({"product": ""}, "product"),
        "missing product": ({}, "product"),
        "numeric product": ({"product": 5}, "product"),
        "unknown operator": ({"product": "CO-600", "operator": "Zed"}, "operator"),
        "bad time 25:00": ({"product": "CO-600", "planned_start_time": "25:00"}, "planned_start_time"),
        "bad time text": ({"product": "CO-600", "planned_start_time": "noon"}, "planned_start_time"),
        "bad time with seconds": ({"product": "CO-600", "planned_start_time": "09:30:00"}, "planned_start_time"),
        "bad date": ({"product": "CO-600", "production_date": "2024-13-45"}, "production_date"),
        "bad date format": ({"product": "CO-600", "production_date": "02/09/2024"}, "production_date"),
        "unknown field": ({"product": "CO-600", "minutes": 5}, "minutes"),
        "downtime leakage field": ({"product": "CO-600", "downtime_minutes": 30}, "downtime_minutes"),
    }
    for name, (payload, field) in bad.items():
        resp, err = predict_from_request(MODEL_A, CARD_A, payload)
        assert resp is None and field in fields(err), name
    resp, err = predict_from_request(MODEL_A, CARD_A, ["not", "an", "object"])
    assert resp is None and err


def test_low_data_product_gets_a_warning():
    resp, _ = predict_from_request(MODEL_A, CARD_A, {"product": "OR-600"})
    assert any("training batch" in w for w in resp["warnings"])
    resp2, _ = predict_from_request(MODEL_A, CARD_A, {"product": "CO-600"})
    assert not any("training batch" in w for w in resp2["warnings"])


def test_prediction_never_goes_below_minimum_time():
    class Low:
        def predict(self, X): return np.array([10.0])
    resp, _ = predict_from_request(Low(), CARD_A, {"product": "CO-2L"})
    assert resp["predicted_duration_minutes"] == 98 and resp["likely_range_minutes"][0] >= 98
