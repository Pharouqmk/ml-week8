"""API tests (FastAPI TestClient). Needs the trained model: run `python src/train.py` first, then `pytest -v`."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import app, state
from src.predictor import predict_from_request


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:                      # the context manager runs start-up, which loads the model
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_model_info_lists_products_operators_and_limits(client):
    b = client.get("/model-info").json()
    assert "CO-2L" in b["allowed_products"] and "Dee" in b["allowed_operators"] and b["request_fields_required"][0] == "product"
    assert b["limitations"] and "proof of concept" in b["disclaimer"].lower() and b["training"]["n_batches"] == 38


def test_valid_request_returns_structured_prediction(client):
    r = client.post("/predict", json={"product": "CO-600"})
    b = r.json()
    assert r.status_code == 200
    for k in ("predicted_duration_minutes", "likely_range_minutes", "min_batch_time_minutes", "predicted_excess_minutes", "predicted_efficiency_pct", "model_name", "warnings", "disclaimer"):
        assert k in b
    lo, hi = b["likely_range_minutes"]
    assert b["min_batch_time_minutes"] == 60 and lo <= b["predicted_duration_minutes"] <= hi and b["predicted_duration_minutes"] >= 60
    assert 0 < b["predicted_efficiency_pct"] <= 100


def test_api_prediction_equals_predictor_called_directly(client):
    payload = {"product": "CO-2L", "operator": "Mac", "planned_start_time": "22:55", "production_date": "2024-09-02"}
    api = client.post("/predict", json=payload).json()
    direct, err = predict_from_request(state["model"], state["card"], payload)
    assert not err and api["predicted_duration_minutes"] == direct["predicted_duration_minutes"]


def test_two_litre_batch_is_predicted_longer_than_600ml(client):
    small = client.post("/predict", json={"product": "CO-600"}).json()["predicted_duration_minutes"]
    large = client.post("/predict", json={"product": "CO-2L"}).json()["predicted_duration_minutes"]
    assert large > small + 30


def test_optional_fields_are_accepted_and_reported(client):
    b = client.post("/predict", json={"product": "LE-600", "operator": "dee", "planned_start_time": "09:30", "production_date": "2024-09-02"}).json()
    assert "product" in b["inputs_used"] and isinstance(b["inputs_accepted_but_not_used"], list)


def test_low_data_product_warns(client):
    b = client.post("/predict", json={"product": "OR-600"}).json()
    assert any("training batch" in w for w in b["warnings"])


INVALID = [
    {},                                                                  # missing product
    {"product": ""},
    {"product": "XX-9"},                                                 # unknown product
    {"product": 600},                                                    # wrong type
    {"product": "CO-600", "operator": "Zed"},                            # unknown operator
    {"product": "CO-600", "planned_start_time": "25:99"},                # impossible time
    {"product": "CO-600", "planned_start_time": "9.30am"},
    {"product": "CO-600", "production_date": "31/12/2024"},              # wrong date format
    {"product": "CO-600", "production_date": "2024-02-30"},              # impossible date
    {"product": "CO-600", "downtime_minutes": 40},                       # post-batch information must not be accepted
    {"product": "CO-600", "duration_min": 100},
]


@pytest.mark.parametrize("payload", INVALID)
def test_invalid_input_returns_422_without_a_prediction(client, payload):
    r = client.post("/predict", json=payload)
    b = r.json()
    assert r.status_code == 422 and "no prediction" in b["error"].lower() and b["details"]
    assert all({"field", "problem"} <= set(d) for d in b["details"]) and "predicted_duration_minutes" not in b


def test_malformed_json_and_wrong_body_type_return_422(client):
    assert client.post("/predict", content="{not json", headers={"Content-Type": "application/json"}).status_code == 422
    assert client.post("/predict", json=["CO-600"]).status_code == 422
