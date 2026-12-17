"""Exercises the running API code with valid and invalid requests and saves the request/response pairs as testing evidence.
Run from the project root after training:   python scripts/make_api_evidence.py      -> reports/api_test_evidence.md
(For a screenshot-style record also open http://127.0.0.1:8000/docs after `uvicorn app.main:app` and use 'Try it out'.)"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient   # noqa: E402
from app.main import app                    # noqa: E402

CASES = [
    ("Valid: 600 ml cola, product only", {"product": "CO-600"}),
    ("Valid: 2 L cola with all optional fields", {"product": "CO-2L", "operator": "Mac", "planned_start_time": "22:55", "production_date": "2024-09-02"}),
    ("Valid: product with one training batch (expect warning)", {"product": "OR-600"}),
    ("Invalid: missing product", {}),
    ("Invalid: unknown product", {"product": "XX-9"}),
    ("Invalid: unknown operator", {"product": "CO-600", "operator": "Zed"}),
    ("Invalid: impossible time", {"product": "CO-600", "planned_start_time": "25:99"}),
    ("Invalid: wrong date format", {"product": "CO-600", "production_date": "31/12/2024"}),
    ("Invalid: wrong type", {"product": 600}),
    ("Invalid: leakage field (downtime is only known after the batch)", {"product": "CO-600", "downtime_minutes": 40}),
]

with TestClient(app) as client:
    out = ["# API testing evidence", "", f"GET /health -> `{json.dumps(client.get('/health').json())}`", ""]
    for title, payload in CASES:
        r = client.post("/predict", json=payload)
        out += [f"## {title}", "", "Request:", "```json", json.dumps(payload, indent=2), "```", f"Response (HTTP {r.status_code}):", "```json", json.dumps(r.json(), indent=2), "```", ""]
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "api_test_evidence.md").write_text("\n".join(out), encoding="utf-8")
print("wrote reports/api_test_evidence.md")
