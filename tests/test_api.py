import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

PAYLOADS = Path(__file__).parent / "payloads"


def load(name):
    return json.loads((PAYLOADS / name).read_text())


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs startup so the model is loaded
        yield c


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Welcome" in r.json()["message"]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    r = client.get("/model")
    assert r.status_code == 200
    body = r.json()
    assert body["model_name"] == "Random Forest Classifier"
    assert body["n_features"] == 15


def test_predict_diabetic(client):
    r = client.post("/predict", json=load("valid_diabetic.json"))
    assert r.status_code == 200
    assert r.json()["prediction"] == 1
    assert r.json()["predicted_class"] == "Diabetic"


def test_predict_non_diabetic(client):
    r = client.post("/predict", json=load("valid_non_diabetic.json"))
    assert r.status_code == 200
    assert r.json()["prediction"] == 0


def test_invalid_values(client):
    r = client.post("/predict", json=load("invalid_values.json"))
    assert r.status_code == 422
    assert r.json()["error"] == "Invalid input data"


def test_missing_fields(client):
    r = client.post("/predict", json=load("missing_fields.json"))
    assert r.status_code == 422
    fields = {d["field"] for d in r.json()["details"]}
    assert "hba1c" in fields


def test_extra_field_rejected(client):
    data = load("valid_diabetic.json") | {"unknown": 1}
    assert client.post("/predict", json=data).status_code == 422


def test_malformed_json(client):
    r = client.post("/predict", content="{bad json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
