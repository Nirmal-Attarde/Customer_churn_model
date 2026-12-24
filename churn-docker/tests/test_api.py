import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
import server


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("CHURN_THRESHOLD", raising=False)
    with TestClient(server.app) as c:
        yield c


def test_health_and_prediction(client):
    expected = json.loads(Path("expected.json").read_text())
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ready", "model_id": expected["model_id"]}
    response = client.post("/predict", json=json.loads(Path("sample.json").read_text()))
    assert response.status_code == 200
    body = response.json()
    assert body["threshold"] == .25
    assert body["churn_probability"] == pytest.approx(expected["churn_probability"], abs=1e-6)
    assert body["churn_prediction"] is (expected["churn_probability"] >= .25)


@pytest.mark.parametrize("value", ["0", "0.4", "1"])
def test_override(monkeypatch, value):
    monkeypatch.setenv("CHURN_THRESHOLD", value)
    with TestClient(server.app) as c:
        result = c.post("/predict", json=server.EXAMPLE).json()
        assert result["threshold"] == float(value)
        assert result["churn_prediction"] is (result["churn_probability"] >= float(value))


@pytest.mark.parametrize("value", ["-0.1", "1.1", "nan", "abc"])
def test_invalid_threshold(monkeypatch, value):
    monkeypatch.setenv("CHURN_THRESHOLD", value)
    with pytest.raises(ValueError):
        server.load_model()


@pytest.mark.parametrize("payload", [{}, dict(server.EXAMPLE, tenure=-1),
    dict(server.EXAMPLE, Contract="invalid"), dict(server.EXAMPLE, extra_field=1)])
def test_validation(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_missing_total_charges(client):
    assert client.post("/predict", json=dict(server.EXAMPLE, TotalCharges=None)).status_code == 200
