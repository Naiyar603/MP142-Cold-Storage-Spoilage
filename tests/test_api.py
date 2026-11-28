
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "API is running"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_valid_prediction():
    payload = {
        "storage_days": 20,
        "temp_set_c": 5,
        "humidity_pct": 85,
        "power_cuts_hours": 2,
        "bag_weight_kg": 50,
        "door_openings_per_day": 10,
        "crop": "potato",
        "chamber": "Chamber1",
        "month": 11,
        "day_of_week": 5,
        "day_of_year": 332
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert "predicted_spoilage_pct" in response.json()


def test_invalid_temperature():
    payload = {
        "storage_days": 20,
        "temp_set_c": -5,
        "humidity_pct": 85,
        "power_cuts_hours": 2,
        "bag_weight_kg": 50,
        "door_openings_per_day": 10,
        "crop": "potato",
        "chamber": "Chamber1",
        "month": 11,
        "day_of_week": 5,
        "day_of_year": 332
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_invalid_humidity():
    payload = {
        "storage_days": 20,
        "temp_set_c": 5,
        "humidity_pct": 150,
        "power_cuts_hours": 2,
        "bag_weight_kg": 50,
        "door_openings_per_day": 10,
        "crop": "potato",
        "chamber": "Chamber1",
        "month": 11,
        "day_of_week": 5,
        "day_of_year": 332
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_invalid_power_cut():
    payload = {
        "storage_days": 20,
        "temp_set_c": 5,
        "humidity_pct": 85,
        "power_cuts_hours": 200,
        "bag_weight_kg": 50,
        "door_openings_per_day": 10,
        "crop": "potato",
        "chamber": "Chamber1",
        "month": 11,
        "day_of_week": 5,
        "day_of_year": 332
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


"python -m pytest tests\test_api.py -v"