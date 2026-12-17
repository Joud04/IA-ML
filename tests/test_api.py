"""Tests de l'API FastAPI (TestClient) : santé, prédiction, validation des entrées."""
import pytest
from fastapi.testclient import TestClient

from app.api import app
from src.config import FORM_PATH, VIEUX_LYON_EXAMPLE

client = TestClient(app)
needs_model = pytest.mark.skipif(not FORM_PATH.exists(), reason="modèle non entraîné")

VIEUX_LYON = {
    "city": "lyon", "neighbourhood": VIEUX_LYON_EXAMPLE["neighbourhood_cleansed"],
    "room_type": "Entire home/apt", "property_type": "Entire rental unit",
    "accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1.0,
    "amenities": ["wifi", "kitchen", "washer"], "superhost": False,
    "rating": 4.79, "number_of_reviews": 58,
}


def test_health_reports_retained_model_metrics():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["modele_retenu"].startswith("Random Forest")
    assert set(body["metriques_test"]) == {"r2", "mae", "rmse", "median_ape"}
    assert 0 < body["metriques_test"]["r2"] < 1
    assert body["metriques_test"]["mae"] > 0


@needs_model
def test_predict_vieux_lyon():
    r = client.post("/predict", json=VIEUX_LYON)
    assert r.status_code == 200
    body = r.json()
    assert 80 < body["prix_conseille"] < 400
    assert body["fourchette_basse"] < body["prix_conseille"] < body["fourchette_haute"]
    assert body["mediane_quartier"] > 0 and body["mediane_ville"] > 0
    assert body["ecart_mediane_quartier_pct"] is not None


@needs_model
def test_more_guests_cost_more():
    small = client.post("/predict", json={**VIEUX_LYON, "accommodates": 2, "bedrooms": 1,
                                          "beds": 1}).json()
    large = client.post("/predict", json={**VIEUX_LYON, "accommodates": 8, "bedrooms": 4,
                                          "beds": 5, "bathrooms": 2}).json()
    assert large["prix_conseille"] > small["prix_conseille"]


@needs_model
def test_minimal_payload_uses_defaults():
    r = client.post("/predict", json={"city": "paris", "neighbourhood": "Temple",
                                      "accommodates": 2})
    assert r.status_code == 200
    assert r.json()["prix_conseille"] > 0


@pytest.mark.parametrize("patch", [
    {"city": "marseille"},
    {"neighbourhood": "Quartier imaginaire"},
    {"accommodates": 0},
    {"accommodates": 40},
    {"rating": 7},
    {"amenities": ["jacuzzi"]},
    {"room_type": "Castle"},
])
def test_invalid_inputs_are_rejected(patch):
    r = client.post("/predict", json={**VIEUX_LYON, **patch})
    assert r.status_code == 422


def test_openapi_docs_available():
    r = client.get("/openapi.json")
    assert r.status_code == 200
    assert "/predict" in r.json()["paths"]
