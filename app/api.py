"""API REST de prédiction du prix par nuit — même modèle que le simulateur de la Web App.

Lancer en local :  uvicorn app.api:app --reload   →   http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CITIES, FORM_PATH, VIEUX_LYON_EXAMPLE  # noqa: E402
from src.features import AMENITY_FLAGS  # noqa: E402
from src.predict import load_metadata, predict_price  # noqa: E402
from src.webapp_artifacts import WEBAPP_DIR  # noqa: E402

City = Literal["bordeaux", "lyon", "paris", "pays-basque"]
RoomType = Literal["Entire home/apt", "Private room", "Shared room", "Hotel room"]
Amenity = Literal["wifi", "kitchen", "ac", "parking", "pool", "washer", "elevator",
                  "workspace"]
METRIC_KEYS = ("r2", "mae", "rmse", "median_ape")


class Logement(BaseModel):
    """Caractéristiques saisies pour un logement (mêmes champs que le simulateur)."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "city": "lyon", "neighbourhood": VIEUX_LYON_EXAMPLE["neighbourhood_cleansed"],
        "room_type": "Entire home/apt", "property_type": "Entire rental unit",
        "accommodates": 4, "bedrooms": 2, "beds": 2, "bathrooms": 1.0,
        "amenities": ["wifi", "kitchen", "washer"], "amenities_count": 30,
        "superhost": False, "instant_bookable": True, "minimum_nights": 2,
        "rating": 4.79, "number_of_reviews": 58,
        "latitude": VIEUX_LYON_EXAMPLE["latitude"],
        "longitude": VIEUX_LYON_EXAMPLE["longitude"]}})

    city: City
    neighbourhood: str = Field(min_length=1, description="quartier Inside Airbnb")
    room_type: RoomType = "Entire home/apt"
    property_type: str | None = Field(None, description="par défaut : le plus fréquent")
    accommodates: int = Field(ge=1, le=16, description="nombre de voyageurs")
    bedrooms: int = Field(1, ge=0, le=10)
    beds: int = Field(1, ge=0, le=30)
    bathrooms: float = Field(1.0, ge=0, le=8)
    amenities: list[Amenity] = Field(default_factory=list)
    # Valeurs par défaut identiques au formulaire du simulateur de la Web App
    amenities_count: int = Field(30, ge=0, le=100, description="nombre total d'équipements")
    minimum_nights: int = Field(2, ge=1, le=30)
    instant_bookable: bool = True
    superhost: bool = False
    rating: float | None = Field(None, ge=0, le=5, description="note moyenne sur 5")
    number_of_reviews: int | None = Field(None, ge=0)
    latitude: float | None = Field(None, ge=-90, le=90)
    longitude: float | None = Field(None, ge=-180, le=180)

    @model_validator(mode="after")
    def quartier_connu(self) -> Logement:
        known = load_metadata()["neighbourhoods"][self.city]
        if self.neighbourhood not in known:
            raise ValueError(f"quartier inconnu pour {self.city} : {self.neighbourhood!r}")
        return self


class Prediction(BaseModel):
    """Prix conseillé, fourchette indicative 80 % et repères de marché."""

    prix_conseille: float
    fourchette_basse: float
    fourchette_haute: float
    mediane_quartier: float | None
    mediane_ville: float
    ecart_mediane_quartier_pct: float | None
    modele: str


@lru_cache(maxsize=1)
def neighbourhood_positions() -> dict[tuple[str, str], tuple[float, float]]:
    """Position médiane de chaque quartier (table de la Web App) ; vide si absente."""
    path = WEBAPP_DIR / "kpis_villes_quartiers.parquet"
    if not path.exists():
        return {}
    k = pd.read_parquet(path)
    k = k[k["niveau"] != "ville"]
    return {(r.city, r.neighbourhood): (float(r.latitude), float(r.longitude))
            for r in k.itertuples()}


def to_record(item: Logement, meta: dict) -> dict:
    """Convertit la saisie en enregistrement attendu par `predict_price`."""
    ptype = item.property_type or meta["property_types_by_room"][item.room_type][0]
    lat, lon = item.latitude, item.longitude
    if lat is None or lon is None:
        lat, lon = neighbourhood_positions().get((item.city, item.neighbourhood), (None, None))
    record = {
        "city": item.city, "neighbourhood_cleansed": item.neighbourhood,
        "room_type": item.room_type, "property_type": ptype,
        "accommodates": item.accommodates, "bedrooms": item.bedrooms, "beds": item.beds,
        "bathrooms": item.bathrooms, "bath_shared": 0,
        "host_is_superhost": int(item.superhost), "review_scores_rating": item.rating,
        "amenities_count": item.amenities_count, "minimum_nights": item.minimum_nights,
        "instant_bookable": int(item.instant_bookable),
        "number_of_reviews": item.number_of_reviews, "latitude": lat, "longitude": lon,
        **{flag: int(flag.removeprefix("has_") in item.amenities) for flag in AMENITY_FLAGS},
    }
    if item.number_of_reviews == 0:
        record["reviews_per_month"] = 0.0
    return record


app = FastAPI(
    title="Argus IA AirBnB — API de prédiction",
    version="1.0.0",
    description="Prix conseillé par nuit (€) pour un logement à Bordeaux, Lyon, Paris ou "
                "au Pays Basque. Modèle : Random Forest sur log(prix), entraîné sur les "
                "annonces Inside Airbnb. Projet de Joud Atallah & Walid Hdilou.",
)


@app.get("/health")
def health() -> dict:
    """Statut de l'API et métriques de test du modèle retenu (hôtes jamais vus)."""
    meta = load_metadata()
    pick = lambda m: {k: round(float(m[k]), 4) for k in METRIC_KEYS}
    return {
        "status": "ok" if FORM_PATH.exists() else "modele_absent",
        "modele_retenu": meta["best_model"],
        "metriques_test": pick(meta["test_metrics"]),
        "modele_simulateur": meta["form_model"],
        "metriques_simulateur": pick(meta["form_metrics"]),
        "villes": CITIES,
    }


@app.post("/predict", response_model=Prediction)
def predict(item: Logement) -> Prediction:
    """Prix conseillé (€ / nuit), fourchette 80 % et comparaison aux médianes du marché."""
    if not FORM_PATH.exists():
        raise HTTPException(503, "Modèle absent : lancez `python -m src.runtime_assets "
                                 "--download` ou `python src/train.py`.")
    meta = load_metadata()
    pred = predict_price(to_record(item, meta), meta=meta)
    refs = meta["reference_prices"]
    hood = refs["neighbourhood"].get(f"{item.city}|{item.neighbourhood}")
    return Prediction(
        prix_conseille=round(pred["price"], 2),
        fourchette_basse=round(pred["low"], 2),
        fourchette_haute=round(pred["high"], 2),
        mediane_quartier=hood,
        mediane_ville=refs["city"][item.city],
        ecart_mediane_quartier_pct=round((pred["price"] / hood - 1) * 100, 1) if hood else None,
        modele=meta["form_model"],
    )
