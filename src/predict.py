"""Inférence : prix conseillé, fourchette de confiance et facteurs explicatifs."""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import FORM_PATH, METRICS_PATH
from src.features import build_inference_frame
from src.forest_variants import FORM_FEATURES


@lru_cache(maxsize=1)
def load_model():
    """Charge la forêt entraînée sur les champs du simulateur."""
    return joblib.load(FORM_PATH)


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    """Métadonnées d'entraînement (métriques, niveaux, prix de référence)."""
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def complete_record(record: dict, meta: dict | None = None) -> dict:
    """Complète une saisie partielle avec les médianes de la ville (champs non fournis).

    Les indicateurs d'équipements, la distance au centre et `has_reviews` sont
    recalculés à partir des champs fournis ; seules les autres variables sont complétées.
    """
    meta = meta or load_metadata()
    defaults = dict(meta.get("numeric_defaults", {}).get(record.get("city"), {}))
    derived = {"dist_center_km", "has_reviews"}
    if "amenities" in record:
        derived |= {"amenities_count", *[k for k in defaults if k.startswith("has_")
                                         and k != "has_reviews"]}
    if {"latitude", "longitude"} - set(record):  # position inconnue → médiane ville
        derived.discard("dist_center_km")
    out = {k: v for k, v in defaults.items() if k not in derived}
    out.update({k: v for k, v in record.items() if v is not None})
    return out


def predict_price(record: dict, model=None, meta: dict | None = None) -> dict:
    """Prix conseillé (€/nuit) + fourchette empirique 80 % pour une annonce."""
    model = model or load_model()
    meta = meta or load_metadata()
    X = build_inference_frame(complete_record(record, meta))
    price = float(np.clip(model.predict(X[FORM_FEATURES])[0], 0, None))
    lo, hi = meta["interval_ratios"].get(record.get("city"), meta["interval_ratios"]["global"])
    return {"price": price, "low": price * lo, "high": price * hi}


# Regroupement métier des variables pour l'explication en cascade
FEATURE_GROUPS: dict[str, list[str]] = {
    "Localisation (quartier, distance)": ["city", "neighbourhood_cleansed", "latitude",
                                          "longitude", "dist_center_km"],
    "Type de bien": ["room_type", "property_type"],
    "Capacité & pièces": ["accommodates", "bedrooms", "beds", "bathrooms", "bath_shared",
                          "bedrooms_per_guest", "bathrooms_per_guest"],
    "Équipements": ["amenities_count", "has_wifi", "has_kitchen", "has_ac", "has_parking",
                    "has_pool", "has_washer", "has_elevator", "has_workspace"],
    "Réputation & avis": ["review_scores_rating", "review_scores_accuracy",
                          "review_scores_cleanliness", "review_scores_checkin",
                          "review_scores_communication", "review_scores_location",
                          "review_scores_value", "number_of_reviews", "number_of_reviews_ltm",
                          "reviews_per_month", "has_reviews"],
    "Hôte & réservation": ["host_is_superhost", "host_listings_count", "instant_bookable"],
    "Durée minimale": ["collection_month", "minimum_nights", "availability_30",
                                "availability_90", "availability_365"],
}


def explain_vs_reference(record: dict, reference: dict, model=None,
                         meta: dict | None = None) -> pd.DataFrame:
    """Remplacer les caractéristiques par groupe. Les écarts dépendent de l'ordre."""
    model = model or load_model()
    meta = meta or load_metadata()
    start = build_inference_frame(complete_record(reference, meta))
    target = build_inference_frame(complete_record(record, meta))
    steps = [start.copy()]
    for columns in FEATURE_GROUPS.values():
        start[columns] = target[columns]
        steps.append(start.copy())
    scenarios = pd.concat(steps, ignore_index=True)[FORM_FEATURES]
    prices = model.predict(scenarios).clip(min=0)
    out = pd.DataFrame({"groupe": list(FEATURE_GROUPS), "prix_avant": prices[:-1],
                        "prix_apres": prices[1:], "delta_eur": np.diff(prices)})
    out.attrs.update(prix_reference=prices[0], prix_final=prices[-1])
    return out


def explain(record: dict, model=None, top: int = 8) -> pd.DataFrame:
    """Écart par groupe par rapport au logement de référence de la ville."""
    ref = {"city": record["city"], "room_type": "Entire home/apt",
           "property_type": "Entire rental unit",
           "neighbourhood_cleansed": load_metadata()["neighbourhoods"][record["city"]][0]}
    out = explain_vs_reference(record, ref, model).rename(columns={"groupe": "variable"})
    out["effet_pct"] = 100 * out.delta_eur / out.prix_avant.clip(lower=1)
    return out.sort_values("delta_eur", key=abs, ascending=False).head(top)
