"""Inférence : prix conseillé, fourchette de confiance et facteurs explicatifs."""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

from src.config import METRICS_PATH, PIPELINE_PATH
from src.features import build_inference_frame


@lru_cache(maxsize=1)
def load_model():
    """Charge le pipeline sérialisé (TransformedTargetRegressor ou Pipeline)."""
    return joblib.load(PIPELINE_PATH)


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
    price = float(np.clip(model.predict(X)[0], 0, None))
    lo, hi = meta["interval_ratios"].get(record.get("city"), meta["interval_ratios"]["global"])
    return {"price": price, "low": price * lo, "high": price * hi}


# Regroupement métier des variables pour l'explication en cascade
FEATURE_GROUPS: dict[str, list[str]] = {
    "Localisation (quartier, distance)": ["city", "neighbourhood_cleansed", "latitude",
                                          "longitude", "dist_center_km"],
    "Type de bien": ["room_type", "property_type"],
    "Capacité & pièces": ["accommodates", "bedrooms", "beds", "bathrooms", "bath_shared"],
    "Équipements": ["amenities_count", "has_wifi", "has_kitchen", "has_ac", "has_parking",
                    "has_pool", "has_washer", "has_elevator", "has_workspace"],
    "Réputation & avis": ["review_scores_rating", "review_scores_accuracy",
                          "review_scores_cleanliness", "review_scores_checkin",
                          "review_scores_communication", "review_scores_location",
                          "review_scores_value", "number_of_reviews", "number_of_reviews_ltm",
                          "reviews_per_month", "has_reviews"],
    "Hôte & réservation": ["host_is_superhost", "host_listings_count", "instant_bookable"],
    "Séjour & disponibilités": ["minimum_nights", "availability_30", "availability_90",
                                "availability_365"],
}


def _raw_contributions(record: dict, model, meta: dict) -> tuple[pd.Series, bool]:
    """Contributions SHAP natives (échelle du modèle : log1p(prix) ou €) + biais en dernier."""
    is_log = isinstance(model, TransformedTargetRegressor)
    pipe = model.regressor_ if is_log else model
    prep, est = pipe.named_steps["prep"], pipe.named_steps["model"]
    if not hasattr(est, "booster_"):
        raise TypeError("explication locale disponible pour LightGBM uniquement")
    Xt = prep.transform(build_inference_frame(complete_record(record, meta)))
    values = est.booster_.predict(np.asarray(Xt, dtype=float), pred_contrib=True)[0]
    names = list(prep.get_feature_names_out()) + ["__base__"]
    return pd.Series(values, index=names), is_log


def explain_vs_reference(record: dict, reference: dict, model=None,
                         meta: dict | None = None) -> pd.DataFrame:
    """Cascade du prix d'un logement de référence de la ville vers le logement saisi.

    Différence des contributions SHAP (saisie − référence), agrégée par groupe métier.
    Les étapes sont appliquées dans l'ordre des groupes : pour un modèle en log(prix),
    chaque étape multiplie le prix courant par exp(Δ) ; la dernière tombe exactement
    sur le prix prédit.
    """
    model = model or load_model()
    meta = meta or load_metadata()
    c_rec, is_log = _raw_contributions(record, model, meta)
    c_ref, _ = _raw_contributions(reference, model, meta)
    diff = (c_rec - c_ref).drop("__base__")
    start_raw = float(c_ref.sum())
    rows, current = [], start_raw
    to_price = np.expm1 if is_log else (lambda v: v)
    for group, cols in FEATURE_GROUPS.items():
        delta = float(diff.reindex(cols).fillna(0).sum())
        before, after = float(to_price(current)), float(to_price(current + delta))
        rows.append({"groupe": group, "delta_brut": delta, "prix_avant": before,
                     "prix_apres": after, "delta_eur": after - before,
                     "effet_pct": (np.expm1(delta) * 100) if is_log else np.nan})
        current += delta
    out = pd.DataFrame(rows)
    out.attrs["prix_reference"] = float(to_price(start_raw))
    out.attrs["prix_final"] = float(to_price(current))
    return out


def explain(record: dict, model=None, top: int = 8) -> pd.DataFrame:
    """Contributions locales (valeurs SHAP natives LightGBM) en effet multiplicatif.

    Pour un modèle entraîné sur log(prix), une contribution c ⇒ prix × exp(c).
    """
    model = model or load_model()
    is_log = isinstance(model, TransformedTargetRegressor)
    pipe = model.regressor_ if is_log else model
    prep, est = pipe.named_steps["prep"], pipe.named_steps["model"]
    X = build_inference_frame(complete_record(record))
    Xt = prep.transform(X)
    names = list(prep.get_feature_names_out())
    if hasattr(est, "booster_"):
        contrib = est.booster_.predict(np.asarray(Xt, dtype=float), pred_contrib=True)[0][:-1]
    else:  # repli : pas d'explication locale native
        return pd.DataFrame(columns=["variable", "valeur", "contribution", "effet_pct"])
    df = pd.DataFrame({"variable": names, "valeur": X.iloc[0][names].values,
                       "contribution": contrib})
    df["effet_pct"] = (np.expm1(df["contribution"]) * 100) if is_log else df["contribution"]
    df = df.reindex(df["contribution"].abs().sort_values(ascending=False).index)
    return df.head(top).reset_index(drop=True)
